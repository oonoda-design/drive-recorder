"""第4層：イベント録画統括マネージャー（先登録シーケンス・動的SSD容量マージン検証）。

連打クールダウン（3.0秒）・同時実行上限（既定1・最大2）・動的SSD容量AND条件を検証し、
EventSessionの先登録→リングバッファスナップショット取得→重複排除ポスト配信→最優先転送を統括する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable

from recorder.config import EventConfig, RecordingConfig, StorageConfig
from recorder.event_session import EventSession
from recorder.ffmpeg_writer import FFmpegPipeWriter
from recorder.models import BufferedFrame
from recorder.overlay import FrameOverlay
from recorder.ring_buffer import PreTriggerRingBuffer
from recorder.storage_manager import BYTES_PER_GB, StorageManager

MIN_EVENT_MARGIN_GB = 0.5
ESTIMATED_GB_PER_HOUR = 3.0


@dataclass(frozen=True)
class TriggerResult:
    """trg 受付判定の結果を表す不変データクラス。"""

    accepted: bool
    ignored: bool
    reason: str
    event_id: str | None = None
    active_events: int = 0


class EventManager:
    """イベント録画セッションの排他制御・先登録シーケンス・容量判定を担うクラス。"""

    def __init__(
        self,
        event_config: EventConfig,
        recording_config: RecordingConfig,
        storage_config: StorageConfig,
        ffmpeg_exe: str,
        overlay: FrameOverlay,
        ring_buffer: PreTriggerRingBuffer,
        storage_manager: StorageManager,
        logger: logging.Logger | None = None,
        disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
        monotonic_fn: Callable[[], float] = time.monotonic,
        wall_clock_fn: Callable[[], datetime] = datetime.now,
        writer_factory: Callable[..., Any] = FFmpegPipeWriter,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._event_cfg = event_config
        self._rec_cfg = recording_config
        self._storage_cfg = storage_config
        self._ffmpeg_exe = ffmpeg_exe
        self._overlay = overlay
        self._ring_buffer = ring_buffer
        self._storage_manager = storage_manager
        self._logger = logger or logging.getLogger("recorder.event_manager")
        self._disk_usage_fn = disk_usage_fn
        self._monotonic_fn = monotonic_fn
        self._wall_clock_fn = wall_clock_fn
        self._writer_factory = writer_factory
        self._sleep_fn = sleep_fn

        self._temp_event_dir = Path(storage_config.temp_event_dir)
        self._rlock = threading.RLock()
        self._sessions: list[EventSession] = []
        self._last_trigger_mono: float | None = None
        self._event_seq = 0

        self._storage_manager.register_active_files_provider(self.get_active_files)

    @property
    def active_count(self) -> int:
        """現在実行中のイベント録画セッション数を返す。"""
        with self._rlock:
            return len(self._sessions)

    def get_active_files(self) -> set[Path]:
        """進行中全イベントセッションの出力ファイルパス集合を返す。"""
        with self._rlock:
            return {s.output_path for s in self._sessions}

    def check_dynamic_storage_capacity(self, active_count: int) -> tuple[bool, str]:
        """temp_events滞留上限と動的SSD空き容量マージンをAND条件で検証する。"""
        self._temp_event_dir.mkdir(parents=True, exist_ok=True)
        existing_files = [p for p in self._temp_event_dir.glob("*.mp4") if p.is_file()]
        if len(existing_files) >= self._storage_cfg.temp_event_max_files:
            return False, f"temp_events件数上限到達({len(existing_files)}/{self._storage_cfg.temp_event_max_files})"

        total_bytes = sum(p.stat().st_size for p in existing_files)
        total_gb = total_bytes / BYTES_PER_GB
        if total_gb >= self._storage_cfg.temp_event_max_gb:
            return False, f"temp_events容量上限到達({total_gb:.2f}/{self._storage_cfg.temp_event_max_gb:.2f}GB)"

        # 1本あたり推定必要容量 × (実行中 + 新規1本)、最低500MB(0.5GB)マージン
        total_sec = float(self._event_cfg.pre_trigger_seconds + self._event_cfg.post_trigger_seconds)
        est_per_event_gb = (total_sec / 3600.0) * ESTIMATED_GB_PER_HOUR
        required_margin_gb = max(MIN_EVENT_MARGIN_GB, est_per_event_gb * (active_count + 1))

        try:
            free_gb = float(self._disk_usage_fn(self._temp_event_dir).free) / BYTES_PER_GB
        except OSError as exc:
            return False, f"内蔵SSD空き容量取得失敗({exc})"

        remaining_after_margin = free_gb - required_margin_gb
        if remaining_after_margin < self._storage_cfg.staging_min_free_gb:
            return (
                False,
                f"内蔵SSD安全マージン不足(空き={free_gb:.2f}GB, 必要マージン={required_margin_gb:.2f}GB, "
                f"下限={self._storage_cfg.staging_min_free_gb:.2f}GB)",
            )
        return True, "ok"

    def trigger(
        self,
        width: int,
        height: int,
        record_fps: int,
        now_mono: float | None = None,
        now_wall: datetime | None = None,
    ) -> TriggerResult:
        """先登録シーケンスでイベント録画を開始し、欠落・重複ゼロを保証する。"""
        mono = float(self._monotonic_fn()) if now_mono is None else float(now_mono)
        wall = self._wall_clock_fn() if now_wall is None else now_wall

        with self._rlock:
            # 1. 連打クールダウン確認（3.0秒以内は無視）
            if (
                self._last_trigger_mono is not None
                and (mono - self._last_trigger_mono) < self._event_cfg.min_trigger_interval_sec
            ):
                return TriggerResult(
                    accepted=False,
                    ignored=True,
                    reason="cooldown",
                    active_events=len(self._sessions),
                )

            # 2. 同時実行上限確認
            if len(self._sessions) >= self._event_cfg.max_concurrent_events:
                self._logger.warning(
                    "イベント同時実行上限(%d)に到達しているためトリガを拒否します。",
                    self._event_cfg.max_concurrent_events,
                )
                return TriggerResult(
                    accepted=False,
                    ignored=False,
                    reason="max_concurrent_events",
                    active_events=len(self._sessions),
                )

            # 3. 動的SSD容量マージンAND条件検証
            cap_ok, cap_detail = self.check_dynamic_storage_capacity(len(self._sessions))
            if not cap_ok:
                self._logger.warning("イベント受付拒否(staging_full): %s", cap_detail)
                return TriggerResult(
                    accepted=False,
                    ignored=False,
                    reason="staging_full",
                    active_events=len(self._sessions),
                )

            # 4. ユニークID・ファイル名決定
            self._event_seq += 1
            ts_str = wall.strftime("%Y%m%d_%H%M%S")
            prefix = self._rec_cfg.file_prefix
            base_id = f"evt_{ts_str}"
            out_path = self._temp_event_dir / f"{prefix}{base_id}.mp4"
            if out_path.exists() or out_path in {s.output_path for s in self._sessions}:
                base_id = f"evt_{ts_str}_{self._event_seq}"
                out_path = self._temp_event_dir / f"{prefix}{base_id}.mp4"

            session = EventSession(
                event_id=base_id,
                output_path=out_path,
                ffmpeg_exe=self._ffmpeg_exe,
                width=width,
                height=height,
                record_fps=record_fps,
                event_config=self._event_cfg,
                recording_config=self._rec_cfg,
                overlay=self._overlay,
                on_complete=self._on_session_complete,
                logger=self._logger,
                writer_factory=self._writer_factory,
                sleep_fn=self._sleep_fn,
            )

            # 5. 先に配信対象へアトミック登録し、直後にスナップショット確定（欠落・重複ゼロ）
            self._sessions.append(session)
            pre_frames = self._ring_buffer.snapshot()
            last_pre_index = pre_frames[-1].frame_index if pre_frames else -1
            self._last_trigger_mono = mono
            active_now = len(self._sessions)

        session.start(pre_frames=pre_frames, last_pre_index=last_pre_index, trigger_mono=mono)
        self._logger.info(
            "イベント録画を開始しました: id=%s pre=%d枚 last_pre_index=%d active=%d",
            base_id, len(pre_frames), last_pre_index, active_now,
        )
        return TriggerResult(
            accepted=True,
            ignored=False,
            reason="ok",
            event_id=base_id,
            active_events=active_now,
        )

    def on_frame(self, buffered_frame: BufferedFrame) -> None:
        """通常録画側の採用済み共有JPEGフレームを全アクティブセッションへ配信する。"""
        with self._rlock:
            sessions = list(self._sessions)
        for session in sessions:
            session.enqueue_post_frame(buffered_frame)

    def _on_session_complete(self, session: EventSession, output_path: Path, succeeded: bool) -> None:
        """イベントセッション完了時にリストから解除し、確定ファイルを最優先転送キューへ投入する。"""
        with self._rlock:
            if session in self._sessions:
                self._sessions.remove(session)

        if succeeded and output_path.exists() and output_path.stat().st_size > 0:
            self._storage_manager.enqueue_transfer(output_path, is_event=True)
            self._logger.info(
                "イベント録画確定・最優先転送登録: id=%s pre=%d post=%d file=%s",
                session.event_id, session.written_pre_frames, session.written_post_frames, output_path.name,
            )
        else:
            try:
                if output_path.exists() and output_path.stat().st_size == 0:
                    output_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._logger.warning("イベント録画ファイルが確定できませんでした: id=%s", session.event_id)

    def stop_all(self, timeout: float = 15.0) -> None:
        """進行中の全イベント録画を正常クローズ（打ち切り保存）して終了を待機する。"""
        with self._rlock:
            sessions = list(self._sessions)
        for session in sessions:
            session.stop(timeout=timeout)
