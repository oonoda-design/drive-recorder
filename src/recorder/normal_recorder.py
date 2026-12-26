"""第4層：通常録画制御（CFR固定スロット同期・複製補間・非同期書込キュー・非同期プリオープン無瞬断分割）。

time.monotonic() 基準の固定スロット同期と上限付き複製補間（max_cfr_duplicate_frames）、
normal_queue_max_seconds を活用した専用書込スレッド（NormalPipeWriteThread）への非同期パイプ書込分離、
および elapsed/hourly 両モード対応の独立スレッド非同期プリオープン＋アトミック切替を提供する。
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from recorder.config import CameraConfig, RecordingConfig, StorageConfig
from recorder.ffmpeg_writer import FFmpegPipeWriter
from recorder.models import BufferedFrame, FramePacket
from recorder.overlay import FrameOverlay
from recorder.ring_buffer import PreTriggerRingBuffer
from recorder.storage_manager import StorageManager


class NormalRecorder:
    """CFR時間スロット同期と非同期プリオープンによるダブルパイプ無瞬断分割を担うクラス。"""

    def __init__(
        self,
        camera_config: CameraConfig,
        recording_config: RecordingConfig,
        storage_config: StorageConfig,
        ffmpeg_exe: str,
        overlay: FrameOverlay,
        ring_buffer: PreTriggerRingBuffer,
        storage_manager: StorageManager,
        on_buffered_frame: Callable[[BufferedFrame], None] | None = None,
        logger: logging.Logger | None = None,
        writer_factory: Callable[..., Any] = FFmpegPipeWriter,
        monotonic_fn: Callable[[], float] = time.monotonic,
        wall_clock_fn: Callable[[], datetime] = datetime.now,
        preopen_switch_wait_sec: float = 0.5,
    ) -> None:
        self._cam_cfg = camera_config
        self._rec_cfg = recording_config
        self._storage_cfg = storage_config
        self._ffmpeg_exe = ffmpeg_exe
        self._overlay = overlay
        self._ring_buffer = ring_buffer
        self._storage_manager = storage_manager
        self._on_buffered_frame = on_buffered_frame
        self._logger = logger or logging.getLogger("recorder.normal_recorder")
        self._writer_factory = writer_factory
        self._monotonic_fn = monotonic_fn
        self._wall_clock_fn = wall_clock_fn
        self._preopen_switch_wait_sec = float(preopen_switch_wait_sec)

        self._staging_dir = Path(storage_config.staging_dir)
        self._rlock = threading.RLock()

        self._active_writer: Any = None
        self._next_writer: Any = None
        self._preopen_in_progress: bool = False
        self._preopen_target_path: Path | None = None
        self._preopen_thread: threading.Thread | None = None
        self._preopen_done_event = threading.Event()
        self._preopen_done_event.set()
        self._preopen_generation: int = 0
        self._closing_files: set[Path] = set()
        self._close_threads: list[threading.Thread] = []

        # 非同期書込キュー（ロック取得順は常に _rlock -> _write_cond の一方向）
        self._write_cond = threading.Condition(threading.Lock())
        self._write_queue: deque[tuple[str, Any, Any]] = deque()
        self._queued_frame_count: int = 0
        self._write_queue_max_frames: int = max(
            1, int(round(float(recording_config.normal_queue_max_seconds) * max(1, int(camera_config.fps // camera_config.frame_decimation))))
        )
        self._write_thread: threading.Thread | None = None

        self._width = int(camera_config.width)
        self._height = int(camera_config.height)
        self._record_fps = max(1, int(camera_config.fps // camera_config.frame_decimation))
        self._slot_interval = 1.0 / self._record_fps

        self._running = False
        self._next_slot_mono = 0.0
        self._segment_start_mono = 0.0
        self._next_hour_wall: datetime | None = None
        self._segment_frames = 0
        self._frame_index = 0
        self._total_frames = 0
        self._duplicated_frames = 0
        self._dropped_frames = 0
        self._consecutive_dups = 0
        self._last_real_frame: np.ndarray | None = None
        self._last_consumed_real_ts: float | None = None
        self._last_write_error = False
        self._file_seq = 0

        self._storage_manager.register_active_files_provider(self.get_active_files)

    @property
    def is_running(self) -> bool:
        with self._rlock:
            return self._running

    @property
    def current_file_path(self) -> Path | None:
        with self._rlock:
            return self._active_writer.output_path if self._active_writer is not None else None

    @property
    def total_frames(self) -> int:
        with self._rlock:
            return self._total_frames

    @property
    def duplicated_frames(self) -> int:
        with self._rlock:
            return self._duplicated_frames

    @property
    def dropped_frames(self) -> int:
        with self._rlock:
            return self._dropped_frames

    @property
    def last_write_error(self) -> bool:
        with self._rlock:
            return self._last_write_error

    @property
    def preopen_in_progress(self) -> bool:
        with self._rlock:
            return self._preopen_in_progress

    @property
    def preopen_lead_seconds(self) -> float:
        """動的プリオープンリードタイム min(3.0, segment_seconds * 0.3) を返す。"""
        return min(3.0, float(self._rec_cfg.segment_seconds) * 0.3)

    @property
    def write_queue_size(self) -> int:
        """非同期書込キュー内の未書出フレーム数を返す。"""
        with self._write_cond:
            return self._queued_frame_count

    @property
    def write_queue_capacity(self) -> int:
        """非同期書込キューの最大フレーム保持数を返す。"""
        with self._write_cond:
            return self._write_queue_max_frames

    def wait_for_write_queue(self, max_pending: int = 0, timeout: float = 5.0) -> bool:
        """非同期書込キューの滞留フレーム数が max_pending 以下になるまでロック外で待機する。"""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._write_cond:
            while self._queued_frame_count > max_pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._write_cond.wait(timeout=min(0.05, remaining))
            return True

    def wait_for_preopen(self, timeout: float = 2.0) -> bool:
        """進行中の非同期プリオープン完了をロック外で待機する（テスト・診断用）。"""
        return self._preopen_done_event.wait(timeout=timeout)

    def get_active_files(self) -> set[Path]:
        """現在・プリオープン中・プリオープン済み・非同期クローズ中ファイルの和集合を返す。"""
        with self._rlock:
            active: set[Path] = set(self._closing_files)
            if self._active_writer is not None:
                active.add(self._active_writer.output_path)
            if self._next_writer is not None:
                active.add(self._next_writer.output_path)
            if self._preopen_target_path is not None:
                active.add(self._preopen_target_path)
            return active

    def _compute_next_hour(self, now_wall: datetime) -> datetime:
        """指定壁時計時刻の次の毎正時（00分00秒）を算出する。"""
        base = now_wall.replace(minute=0, second=0, microsecond=0)
        return base + timedelta(hours=1)

    def _build_segment_path(self, wall_ts: datetime) -> Path:
        """ステージング領域の通常録画ファイル名（衝突回避付き）を生成する。"""
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        ts_str = wall_ts.strftime("%Y%m%d_%H%M%S")
        prefix = self._rec_cfg.file_prefix
        candidate = self._staging_dir / f"{prefix}rec_{ts_str}.mp4"
        active_resolved = {p.resolve() for p in self.get_active_files()}
        while candidate.exists() or candidate.resolve() in active_resolved:
            self._file_seq += 1
            candidate = self._staging_dir / f"{prefix}rec_{ts_str}_{self._file_seq}.mp4"
        return candidate

    def _create_writer(self, path: Path) -> Any:
        """指定パス用の FFmpegPipeWriter インスタンスを生成する（未オープン）。"""
        return self._writer_factory(
            ffmpeg_exe=self._ffmpeg_exe,
            output_path=path,
            width=self._width,
            height=self._height,
            record_fps=self._record_fps,
            video_codec=self._rec_cfg.video_codec,
            preset=self._rec_cfg.preset,
            crf=self._rec_cfg.crf,
            is_event=False,
            logger=self._logger,
        )

    def _create_and_open_writer(self, wall_ts: datetime) -> Any:
        """新規セグメント用の FFmpegPipeWriter を生成し同期オープンする。"""
        writer = self._create_writer(self._build_segment_path(wall_ts))
        writer.open()
        return writer

    def _discard_unused_writer(self, writer: Any, path: Path) -> None:
        """キャンセルまたは未使用となったプリオープンパイプを安全クローズし空ファイルを削除する。"""
        try:
            writer.close(timeout=5.0)
        except Exception as exc:
            self._logger.warning("未使用プリオープンパイプのクローズで警告 (%s): %s", path.name, exc)
        try:
            if path.exists():
                path.unlink(missing_ok=True)
        except OSError:
            pass

    def _start_preopen_async_locked(self, target_wall: datetime) -> None:
        """RLock保持下で非同期プリオープンスレッドを起動する（重複起動防止付き）。"""
        if self._next_writer is not None or self._preopen_in_progress:
            return
        path = self._build_segment_path(target_wall)
        generation = self._preopen_generation
        self._preopen_in_progress = True
        self._preopen_target_path = path
        self._preopen_done_event.clear()

        th = threading.Thread(
            target=self._preopen_worker,
            args=(path, generation),
            name=f"NormalPipePreopen-{path.name}",
            daemon=True,
        )
        self._preopen_thread = th
        th.start()

    def _preopen_worker(self, path: Path, generation: int) -> None:
        """ロック外で次セグメント用FFmpegパイプをオープンし、現行世代なら登録、キャンセル時は破棄する。"""
        writer: Any = None
        discard = False
        try:
            writer = self._create_writer(path)
            writer.open()
            with self._rlock:
                if self._running and self._preopen_generation == generation and self._next_writer is None:
                    self._next_writer = writer
                    self._logger.info("次セグメント用FFmpegパイプを非同期プリオープンしました: %s", path.name)
                else:
                    discard = True
        except Exception as exc:
            self._logger.error("非同期プリオープンに失敗しました (%s): %s", path.name, exc)
            if writer is not None:
                discard = True
        finally:
            if discard and writer is not None:
                self._discard_unused_writer(writer, path)
            with self._rlock:
                if self._preopen_target_path == path:
                    self._preopen_in_progress = False
                    self._preopen_target_path = None
                self._preopen_done_event.set()

    def start(
        self,
        width: int,
        height: int,
        record_fps: int,
        start_mono: float | None = None,
        start_wall: datetime | None = None,
    ) -> Path:
        """CFR基準単調時刻を初期化し、初期セグメント用パイプをオープンする。"""
        with self._rlock:
            was_running = self._running
        if was_running:
            self.stop_and_flush()

        with self._rlock:
            self._width = int(width)
            self._height = int(height)
            self._record_fps = max(1, int(record_fps))
            self._slot_interval = 1.0 / self._record_fps

            wall = self._wall_clock_fn() if start_wall is None else start_wall
            self._active_writer = self._create_and_open_writer(wall)

            # 非同期書込キューと専用書込スレッド（NormalPipeWriteThread）を初期化・起動
            max_q = max(1, int(round(float(self._rec_cfg.normal_queue_max_seconds) * self._record_fps)))
            with self._write_cond:
                self._write_queue.clear()
                self._queued_frame_count = 0
                self._write_queue_max_frames = max_q
            write_th = threading.Thread(
                target=self._write_worker_loop,
                name="NormalPipeWriteThread",
                daemon=True,
            )
            self._write_thread = write_th
            write_th.start()

            # 初回FFmpegオープン完了直後の単調時刻でCFR基準を初期化し、起動直後の過去スロット消化を防ぐ
            mono = float(self._monotonic_fn()) if start_mono is None else float(start_mono)
            self._next_writer = None
            self._preopen_in_progress = False
            self._preopen_target_path = None
            self._preopen_done_event.set()
            self._preopen_generation += 1
            self._next_slot_mono = mono
            self._segment_start_mono = mono
            self._next_hour_wall = self._compute_next_hour(wall)
            self._segment_frames = 0
            self._consecutive_dups = 0
            self._last_real_frame = None
            self._last_consumed_real_ts = None
            self._last_write_error = False
            self._running = True
            return self._active_writer.output_path

    def _should_preopen_and_switch(self, now_mono: float, now_wall: datetime) -> tuple[bool, bool]:
        """現在時刻・フレーム数から (プリオープン要否, 切替要否) を判定する。"""
        lead = self.preopen_lead_seconds
        seg_sec = float(self._rec_cfg.segment_seconds)
        if self._rec_cfg.split_mode == "hourly":
            assert self._next_hour_wall is not None
            remaining = (self._next_hour_wall - now_wall).total_seconds()
            return (remaining <= lead), (remaining <= 0.0)

        max_frames = max(1, int(round(seg_sec * self._record_fps)))
        elapsed = now_mono - self._segment_start_mono
        rem_sec = seg_sec - elapsed
        rem_frames_sec = (max_frames - self._segment_frames) / self._record_fps
        rem_min = min(rem_sec, rem_frames_sec)
        should_switch = (elapsed >= seg_sec) or (self._segment_frames >= max_frames)
        should_preopen = (rem_min <= lead) and not should_switch
        return should_preopen, should_switch

    def _switch_segment_locked(self, now_mono: float, now_wall: datetime) -> None:
        """RLock保持下で次セグメントへ無瞬断アトミック切替し、旧パイプを非同期クローズする。"""
        old_writer = self._active_writer
        if self._next_writer is not None:
            new_writer = self._next_writer
            self._next_writer = None
        else:
            # 進行中プリオープンが間に合わなかった場合は世代キャンセルし同期フォールバック生成
            if self._preopen_in_progress:
                self._preopen_generation += 1
                self._logger.warning("非同期プリオープン未完了のため同期フォールバックで次パイプを生成します。")
            new_writer = self._create_and_open_writer(now_wall)

        self._active_writer = new_writer
        self._segment_start_mono = now_mono
        self._next_hour_wall = self._compute_next_hour(now_wall)
        self._segment_frames = 0
        self._logger.info(
            "セグメント切替（無瞬断）: %s -> %s",
            old_writer.output_path.name if old_writer else "None",
            new_writer.output_path.name,
        )

        if old_writer is not None:
            old_path = old_writer.output_path
            self._closing_files.add(old_path)
            # FIFO書込キューへ切替クローズ指令を投入し、旧セグメント宛フレーム全フラッシュ後にクローズを起動する
            self._enqueue_write_cmd("switch_close", old_writer, old_path)

    def _enqueue_write_frame_locked(self, writer: Any, frame: np.ndarray) -> bool:
        """RLock保持下からノンブロッキングで書込キューへフレームを投入する（満杯時False）。"""
        with self._write_cond:
            if self._queued_frame_count >= self._write_queue_max_frames:
                return False
            self._write_queue.append(("frame", writer, frame))
            self._queued_frame_count += 1
            self._write_cond.notify_all()
            return True

    def _enqueue_write_cmd(self, kind: str, arg1: Any = None, arg2: Any = None) -> None:
        """制御コマンド（switch_close / stop）をフレーム上限に関係なくFIFO末尾へ投入する。"""
        with self._write_cond:
            self._write_queue.append((kind, arg1, arg2))
            self._write_cond.notify_all()

    def _write_worker_loop(self) -> None:
        """ロック非保持でFFmpegパイプ書込を実行し、切替時の旧キュー全フラッシュ順序を保証する専用スレッド。"""
        while True:
            with self._write_cond:
                while not self._write_queue:
                    self._write_cond.wait(timeout=0.5)
                kind, arg1, arg2 = self._write_queue.popleft()
                if kind == "frame":
                    self._queued_frame_count = max(0, self._queued_frame_count - 1)
                    self._write_cond.notify_all()

            if kind == "stop":
                return
            if kind == "frame":
                writer, frame = arg1, arg2
                try:
                    ok = writer.write_frame(frame)
                except Exception as exc:
                    self._logger.error("非同期パイプ書込で例外が発生しました: %s", exc)
                    ok = False
                if not ok:
                    with self._rlock:
                        self._last_write_error = True
            elif kind == "switch_close":
                self._spawn_close_old_writer(arg1, arg2)

    def _spawn_close_old_writer(self, old_writer: Any, old_path: Path) -> None:
        """旧セグメント宛フレームの全フラッシュ完了後に旧パイプ非同期クローズスレッドを起動する。"""
        t = threading.Thread(
            target=self._close_old_writer_async,
            args=(old_writer, old_path),
            name=f"NormalPipeClose-{old_path.name}",
            daemon=True,
        )
        with self._rlock:
            self._close_threads = [th for th in self._close_threads if th.is_alive()]
            self._close_threads.append(t)
        t.start()

    def _close_old_writer_async(self, writer: Any, file_path: Path) -> None:
        """旧セグメントパイプを別スレッドでクローズし、完了ファイルを転送キューへ引き渡す。"""
        try:
            writer.close(timeout=10.0)
            if writer.frames_written > 0 and file_path.exists() and file_path.stat().st_size > 0:
                self._storage_manager.enqueue_transfer(file_path, is_event=False)
            elif file_path.exists() and file_path.stat().st_size == 0:
                file_path.unlink(missing_ok=True)
        except Exception as exc:
            self._logger.error("旧パイプ非同期クローズ失敗 (%s): %s", file_path.name, exc)
        finally:
            with self._rlock:
                self._closing_files.discard(file_path)

    def process_slot(
        self,
        latest_real_frame: np.ndarray | None,
        now_mono: float,
        now_wall: datetime | None = None,
        latest_real_ts: float | None = None,
    ) -> FramePacket | None:
        """CFR時間スロットを評価し、非同期プリオープン・描画・書込・リングバッファ通知を実行する。"""
        wall = self._wall_clock_fn() if now_wall is None else now_wall
        buffered: BufferedFrame | None = None
        packet: FramePacket | None = None

        # 1. 境界到達時に非同期プリオープン進行中なら、デッドロック防止のためロック外で短時間完了待ち
        need_wait_preopen = False
        with self._rlock:
            if not self._running or self._active_writer is None:
                return None
            if now_mono < self._next_slot_mono:
                return None
            should_preopen, should_switch = self._should_preopen_and_switch(now_mono, wall)
            if should_preopen and self._next_writer is None and not self._preopen_in_progress:
                target_wall = (
                    self._next_hour_wall
                    if (self._rec_cfg.split_mode == "hourly" and self._next_hour_wall is not None)
                    else wall + timedelta(seconds=max(0.0, self.preopen_lead_seconds))
                )
                self._start_preopen_async_locked(target_wall)
            if should_switch and self._next_writer is None and self._preopen_in_progress:
                need_wait_preopen = True

        if need_wait_preopen and self._preopen_switch_wait_sec > 0:
            self._preopen_done_event.wait(timeout=self._preopen_switch_wait_sec)

        with self._rlock:
            if not self._running or self._active_writer is None:
                return None
            if now_mono < self._next_slot_mono:
                return None

            frame_token = latest_real_ts if latest_real_ts is not None else (
                float(id(latest_real_frame)) if latest_real_frame is not None else None
            )
            is_new_real = (
                latest_real_frame is not None
                and frame_token is not None
                and frame_token != self._last_consumed_real_ts
            )

            if is_new_real:
                self._last_real_frame = latest_real_frame
                self._last_consumed_real_ts = frame_token
                self._consecutive_dups = 0
                is_duplicated = False
            elif self._last_real_frame is not None:
                if self._consecutive_dups < self._cam_cfg.max_cfr_duplicate_frames:
                    self._consecutive_dups += 1
                    self._duplicated_frames += 1
                    is_duplicated = True
                else:
                    # 実際にスキップされたスロット枚数（最小1）を正確に計上してスロット基準を再同期
                    overdue = max(0.0, now_mono - self._next_slot_mono)
                    skipped = max(1, int(math.floor(overdue / self._slot_interval + 1e-9)) + 1)
                    self._dropped_frames += skipped
                    self._next_slot_mono = now_mono + self._slot_interval
                    return None
            else:
                self._next_slot_mono = now_mono + self._slot_interval
                return None

            _, should_switch_now = self._should_preopen_and_switch(now_mono, wall)
            if should_switch_now:
                self._switch_segment_locked(now_mono, wall)

            assert self._last_real_frame is not None
            stamped = self._overlay.draw_timestamp(self._last_real_frame, wall, copy=True)
            if not self._enqueue_write_frame_locked(self._active_writer, stamped):
                self._dropped_frames += 1
                self._next_slot_mono += self._slot_interval
                self._logger.warning(
                    "通常録画の非同期書込キューが上限(%d枚)に達したため1フレームをドロップしました。",
                    self._write_queue_max_frames,
                )
                return None

            self._frame_index += 1
            self._segment_frames += 1
            self._total_frames += 1
            self._next_slot_mono += self._slot_interval

            buffered = self._ring_buffer.push(stamped, self._frame_index, now_mono, wall)
            packet = FramePacket(
                frame=stamped,
                frame_index=self._frame_index,
                monotonic_ts=now_mono,
                wall_ts=wall,
                is_duplicated=is_duplicated,
            )

        if buffered is not None and self._on_buffered_frame is not None:
            self._on_buffered_frame(buffered)
        return packet

    def stop_and_flush(self, timeout: float = 10.0) -> list[Path]:
        """稼働中の書込キュー全フラッシュ・プリオープン・非同期クローズを含む全パイプを安全終了する。"""
        with self._rlock:
            self._running = False
            self._preopen_generation += 1  # 進行中プリオープンをキャンセル扱いへ
            active_writer = self._active_writer
            next_writer = self._next_writer
            preopen_thread = self._preopen_thread
            write_thread = self._write_thread
            self._active_writer = None
            self._next_writer = None
            self._preopen_thread = None
            self._write_thread = None

        # 1. 書込スレッドへ終了指令を投入し、キュー内残存フレームの全フラッシュ完了をロック外で待機
        if write_thread is not None:
            self._enqueue_write_cmd("stop")
            if write_thread.is_alive() and write_thread is not threading.current_thread():
                write_thread.join(timeout=timeout)

        # 2. 進行中プリオープンスレッドの終了をロック外で待機（完了時に自動クローズ＆破棄される）
        if preopen_thread is not None and preopen_thread.is_alive() and preopen_thread is not threading.current_thread():
            preopen_thread.join(timeout=min(5.0, timeout))

        # 3. 念のため残存したプリオープン済みパイプおよび最新の非同期クローズスレッド一覧を回収
        with self._rlock:
            extra_next = self._next_writer
            self._next_writer = None
            self._preopen_in_progress = False
            self._preopen_target_path = None
            self._preopen_done_event.set()
            pending_threads = list(self._close_threads)

        completed: list[Path] = []
        for writer in (active_writer, next_writer, extra_next):
            if writer is None:
                continue
            path = writer.output_path
            try:
                writer.close(timeout=timeout)
                if writer.frames_written > 0 and path.exists() and path.stat().st_size > 0:
                    self._storage_manager.enqueue_transfer(path, is_event=False)
                    completed.append(path)
                elif path.exists():
                    path.unlink(missing_ok=True)
            except Exception as exc:
                self._logger.error("パイプ停止クローズ中にエラー (%s): %s", path.name, exc)

        for th in pending_threads:
            if th.is_alive():
                th.join(timeout=timeout)
        return completed
