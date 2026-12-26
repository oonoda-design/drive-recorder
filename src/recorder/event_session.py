"""第4層：単一イベント録画セッション管理。

プリトリガJPEGの低負荷展開書出（pre_flush_pace_msペーシング）と、
ポストトリガ共有キューからの frame_index 重複排除・左上赤文字 Triggered 描画、
および BELOW_NORMAL_PRIORITY_CLASS / -threads 1 の FFmpeg 書出を担う。
"""

from __future__ import annotations

import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from recorder.config import EventConfig, RecordingConfig
from recorder.ffmpeg_writer import FFmpegPipeWriter
from recorder.models import BufferedFrame
from recorder.overlay import FrameOverlay


class EventSession:
    """単一のイベント録画ライフサイクルを実行するワーカーセッション。"""

    def __init__(
        self,
        event_id: str,
        output_path: Path,
        ffmpeg_exe: str,
        width: int,
        height: int,
        record_fps: int,
        event_config: EventConfig,
        recording_config: RecordingConfig,
        overlay: FrameOverlay,
        on_complete: Callable[[EventSession, Path, bool], None] | None = None,
        logger: logging.Logger | None = None,
        writer_factory: Callable[..., Any] = FFmpegPipeWriter,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.event_id = event_id
        self.output_path = Path(output_path)
        self._ffmpeg_exe = ffmpeg_exe
        self._width = int(width)
        self._height = int(height)
        self._record_fps = int(record_fps)
        self._event_cfg = event_config
        self._rec_cfg = recording_config
        self._overlay = overlay
        self._on_complete = on_complete
        self._logger = logger or logging.getLogger("recorder.event_session")
        self._writer_factory = writer_factory
        self._sleep_fn = sleep_fn

        self._rlock = threading.RLock()
        max_q = max(1, int(self._record_fps * self._event_cfg.queue_max_seconds))
        self._post_queue: queue.Queue[BufferedFrame] = queue.Queue(maxsize=max_q)
        self._pre_frames: list[BufferedFrame] = []
        self._last_pre_index: int = -1
        self._trigger_mono: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._writer: Any = None

        self._written_pre = 0
        self._written_post = 0
        self._dropped_post = 0
        self._succeeded = False

    @property
    def is_running(self) -> bool:
        with self._rlock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def written_pre_frames(self) -> int:
        with self._rlock:
            return self._written_pre

    @property
    def written_post_frames(self) -> int:
        with self._rlock:
            return self._written_post

    @property
    def dropped_post_frames(self) -> int:
        with self._rlock:
            return self._dropped_post

    @property
    def succeeded(self) -> bool:
        with self._rlock:
            return self._succeeded

    def enqueue_post_frame(self, frame: BufferedFrame) -> bool:
        """通常録画側から配信される共有JPEGフレームをポストトリガキューへ投入する。"""
        if self._stop_event.is_set():
            return False
        try:
            self._post_queue.put_nowait(frame)
            return True
        except queue.Full:
            with self._rlock:
                self._dropped_post += 1
            return False

    def start(
        self,
        pre_frames: list[BufferedFrame],
        last_pre_index: int,
        trigger_mono: float,
    ) -> None:
        """スナップショット確定後にバックグラウンド書出スレッドを起動する。"""
        with self._rlock:
            if self._thread is not None:
                return
            self._pre_frames = list(pre_frames)
            self._last_pre_index = int(last_pre_index)
            self._trigger_mono = float(trigger_mono)
            self._thread = threading.Thread(
                target=self._run,
                name=f"EventSessionThread-{self.event_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """進行中セッションへ打ち切り保存を指示しスレッド終了を待機する。"""
        self._stop_event.set()
        with self._rlock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def join(self, timeout: float | None = None) -> None:
        """セッションスレッドの完了を待機する。"""
        with self._rlock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _decode_jpeg(self, item: BufferedFrame) -> np.ndarray | None:
        """共有JPEGバイト列をBGRフレームへ復号し、必要時は出力解像度へ合わせる。"""
        arr = np.frombuffer(item.jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            self._logger.warning("イベントJPEGデコード失敗: event=%s frame=%d", self.event_id, item.frame_index)
            return None
        if img.shape[1] != self._width or img.shape[0] != self._height:
            img = cv2.resize(img, (self._width, self._height), interpolation=cv2.INTER_LINEAR)
        return img

    def _run(self) -> None:
        """プリトリガ展開書出→ポストトリガ重複排除書出→安全クローズを実行する。"""
        writer = self._writer_factory(
            ffmpeg_exe=self._ffmpeg_exe,
            output_path=self.output_path,
            width=self._width,
            height=self._height,
            record_fps=self._record_fps,
            video_codec=self._rec_cfg.video_codec,
            preset=self._rec_cfg.preset,
            crf=self._rec_cfg.crf,
            is_event=True,
            threads=self._event_cfg.event_threads,
            logger=self._logger,
        )
        with self._rlock:
            self._writer = writer

        ok = False
        try:
            writer.open()
            pace_sec = self._event_cfg.pre_flush_pace_ms / 1000.0

            # 1. プリトリガ区間（タイムスタンプのみ・Triggeredなし）
            for item in self._pre_frames:
                if self._stop_event.is_set():
                    break
                frame = self._decode_jpeg(item)
                if frame is None:
                    continue
                if not writer.write_frame(frame):
                    raise RuntimeError("イベントFFmpegへのプリトリガ書込に失敗しました。")
                with self._rlock:
                    self._written_pre += 1
                if pace_sec > 0:
                    self._sleep_fn(pace_sec)

            # 2. ポストトリガ区間（frame_index > last_pre_index のみ・左上赤 Triggered 描画）
            target_post_frames = max(1, int(self._record_fps * self._event_cfg.post_trigger_seconds))
            last_idx = self._last_pre_index
            post_count = 0

            while post_count < target_post_frames:
                if self._stop_event.is_set() and self._post_queue.empty():
                    break
                try:
                    item = self._post_queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue

                if item.frame_index <= last_idx:
                    continue
                last_idx = item.frame_index

                frame = self._decode_jpeg(item)
                if frame is None:
                    continue
                self._overlay.draw_triggered(frame, copy=False)
                if not writer.write_frame(frame):
                    raise RuntimeError("イベントFFmpegへのポストトリガ書込に失敗しました。")
                post_count += 1
                with self._rlock:
                    self._written_post = post_count

            ok = (self._written_pre + self._written_post) > 0
        except Exception as exc:
            self._logger.error("イベントセッション異常終了 (%s): %s", self.event_id, exc)
            ok = False
        finally:
            try:
                writer.close(timeout=10.0)
            except Exception as exc:
                self._logger.warning("イベントFFmpegクローズ時に警告 (%s): %s", self.event_id, exc)
            with self._rlock:
                self._writer = None
                self._succeeded = ok and self.output_path.exists() and self.output_path.stat().st_size > 0
                final_ok = self._succeeded
            # デッドロック防止のため完了通知はロック外で呼び出す
            if self._on_complete is not None:
                self._on_complete(self, self.output_path, final_ok)
