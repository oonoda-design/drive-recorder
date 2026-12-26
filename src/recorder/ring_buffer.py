"""第3層：JPEG 1回圧縮再利用型のプリトリガ・リングバッファ。

採用フレームを1回だけJPEG圧縮して保持し、record_fps * pre_trigger_seconds の件数上限と
monotonic_ts 経過秒数上限の両面で過去N秒間のプリトリガ映像を省メモリ維持する。
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
import threading

import cv2
import numpy as np

from recorder.models import BufferedFrame


class PreTriggerRingBuffer:
    """過去N秒間の採用フレームをJPEG圧縮済みで循環保持するスレッドセーフバッファ。"""

    def __init__(
        self,
        record_fps: int,
        pre_trigger_seconds: int,
        jpeg_quality: int = 80,
    ) -> None:
        if record_fps < 1:
            raise ValueError("record_fps は 1 以上で指定してください。")
        if pre_trigger_seconds < 1:
            raise ValueError("pre_trigger_seconds は 1 以上で指定してください。")
        if not (1 <= jpeg_quality <= 100):
            raise ValueError("jpeg_quality は 1〜100 の範囲で指定してください。")

        self._record_fps = int(record_fps)
        self._pre_trigger_seconds = float(pre_trigger_seconds)
        self._jpeg_quality = int(jpeg_quality)
        self._maxlen = max(1, int(record_fps * pre_trigger_seconds))
        self._rlock = threading.RLock()
        self._buffer: deque[BufferedFrame] = deque(maxlen=self._maxlen)

    @property
    def maxlen(self) -> int:
        """リングバッファの最大保持フレーム数を返す。"""
        return self._maxlen

    @property
    def pre_trigger_seconds(self) -> float:
        """保持対象とするプリトリガ秒数を返す。"""
        return self._pre_trigger_seconds

    @property
    def jpeg_quality(self) -> int:
        """JPEG圧縮品質を返す。"""
        return self._jpeg_quality

    @property
    def count(self) -> int:
        """現在バッファに保持されているフレーム数を返す。"""
        with self._rlock:
            return len(self._buffer)

    @property
    def total_bytes(self) -> int:
        """現在保持しているJPEGバイト列の合計サイズ（バイト）を返す。"""
        with self._rlock:
            return sum(len(item.jpeg_bytes) for item in self._buffer)

    def push(
        self,
        frame: np.ndarray,
        frame_index: int,
        monotonic_ts: float,
        wall_ts: datetime,
    ) -> BufferedFrame:
        """フレームを1回だけJPEG圧縮して格納し、件数・時間超過した古いフレームを破棄する。"""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"BGR 3chフレームを指定してください: shape={frame.shape}")

        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok:
            raise RuntimeError(f"リングバッファ用JPEG圧縮に失敗しました: frame_index={frame_index}")

        height, width = int(frame.shape[0]), int(frame.shape[1])
        item = BufferedFrame(
            jpeg_bytes=encoded.tobytes(),
            frame_index=int(frame_index),
            monotonic_ts=float(monotonic_ts),
            wall_ts=wall_ts,
            width=width,
            height=height,
        )

        with self._rlock:
            self._buffer.append(item)
            self._evict_expired_locked(float(monotonic_ts))
        return item

    def _evict_expired_locked(self, now_mono: float) -> None:
        """RLock保持下で monotonic_ts 経過秒数が上限を超えた古いフレームを先頭から破棄する。"""
        while len(self._buffer) > 1:
            oldest = self._buffer[0]
            if (now_mono - oldest.monotonic_ts) > self._pre_trigger_seconds:
                self._buffer.popleft()
            else:
                break

    def snapshot(self) -> list[BufferedFrame]:
        """RLock保護下で現在のプリトリガ用 BufferedFrame 群を浅いコピーリストで返す。"""
        with self._rlock:
            return list(self._buffer)

    def clear(self) -> None:
        """バッファ内の保持フレームをすべて破棄する。"""
        with self._rlock:
            self._buffer.clear()
