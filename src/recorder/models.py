"""第1層：ドライブレコーダーシステムのデータモデル定義。

上位層への依存を持たない純粋なデータ型（列挙型・データクラス）を定義する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

import numpy as np


_STATE_PRIORITY: dict[str, int] = {
    "ERROR": 4,
    "STOPPED": 3,
    "EVENT_RECORDING": 2,
    "RECORDING": 1,
}


class RecorderState(Enum):
    """録画システムの単一運用状態。

    優先順位は ERROR(4) > STOPPED(3) > EVENT_RECORDING(2) > RECORDING(1) とする。
    """

    ERROR = "ERROR"
    STOPPED = "STOPPED"
    EVENT_RECORDING = "EVENT_RECORDING"
    RECORDING = "RECORDING"

    @property
    def priority(self) -> int:
        """状態の優先順位（値が大きいほど高優先）を返す。"""
        return _STATE_PRIORITY[self.value]

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, RecorderState):
            return NotImplemented
        return self.priority < other.priority

    def __le__(self, other: object) -> bool:
        if not isinstance(other, RecorderState):
            return NotImplemented
        return self.priority <= other.priority

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, RecorderState):
            return NotImplemented
        return self.priority > other.priority

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, RecorderState):
            return NotImplemented
        return self.priority >= other.priority

    @classmethod
    def highest_priority(cls, *states: RecorderState) -> RecorderState:
        """与えられた複数状態から最も優先順位の高い状態を返す。"""
        if not states:
            raise ValueError("少なくとも1つの RecorderState を指定してください。")
        return max(states, key=lambda s: s.priority)


class ErrorReason(Enum):
    """異常発生時の主原因を表す列挙型。"""

    NONE = "NONE"
    CAMERA_DISCONNECTED = "CAMERA_DISCONNECTED"
    CAMERA_MISMATCH = "CAMERA_MISMATCH"
    STORAGE_DISCONNECTED = "STORAGE_DISCONNECTED"
    DISK_EMERGENCY = "DISK_EMERGENCY"
    FFMPEG_ERROR = "FFMPEG_ERROR"


@dataclass(frozen=True)
class CameraDeviceInfo:
    """列挙されたカメラデバイスの識別情報。"""

    device_id: int
    name: str


@dataclass
class FramePacket:
    """キャプチャまたは複製補間された1フレームと時刻メタデータ。"""

    frame: np.ndarray
    frame_index: int
    monotonic_ts: float
    wall_ts: datetime
    is_duplicated: bool = False


@dataclass(frozen=True)
class BufferedFrame:
    """プリトリガ・リングバッファに保持されるJPEG圧縮済みフレーム。"""

    jpeg_bytes: bytes
    frame_index: int
    monotonic_ts: float
    wall_ts: datetime
    width: int
    height: int


@dataclass
class StorageStatus:
    """ストレージ容量監視および非同期転送状況のスナップショット。"""

    staging_free_gb: float
    staging_usage_percent: float
    archive_available: bool
    archive_free_gb: float
    pending_transfers: int = 0
    failed_transfers: int = 0
    last_transfer_mbps: float = 0.0
    warning_active: bool = False
