"""第1層：TOML設定ファイルのロード・自動生成・補完・バリデーション。

統合要求仕様書（v3.0/v3.1）第3章に準拠し、型安全な設定データクラスを提供する。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import logging
from pathlib import Path
import tomllib
from typing import Any

WINDOWS_FORBIDDEN_CHARS: frozenset[str] = frozenset('\\/:*?"<>|')
VALID_SPLIT_MODES: frozenset[str] = frozenset({"elapsed", "hourly"})
VALID_RESPONSE_MODES: frozenset[str] = frozenset({"simple", "json"})
VALID_OVERFLOW_POLICIES: frozenset[str] = frozenset({"warn_only", "delete_oldest"})
VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

DEFAULT_CONFIG_TOML = """# 高信頼性ドライブレコーダーシステム 設定ファイル（自動生成）

[camera]
device_id = 0
backend = "dshow"
width = 1280
height = 720
fps = 30.0
frame_decimation = 2
fourcc = "MJPG"
expected_name = ""
max_cfr_duplicate_frames = 3
freeze_timeout_seconds = 10.0
reconnect_interval_seconds = 5.0

[ffmpeg]
executable_path = ""

[recording]
segment_seconds = 3600
split_mode = "elapsed"
file_prefix = ""
auto_start = true
video_codec = "libx264"
crf = 23
preset = "ultrafast"
normal_queue_max_seconds = 3

[storage]
staging_dir = "./staging_recordings"
temp_event_dir = "./temp_events"
archive_dir = "G:/recordings"
retention_hours = 25
archive_min_free_gb = 20.0
archive_emergency_stop_gb = 5.0
staging_min_free_gb = 2.0
staging_evacuate_free_gb = 5.0
staging_max_usage_percent = 90.0
temp_event_max_files = 10
temp_event_max_gb = 2.0
min_transfer_speed_mbps = 5.0
event_max_files = 200
event_max_total_gb = 50.0
event_overflow_policy = "warn_only"
auto_recover_staging = true
shutdown_drain_timeout_seconds = 180.0

[network]
host = "127.0.0.1"
port = 8080
response_mode = "simple"
allowed_ips = ["127.0.0.1"]
max_clients = 5
max_line_bytes = 1024
timeout_seconds = 30.0

[event]
pre_trigger_seconds = 60
post_trigger_seconds = 60
jpeg_quality = 80
max_concurrent_events = 1
min_trigger_interval_sec = 3.0
pre_flush_pace_ms = 1
queue_max_seconds = 30
event_threads = 1

[overlay]
timestamp_format = "%Y-%m-%d %H:%M:%S"
timestamp_position = "bottom_left"
trigger_label = "Triggered"
trigger_position = "top_left"
font_face = "FONT_HERSHEY_PLAIN"
font_scale = 1.0

[logging]
level = "INFO"
console_level = "INFO"
log_dir = "./logs"
summary_log = "./logs/events_summary.log"
snapshot_path = "./logs/last_frame.jpg"
"""


def _is_ascii_printable(text: str) -> bool:
    """文字列がすべてASCII印字可能文字（0x20〜0x7E）のみで構成されるか判定する。"""
    return all(0x20 <= ord(ch) <= 0x7E for ch in text)


def _coerce_field_value(section: str, key: str, raw: Any, default: Any) -> Any:
    """TOMLから読み込んだ値を既定値の型に合わせて安全に変換・検証する。"""
    if isinstance(default, bool):
        if not isinstance(raw, bool):
            raise ValueError(f"[{section}].{key} は真偽値(bool)で指定してください: {raw!r}")
        return raw
    if isinstance(default, int):
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"[{section}].{key} は整数(int)で指定してください: {raw!r}")
        return raw
    if isinstance(default, float):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"[{section}].{key} は数値(float)で指定してください: {raw!r}")
        return float(raw)
    if isinstance(default, str):
        if not isinstance(raw, str):
            raise ValueError(f"[{section}].{key} は文字列(str)で指定してください: {raw!r}")
        return raw
    if isinstance(default, list):
        if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
            raise ValueError(f"[{section}].{key} は文字列リストで指定してください: {raw!r}")
        return list(raw)
    return raw


@dataclass
class CameraConfig:
    """[camera] セクション設定。"""

    device_id: int = 0
    backend: str = "dshow"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    frame_decimation: int = 2
    fourcc: str = "MJPG"
    expected_name: str = ""
    max_cfr_duplicate_frames: int = 3
    freeze_timeout_seconds: float = 10.0
    reconnect_interval_seconds: float = 5.0


@dataclass
class FFmpegConfig:
    """[ffmpeg] セクション設定。"""

    executable_path: str = ""


@dataclass
class RecordingConfig:
    """[recording] セクション設定。"""

    segment_seconds: float = 3600.0
    split_mode: str = "elapsed"
    file_prefix: str = ""
    auto_start: bool = True
    video_codec: str = "libx264"
    crf: int = 23
    preset: str = "ultrafast"
    normal_queue_max_seconds: int = 3


@dataclass
class StorageConfig:
    """[storage] セクション設定。"""

    staging_dir: str = "./staging_recordings"
    temp_event_dir: str = "./temp_events"
    archive_dir: str = "G:/recordings"
    retention_hours: int = 25
    archive_min_free_gb: float = 20.0
    archive_emergency_stop_gb: float = 5.0
    staging_min_free_gb: float = 2.0
    staging_evacuate_free_gb: float = 5.0
    staging_max_usage_percent: float = 90.0
    temp_event_max_files: int = 10
    temp_event_max_gb: float = 2.0
    min_transfer_speed_mbps: float = 5.0
    event_max_files: int = 200
    event_max_total_gb: float = 50.0
    event_overflow_policy: str = "warn_only"
    auto_recover_staging: bool = True
    shutdown_drain_timeout_seconds: float = 180.0


@dataclass
class NetworkConfig:
    """[network] セクション設定。"""

    host: str = "127.0.0.1"
    port: int = 8080
    response_mode: str = "simple"
    allowed_ips: list[str] = field(default_factory=lambda: ["127.0.0.1"])
    max_clients: int = 5
    max_line_bytes: int = 1024
    timeout_seconds: float = 30.0


@dataclass
class EventConfig:
    """[event] セクション設定。"""

    pre_trigger_seconds: int = 60
    post_trigger_seconds: int = 60
    jpeg_quality: int = 80
    max_concurrent_events: int = 1
    min_trigger_interval_sec: float = 3.0
    pre_flush_pace_ms: int = 1
    queue_max_seconds: int = 30
    event_threads: int = 1


@dataclass
class OverlayConfig:
    """[overlay] セクション設定。"""

    timestamp_format: str = "%Y-%m-%d %H:%M:%S"
    timestamp_position: str = "bottom_left"
    trigger_label: str = "Triggered"
    trigger_position: str = "top_left"
    font_face: str = "FONT_HERSHEY_PLAIN"
    font_scale: float = 1.0


@dataclass
class LoggingConfig:
    """[logging] セクション設定。"""

    level: str = "INFO"
    console_level: str = "INFO"
    log_dir: str = "./logs"
    summary_log: str = "./logs/events_summary.log"
    snapshot_path: str = "./logs/last_frame.jpg"


_SECTION_TYPES: dict[str, type] = {
    "camera": CameraConfig,
    "ffmpeg": FFmpegConfig,
    "recording": RecordingConfig,
    "storage": StorageConfig,
    "network": NetworkConfig,
    "event": EventConfig,
    "overlay": OverlayConfig,
    "logging": LoggingConfig,
}


@dataclass
class AppConfig:
    """アプリケーション全体の設定を集約・検証するルート設定クラス。"""

    camera: CameraConfig = field(default_factory=CameraConfig)
    ffmpeg: FFmpegConfig = field(default_factory=FFmpegConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    event: EventConfig = field(default_factory=EventConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @property
    def record_fps(self) -> int:
        """間引き係数適用後の実録画FPSを算出して返す。"""
        return max(1, int(self.camera.fps // self.camera.frame_decimation))

    @classmethod
    def default_toml_text(cls) -> str:
        """デフォルトTOMLテンプレート文字列を返す。"""
        return DEFAULT_CONFIG_TOML

    @classmethod
    def load_or_create(
        cls,
        path: Path,
        logger: logging.Logger | None = None,
    ) -> AppConfig:
        """TOML設定を読み込む。未存在時は既定ファイルを作成し、不足・未知キーを警告する。"""
        log = logger or logging.getLogger("recorder.config")
        config_path = Path(path)
        if not config_path.exists():
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
            log.info("設定ファイルが存在しないため既定値で生成しました: %s", config_path)
            cfg = cls()
            cfg.validate(logger=log)
            return cfg

        raw_data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        for unknown_sec in sorted(set(raw_data.keys()) - set(_SECTION_TYPES.keys())):
            log.warning("設定ファイルに未知のセクションが含まれています: [%s]", unknown_sec)

        section_objs: dict[str, Any] = {}
        for sec_name, sec_cls in _SECTION_TYPES.items():
            default_obj = sec_cls()
            if sec_name not in raw_data:
                log.warning("設定ファイルに [%s] セクションが不足しているため既定値で補完します。", sec_name)
                section_objs[sec_name] = default_obj
                continue
            sec_raw = raw_data[sec_name]
            if not isinstance(sec_raw, dict):
                raise ValueError(f"[{sec_name}] セクションはテーブル形式で指定してください。")

            known_keys = {f.name for f in fields(sec_cls)}
            for unknown_key in sorted(set(sec_raw.keys()) - known_keys):
                log.warning("設定ファイルに未知のキーが含まれています: [%s].%s", sec_name, unknown_key)

            kwargs: dict[str, Any] = {}
            for f in fields(sec_cls):
                default_val = getattr(default_obj, f.name)
                if f.name not in sec_raw:
                    log.warning(
                        "設定キー [%s].%s が不足しているため既定値(%r)で補完します。",
                        sec_name, f.name, default_val,
                    )
                    kwargs[f.name] = default_val
                else:
                    kwargs[f.name] = _coerce_field_value(sec_name, f.name, sec_raw[f.name], default_val)
            section_objs[sec_name] = sec_cls(**kwargs)

        cfg = cls(**section_objs)
        cfg.validate(logger=log)
        return cfg

    def validate(self, logger: logging.Logger | None = None) -> None:
        """全セクションの数値範囲・ASCII文字・禁則文字・フォールバックを検証する。"""
        log = logger or logging.getLogger("recorder.config")
        self._validate_camera_and_recording()
        self._validate_storage_and_event()
        self._validate_network_and_overlay(log)

    def _validate_camera_and_recording(self) -> None:
        """[camera]・[recording]・[logging] セクションの検証。"""
        c, r, lg = self.camera, self.recording, self.logging
        if c.device_id < 0:
            raise ValueError("camera.device_id は 0 以上で指定してください。")
        if c.width <= 0 or c.height <= 0 or c.fps <= 0:
            raise ValueError("camera.width / height / fps は正の値で指定してください。")
        if c.frame_decimation < 1:
            raise ValueError("camera.frame_decimation は 1 以上で指定してください。")
        if c.max_cfr_duplicate_frames < 0:
            raise ValueError("camera.max_cfr_duplicate_frames は 0 以上で指定してください。")
        if c.freeze_timeout_seconds <= 0 or c.reconnect_interval_seconds <= 0:
            raise ValueError("camera のタイムアウト・再接続間隔は正の値で指定してください。")
        if r.segment_seconds < 5.0:
            raise ValueError("recording.segment_seconds は 5.0 秒以上で指定してください。")
        if r.split_mode not in VALID_SPLIT_MODES:
            raise ValueError(f"recording.split_mode が不正です: {r.split_mode!r}")
        if not (0 <= r.crf <= 51):
            raise ValueError("recording.crf は 0〜51 の範囲で指定してください。")
        if r.normal_queue_max_seconds < 1:
            raise ValueError("recording.normal_queue_max_seconds は 1 以上で指定してください。")
        if r.file_prefix:
            if not _is_ascii_printable(r.file_prefix):
                raise ValueError("recording.file_prefix はASCII印字可能文字のみで指定してください。")
            if any(ch in WINDOWS_FORBIDDEN_CHARS for ch in r.file_prefix):
                raise ValueError("recording.file_prefix にWindowsファイル名禁止文字は使用できません。")
        if lg.level.upper() not in VALID_LOG_LEVELS or lg.console_level.upper() not in VALID_LOG_LEVELS:
            raise ValueError("logging.level / console_level の指定が不正です。")

    def _validate_storage_and_event(self) -> None:
        """[storage]・[event] セクションの検証。"""
        s, e = self.storage, self.event
        if s.retention_hours < 0:
            raise ValueError("storage.retention_hours は 0 以上で指定してください。")
        if not (s.archive_min_free_gb > s.archive_emergency_stop_gb > 0):
            raise ValueError("storage.archive_min_free_gb > archive_emergency_stop_gb > 0 を満たす必要があります。")
        if s.staging_min_free_gb <= 0 or s.staging_evacuate_free_gb <= 0:
            raise ValueError("storage.staging_min_free_gb / staging_evacuate_free_gb は正の値で指定してください。")
        if not (0.0 < s.staging_max_usage_percent <= 100.0):
            raise ValueError("storage.staging_max_usage_percent は 0 超 100 以下で指定してください。")
        if s.temp_event_max_files < 1 or s.temp_event_max_gb <= 0:
            raise ValueError("storage.temp_event_max_files / temp_event_max_gb は正の値で指定してください。")
        if s.min_transfer_speed_mbps <= 0:
            raise ValueError("storage.min_transfer_speed_mbps は正の値で指定してください。")
        if s.event_max_files < 1 or s.event_max_total_gb <= 0:
            raise ValueError("storage.event_max_files / event_max_total_gb は正の値で指定してください。")
        if s.event_overflow_policy not in VALID_OVERFLOW_POLICIES:
            raise ValueError(f"storage.event_overflow_policy が不正です: {s.event_overflow_policy!r}")
        if s.shutdown_drain_timeout_seconds < 0:
            raise ValueError("storage.shutdown_drain_timeout_seconds は 0 以上で指定してください。")
        if not (10 <= e.pre_trigger_seconds <= 180):
            raise ValueError("event.pre_trigger_seconds は 10〜180 秒の範囲で指定してください。")
        if not (10 <= e.post_trigger_seconds <= 180):
            raise ValueError("event.post_trigger_seconds は 10〜180 秒の範囲で指定してください。")
        if not (50 <= e.jpeg_quality <= 95):
            raise ValueError("event.jpeg_quality は 50〜95 の範囲で指定してください。")
        if not (1 <= e.max_concurrent_events <= 2):
            raise ValueError("event.max_concurrent_events は 1〜2 の範囲で指定してください。")
        if e.min_trigger_interval_sec < 0 or e.pre_flush_pace_ms < 0:
            raise ValueError("event.min_trigger_interval_sec / pre_flush_pace_ms は 0 以上で指定してください。")
        if e.queue_max_seconds < 1 or e.event_threads < 1:
            raise ValueError("event.queue_max_seconds / event_threads は 1 以上で指定してください。")

    def _validate_network_and_overlay(self, log: logging.Logger) -> None:
        """[network]・[overlay] セクションの検証とフォールバック。"""
        n, o = self.network, self.overlay
        if not (1 <= n.port <= 65535):
            raise ValueError("network.port は 1〜65535 の範囲で指定してください。")
        if n.max_clients < 1 or n.max_line_bytes < 64 or n.timeout_seconds <= 0:
            raise ValueError("network.max_clients / max_line_bytes / timeout_seconds が不正です。")
        if n.response_mode not in VALID_RESPONSE_MODES:
            log.warning(
                "network.response_mode に不正値(%r)が指定されたため 'simple' へフォールバックします。",
                n.response_mode,
            )
            n.response_mode = "simple"
        if not o.timestamp_format or not _is_ascii_printable(o.timestamp_format):
            raise ValueError("overlay.timestamp_format は空でないASCII印字可能文字で指定してください。")
        if not _is_ascii_printable(o.trigger_label):
            raise ValueError("overlay.trigger_label はASCII印字可能文字のみで指定してください。")
        if o.font_scale <= 0:
            raise ValueError("overlay.font_scale は正の値で指定してください。")
