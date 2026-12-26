"""第3層：USB Webカメラの非占有列挙・機種照合・MJPGオープン・実解像度追従。

DirectShow での FFmpeg 新旧デバイス一覧パース、device_id 0〜3 自動走査、
CAP_PROP_FOURCC="MJPG" 明示設定、テストフレーム最大5回読込による実解像度確定を提供する。
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from recorder.config import CameraConfig
from recorder.models import CameraDeviceInfo, ErrorReason

AUTO_SCAN_DEVICE_IDS: tuple[int, ...] = (0, 1, 2, 3)
MAX_PROBE_FRAMES = 5
_DSHOW_QUOTED_RE = re.compile(r'"([^"]+)"')
_DSHOW_V5_VIDEO_RE = re.compile(r'"([^"]+)"\s*\(video\)', re.IGNORECASE)


def _decode_ffmpeg_output(raw: bytes) -> str:
    """FFmpeg出力バイト列をUTF-8優先・失敗時CP932で復号する。"""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp932", errors="replace")


def _parse_dshow_video_devices(text: str) -> list[CameraDeviceInfo]:
    """FFmpeg 5.x+ および 4.x 以前の DirectShow video デバイス一覧をパースする。"""
    lines = text.splitlines()
    # 1. FFmpeg 5.x+ 書式: "デバイス名" (video)（Alternative name 除外）
    v5_names: list[str] = []
    for line in lines:
        if "Alternative name" in line:
            continue
        match = _DSHOW_V5_VIDEO_RE.search(line)
        if match:
            v5_names.append(match.group(1))
    if v5_names:
        return [CameraDeviceInfo(device_id=i, name=name) for i, name in enumerate(v5_names)]

    # 2. FFmpeg 4.x 以前書式: DirectShow video devices セクション内を抽出
    v4_names: list[str] = []
    in_video_section = False
    for line in lines:
        lower = line.lower()
        if "directshow video devices" in lower:
            in_video_section = True
            continue
        if "directshow audio devices" in lower:
            in_video_section = False
            continue
        if not in_video_section or "Alternative name" in line:
            continue
        match = _DSHOW_QUOTED_RE.search(line)
        if match:
            v4_names.append(match.group(1))
    return [CameraDeviceInfo(device_id=i, name=name) for i, name in enumerate(v4_names)]


def _resolve_backend_flag(backend: str) -> int:
    """設定文字列から OpenCV VideoCapture バックエンド定数を返す。"""
    key = backend.strip().lower()
    if key == "dshow":
        return int(getattr(cv2, "CAP_DSHOW", 700))
    if key == "msmf":
        return int(getattr(cv2, "CAP_MSMF", 1400))
    return int(getattr(cv2, "CAP_ANY", 0))


def _fourcc_to_str(val: float) -> str:
    """OpenCV の CAP_PROP_FOURCC 数値から4文字コード文字列へ変換する。"""
    iv = int(val)
    chars = [chr((iv >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)


class CameraCapture:
    """USB Webカメラの列挙・照合・オープン・フレーム取得・排他解放を担うクラス。"""

    def __init__(
        self,
        config: CameraConfig,
        ffmpeg_exe: str = "ffmpeg",
        logger: logging.Logger | None = None,
        run_cmd_fn: Callable[..., Any] = subprocess.run,
        capture_factory: Callable[[int, int], Any] = cv2.VideoCapture,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._ffmpeg_exe = ffmpeg_exe
        self._logger = logger or logging.getLogger("recorder.camera")
        self._run_cmd_fn = run_cmd_fn
        self._capture_factory = capture_factory
        self._monotonic_fn = monotonic_fn

        self._rlock = threading.RLock()
        self._cap: Any = None
        self._active_device_id: int | None = None
        self._active_device_name: str = ""
        self._actual_width: int = int(config.width)
        self._actual_height: int = int(config.height)

    @property
    def is_opened(self) -> bool:
        """カメラデバイスがオープン状態かを返す。"""
        with self._rlock:
            return self._cap is not None and bool(self._cap.isOpened())

    @property
    def active_device_id(self) -> int | None:
        """現在オープン中のカメラ番号を返す。"""
        with self._rlock:
            return self._active_device_id

    @property
    def active_device_name(self) -> str:
        """現在オープン中のカメラ機種名を返す。"""
        with self._rlock:
            return self._active_device_name

    @property
    def actual_resolution(self) -> tuple[int, int]:
        """テストフレームで確定した実解像度 (width, height) を返す。"""
        with self._rlock:
            return (self._actual_width, self._actual_height)

    @staticmethod
    def list_devices(
        ffmpeg_exe: str,
        run_cmd_fn: Callable[..., Any] = subprocess.run,
        timeout: float = 5.0,
        logger: logging.Logger | None = None,
    ) -> list[CameraDeviceInfo] | None:
        """FFmpeg dshow 非占有コマンドで接続ビデオデバイス一覧を列挙する。"""
        log = logger or logging.getLogger("recorder.camera")
        cmd = [ffmpeg_exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "timeout": timeout,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = run_cmd_fn(cmd, **kwargs)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("FFmpegによるカメラ一覧取得に失敗しました: %s", exc)
            return None

        raw_stderr = proc.stderr if isinstance(proc.stderr, (bytes, bytearray)) else str(proc.stderr or "").encode("utf-8")
        decoded = _decode_ffmpeg_output(bytes(raw_stderr))
        return _parse_dshow_video_devices(decoded)

    def _select_target_device(self) -> tuple[int | None, str, ErrorReason]:
        """expected_name 照合と device_id 0〜3 自動走査でオープン対象カメラを決定する。"""
        expected = self._config.expected_name.strip()
        requested_id = int(self._config.device_id)
        if not expected or self._config.backend.strip().lower() == "msmf":
            return requested_id, "", ErrorReason.NONE

        devices = self.list_devices(
            self._ffmpeg_exe,
            run_cmd_fn=self._run_cmd_fn,
            logger=self._logger,
        )
        if devices is None:
            self._logger.warning("デバイス一覧を取得できないため設定device_id=%dでフォールバック接続します。", requested_id)
            return requested_id, "", ErrorReason.NONE
        if not devices:
            self._logger.warning("利用可能なDirectShowビデオデバイスが検出されませんでした。")
            return None, "", ErrorReason.CAMERA_DISCONNECTED

        by_id = {d.device_id: d.name for d in devices}
        expected_lower = expected.lower()

        if requested_id in by_id and expected_lower in by_id[requested_id].lower():
            return requested_id, by_id[requested_id], ErrorReason.NONE

        for scan_id in AUTO_SCAN_DEVICE_IDS:
            if scan_id in by_id and expected_lower in by_id[scan_id].lower():
                self._logger.warning(
                    "設定device_id=%dで一致しなかったため自動走査で device_id=%d (%s) を選択しました。",
                    requested_id, scan_id, by_id[scan_id],
                )
                return scan_id, by_id[scan_id], ErrorReason.NONE

        if requested_id in by_id:
            self._logger.error(
                "カメラ機種名不一致: device_id=%d は '%s'（期待: '%s'）。誤録画防止のためオープンを中止します。",
                requested_id, by_id[requested_id], expected,
            )
            return None, "", ErrorReason.CAMERA_MISMATCH

        self._logger.warning(
            "期待カメラ '%s'（device_id=%d）が未認識です。検出一覧=%s",
            expected, requested_id, [(d.device_id, d.name) for d in devices],
        )
        return None, "", ErrorReason.CAMERA_DISCONNECTED

    def _build_open_params(self) -> list[int]:
        """VideoCapture コンストラクタの params 引数（FOURCC・解像度・FPS一括指定）を構築する。"""
        params: list[int] = []
        fourcc = self._config.fourcc.strip()
        if len(fourcc) == 4:
            params.extend([int(cv2.CAP_PROP_FOURCC), int(cv2.VideoWriter_fourcc(*fourcc))])
        params.extend([
            int(cv2.CAP_PROP_FRAME_WIDTH), int(self._config.width),
            int(cv2.CAP_PROP_FRAME_HEIGHT), int(self._config.height),
            int(cv2.CAP_PROP_FPS), int(round(self._config.fps)),
        ])
        return params

    def _open_with_params_or_fallback(self, target_id: int, api_pref: int) -> tuple[Any, bool]:
        """params一括指定オープンを優先し、非対応環境・2引数モック時は従来オープン＋cap.setへフォールバックする。"""
        params = self._build_open_params()
        try:
            cap = self._capture_factory(target_id, api_pref, params)
            if cap is not None and cap.isOpened():
                return cap, True
            if cap is not None:
                cap.release()
        except TypeError:
            # 2引数モックファクトリや params 非対応OpenCV環境向けフォールバック
            pass

        cap = self._capture_factory(target_id, api_pref)
        return cap, False

    def resolve_and_open(self) -> tuple[bool, ErrorReason]:
        """機種照合・params一括MJPGオープン・テストフレーム最大5回読込による実解像度確定を行う。"""
        with self._rlock:
            self.release()
            target_id, dev_name, err = self._select_target_device()
            if err != ErrorReason.NONE or target_id is None:
                return False, err

            api_pref = _resolve_backend_flag(self._config.backend)
            cap, used_params = self._open_with_params_or_fallback(target_id, api_pref)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._logger.warning("カメラのオープンに失敗しました: device_id=%d", target_id)
                return False, ErrorReason.CAMERA_DISCONNECTED

            fourcc = self._config.fourcc.strip()
            if not used_params:
                if len(fourcc) == 4:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._config.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._config.height))
                cap.set(cv2.CAP_PROP_FPS, float(self._config.fps))

            actual_shape: tuple[int, int] | None = None
            for _ in range(MAX_PROBE_FRAMES):
                ok, frame = cap.read()
                if ok and frame is not None and frame.ndim == 3 and frame.shape[0] > 0 and frame.shape[1] > 0:
                    actual_shape = (int(frame.shape[1]), int(frame.shape[0]))
                    break

            if actual_shape is None:
                cap.release()
                self._logger.warning("テストフレーム(%d回)の取得に失敗しました: device_id=%d", MAX_PROBE_FRAMES, target_id)
                return False, ErrorReason.CAMERA_DISCONNECTED

            got_fourcc = ""
            if hasattr(cap, "get"):
                try:
                    got_fourcc = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
                except Exception:
                    got_fourcc = ""
            if len(fourcc) == 4 and got_fourcc and got_fourcc != fourcc:
                self._logger.warning(
                    "カメラ読み戻しFOURCCが設定値と異なります: 実測=%r, 設定=%r (used_params=%s)",
                    got_fourcc, fourcc, used_params,
                )

            actual_w, actual_h = actual_shape
            if (actual_w, actual_h) != (int(self._config.width), int(self._config.height)):
                self._logger.warning(
                    "カメラ実解像度が設定値と異なります: 実解像度=%dx%d, 設定=%dx%d（実解像度を採用します）",
                    actual_w, actual_h, self._config.width, self._config.height,
                )

            self._cap = cap
            self._active_device_id = target_id
            self._active_device_name = dev_name or f"Camera #{target_id}"
            self._actual_width = actual_w
            self._actual_height = actual_h
            self._logger.info(
                "カメラをオープンしました: device_id=%d (%s) 解像度=%dx%d fourcc=%r (params=%s)",
                target_id, self._active_device_name, actual_w, actual_h, got_fourcc or "N/A", used_params,
            )
            return True, ErrorReason.NONE

    def read_frame(self) -> tuple[bool, np.ndarray | None, float]:
        """カメラから最新フレームを1枚取得し (成功可否, フレーム, monotonic_ts) を返す。"""
        with self._rlock:
            ts = float(self._monotonic_fn())
            if self._cap is None or not self._cap.isOpened():
                return False, None, ts
            ok, frame = self._cap.read()
            ts = float(self._monotonic_fn())
            if not ok or frame is None:
                return False, None, ts
            return True, frame, ts

    def release(self) -> None:
        """カメラデバイスを完全に排他解放する（STOPPED/ERROR時のOSカメラアプリ共存対応）。"""
        with self._rlock:
            cap = self._cap
            self._cap = None
            self._active_device_id = None
            self._active_device_name = ""
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:
                    self._logger.warning("カメラ解放時に警告が発生しました: %s", exc)
