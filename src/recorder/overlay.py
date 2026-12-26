"""第3層：フレームへのオーバーレイ描画および診断スナップショット保存。

RecForAPB.txt 準拠の左下白タイムスタンプ・左上赤 Triggered 表示（黒縁取り下地付き）と、
起動時・再接続復帰時の ./logs/last_frame.jpg アトミック保存を提供する。
"""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path
import time

import cv2
import numpy as np

from recorder.config import OverlayConfig

COLOR_BLACK = (0, 0, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_RED = (0, 0, 255)


class FrameOverlay:
    """タイムスタンプ・トリガ状態の重畳描画とスナップショット保存を担うクラス。"""

    def __init__(
        self,
        config: OverlayConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config or OverlayConfig()
        self._logger = logger or logging.getLogger("recorder.overlay")
        self._font_face: int = getattr(cv2, self._config.font_face, cv2.FONT_HERSHEY_PLAIN)
        self._font_scale: float = float(self._config.font_scale)

    @property
    def font_face(self) -> int:
        """適用中の OpenCV フォント定数を返す。"""
        return self._font_face

    @property
    def font_scale(self) -> float:
        """適用中のフォントスケールを返す。"""
        return self._font_scale

    def format_timestamp(self, wall_ts: datetime) -> str:
        """wall_ts を設定書式＋ミリ秒3桁（YYYY-MM-DD HH:MM:SS.mmm）へ整形する。"""
        ms = wall_ts.microsecond // 1000
        return f"{wall_ts.strftime(self._config.timestamp_format)}.{ms:03d}"

    def _draw_outlined_text(
        self,
        frame: np.ndarray,
        text: str,
        org: tuple[int, int],
        fg_color: tuple[int, int, int],
    ) -> None:
        """黒縁取り下地（thickness=2）の上に前面文字（thickness=1）を描画する。"""
        cv2.putText(
            frame,
            text,
            org,
            self._font_face,
            self._font_scale,
            COLOR_BLACK,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            org,
            self._font_face,
            self._font_scale,
            fg_color,
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    def draw_timestamp(
        self,
        frame: np.ndarray,
        wall_ts: datetime,
        copy: bool = False,
    ) -> np.ndarray:
        """左下 org=(10, height - 10) へ黒縁取り付き白文字でタイムスタンプを描画する。"""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"BGR 3chフレームを指定してください: shape={frame.shape}")
        target = frame.copy() if copy else frame
        height = int(target.shape[0])
        org = (10, max(15, height - 10))
        text = self.format_timestamp(wall_ts)
        self._draw_outlined_text(target, text, org, COLOR_WHITE)
        return target

    def draw_triggered(
        self,
        frame: np.ndarray,
        copy: bool = True,
    ) -> np.ndarray:
        """左上 org=(10, 20) へ黒縁取り付き赤文字で Triggered を描画する（既定で複製）。"""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"BGR 3chフレームを指定してください: shape={frame.shape}")
        target = frame.copy() if copy else frame
        label = self._config.trigger_label
        if label:
            self._draw_outlined_text(target, label, (10, 20), COLOR_RED)
        return target

    def save_snapshot(
        self,
        frame: np.ndarray,
        snapshot_path: Path,
        jpeg_quality: int = 85,
    ) -> Path:
        """オーバーレイ済み確認用フレームを指定パスへJPEGアトミック保存する。"""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"BGR 3chフレームを指定してください: shape={frame.shape}")
        target = Path(snapshot_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        )
        if not ok:
            raise RuntimeError(f"スナップショットのJPEGエンコードに失敗しました: {target}")

        tmp_path = target.parent / f".{target.name}.{os.getpid()}_{time.time_ns()}.tmp"
        try:
            with tmp_path.open("wb") as fp:
                fp.write(encoded.tobytes())
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, target)
        except OSError:
            tmp_path.unlink(missing_ok=True)
            raise
        self._logger.info("診断スナップショットを保存しました: %s", target)
        return target
