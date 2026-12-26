"""第2層：FFmpegサブプロセスへの rawvideo (BGR24) パイプ書込制御。

技術スパイクで検証済みのフラグメントMP4設定（-tune zerolatency -g <record_fps>
-keyint_min <record_fps> -sc_threshold 0 -movflags frag_keyframe+empty_moov+default_base_moof
-flush_packets 1）と、stderr常時ドレイン・安全回収をカプセル化する。
"""

from __future__ import annotations

from collections import deque
import logging
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable

import numpy as np

STDERR_RING_CAPACITY = 20


class FFmpegPipeWriter:
    """FFmpegサブプロセスとの標準入力パイプ制御および安全終了を担うクラス。"""

    def __init__(
        self,
        ffmpeg_exe: str,
        output_path: Path,
        width: int,
        height: int,
        record_fps: int,
        video_codec: str = "libx264",
        preset: str = "ultrafast",
        crf: int = 23,
        pix_fmt: str = "yuv420p",
        is_event: bool = False,
        threads: int | None = None,
        logger: logging.Logger | None = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        if width <= 0 or height <= 0 or record_fps <= 0:
            raise ValueError("width / height / record_fps は正の整数で指定してください。")
        self.ffmpeg_exe = ffmpeg_exe
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.record_fps = int(record_fps)
        self.video_codec = video_codec
        self.preset = preset
        self.crf = int(crf)
        self.pix_fmt = pix_fmt
        self.is_event = bool(is_event)
        self.threads = threads
        self._logger = logger or logging.getLogger("recorder.ffmpeg_writer")
        self._popen_fn = popen_fn

        self._rlock = threading.RLock()
        self._proc: Any = None
        self._stderr_lines: deque[str] = deque(maxlen=STDERR_RING_CAPACITY)
        self._stderr_thread: threading.Thread | None = None
        self._frames_written = 0
        self._returncode: int | None = None

    @property
    def is_open(self) -> bool:
        """FFmpegサブプロセスがオープン中かを返す。"""
        with self._rlock:
            return self._proc is not None

    @property
    def frames_written(self) -> int:
        """正常にパイプへ書き込んだフレーム総数を返す。"""
        with self._rlock:
            return self._frames_written

    @property
    def returncode(self) -> int | None:
        """クローズ後に確定したFFmpeg終了コードを返す。"""
        with self._rlock:
            return self._returncode

    @property
    def recent_stderr_lines(self) -> list[str]:
        """stderrリーダースレッドが保持する直近最大20行のコピーを返す。"""
        with self._rlock:
            return list(self._stderr_lines)

    def build_command(self) -> list[str]:
        """フラグメントMP4および1秒間隔キーフレーム確定を備えたFFmpeg起動引数を組み立てる。"""
        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.width}x{self.height}",
            "-pix_fmt", "bgr24",
            "-r", str(self.record_fps),
            "-i", "-",
            "-c:v", self.video_codec,
            "-preset", self.preset,
            "-tune", "zerolatency",
            "-crf", str(self.crf),
            "-pix_fmt", self.pix_fmt,
            "-g", str(self.record_fps),
            "-keyint_min", str(self.record_fps),
            "-sc_threshold", "0",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            "-flush_packets", "1",
        ]
        if self.threads is not None:
            cmd.extend(["-threads", str(self.threads)])
        cmd.append(str(self.output_path))
        return cmd

    def _compute_creationflags(self) -> int:
        """Windows環境向けのプロセス生成フラグ（非表示＋イベント時低優先度）を返す。"""
        if os.name != "nt":
            return 0
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if self.is_event:
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        return flags

    def _drain_stderr(self, pipe: Any) -> None:
        """FFmpegのstderrを常時読み取り、パイプ詰まり防止と直近20行保持を行う。"""
        try:
            for raw_line in iter(pipe.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").rstrip()
                with self._rlock:
                    self._stderr_lines.append(text)
        except OSError:
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def open(self) -> None:
        """FFmpegサブプロセスを起動し、stderrリーダースレッドを開始する。"""
        with self._rlock:
            if self._proc is not None:
                return
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_lines.clear()
            self._frames_written = 0
            self._returncode = None

            cmd = self.build_command()
            kwargs: dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stderr": subprocess.PIPE,
            }
            creationflags = self._compute_creationflags()
            if creationflags:
                kwargs["creationflags"] = creationflags

            proc = self._popen_fn(cmd, **kwargs)
            if proc.stdin is None or proc.stderr is None:
                raise RuntimeError("FFmpegプロセスの stdin / stderr パイプ確保に失敗しました。")

            self._proc = proc
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                name=f"FFmpegStderrThread-{self.output_path.name}",
                daemon=True,
            )
            self._stderr_thread.start()

    def write_frame(self, frame: np.ndarray) -> bool:
        """BGR24フレームをFFmpeg標準入力パイプへ書き込み即時フラッシュする。"""
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            self._logger.error(
                "不正なフレーム形式です: shape=%s dtype=%s (期待: (%d, %d, 3) uint8)",
                frame.shape, frame.dtype, self.height, self.width,
            )
            return False

        with self._rlock:
            proc = self._proc
            if proc is None or proc.stdin is None:
                self._logger.error("FFmpegパイプが未オープンのため書き込みできません: %s", self.output_path)
                return False
            try:
                proc.stdin.write(frame.tobytes())
                proc.stdin.flush()
                self._frames_written += 1
                return True
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._dump_stderr(f"FFmpegパイプ書込失敗 ({exc})")
                return False

    def close(self, timeout: float = 10.0, terminate_grace: float = 2.0) -> None:
        """stdinを閉じてFFmpeg正常終了を待機し、タイムアウト時はterminate/killで安全回収する。"""
        with self._rlock:
            proc = self._proc
            stderr_thread = self._stderr_thread
            if proc is None:
                return
            self._proc = None
            self._stderr_thread = None

        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass

        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._logger.warning(
                "FFmpeg終了待機がタイムアウト(%.1f秒)したため terminate() を発行します: %s",
                timeout, self.output_path,
            )
            proc.terminate()
            try:
                proc.wait(timeout=terminate_grace)
            except subprocess.TimeoutExpired:
                self._logger.error(
                    "FFmpegが terminate() に応答しないため強制 kill() を発行します: %s",
                    self.output_path,
                )
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass

        if stderr_thread is not None:
            stderr_thread.join(timeout=3.0)

        self._returncode = getattr(proc, "returncode", None)
        if self._returncode not in (0, None):
            self._dump_stderr(f"FFmpegが非ゼロ終了コード({self._returncode})で終了しました")

    def _dump_stderr(self, reason: str) -> None:
        """保持しているstderr直近20行をエラーログへダンプする。"""
        lines = self.recent_stderr_lines
        body = "\n".join(lines) if lines else "(stderr出力なし)"
        self._logger.error("%s [%s] stderr直近%d行:\n%s", reason, self.output_path.name, len(lines), body)
