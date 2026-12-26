"""第2層：システム保護・OS電源管理・FFmpegパス解決・SSD事前検査。

多重起動防止ロック、Windowsスリープ抑止API、FFmpeg実行ファイル解決、
および内蔵SSDステージング領域の書込・空き容量事前検査を提供する。
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Callable, IO

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
BYTES_PER_GB = 1024 ** 3


class InstanceAlreadyRunningError(RuntimeError):
    """排他ロック取得失敗（多重起動検知）時に送出される例外。"""


class SystemGuard:
    """OSレベルの保護・電源管理・外部バイナリ解決・ディスク事前検証を担う基盤クラス。"""

    def __init__(
        self,
        lock_path: Path = Path(".recorder.lock"),
        logger: logging.Logger | None = None,
        execution_state_fn: Callable[[int], int] | None = None,
    ) -> None:
        self._lock_path = Path(lock_path)
        self._logger = logger or logging.getLogger("recorder.system_guard")
        self._execution_state_fn = execution_state_fn
        self._rlock = threading.RLock()
        self._lock_file: IO[bytes] | None = None

    @property
    def lock_path(self) -> Path:
        """管理対象の排他ロックファイルパスを返す。"""
        return self._lock_path

    @property
    def is_locked(self) -> bool:
        """現在このインスタンスが排他ロックを保持しているかを返す。"""
        with self._rlock:
            return self._lock_file is not None

    def acquire_instance_lock(self) -> None:
        """./.recorder.lock に対するOS排他ロックを取得する。取得失敗時は多重起動例外を送出する。"""
        with self._rlock:
            if self._lock_file is not None:
                return
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            fp = self._lock_path.open("a+b")
            try:
                fp.seek(0, os.SEEK_END)
                if fp.tell() == 0:
                    fp.write(b" ")
                    fp.flush()
                fp.seek(0)
                if os.name == "nt":
                    msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                fp.close()
                raise InstanceAlreadyRunningError(
                    f"既に別プロセスが稼働中です（ロック取得失敗: {self._lock_path}）"
                ) from exc

            # ロック取得成功後、先頭1バイト以降も含めPID情報を記録（先頭ロック領域を維持）
            try:
                fp.seek(0)
                fp.write(f"{os.getpid()}\n".encode("ascii"))
                fp.flush()
            except OSError:
                pass
            self._lock_file = fp
            self._logger.info("排他ロックを取得しました: %s (pid=%d)", self._lock_path, os.getpid())

    def release_instance_lock(self) -> None:
        """取得済みの排他ロックを解放し、ロックファイルを削除する（冪等）。"""
        with self._rlock:
            fp = self._lock_file
            if fp is None:
                return
            self._lock_file = None
            try:
                fp.seek(0)
                if os.name == "nt":
                    msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            except OSError as exc:
                self._logger.warning("排他ロック解除時に警告が発生しました: %s", exc)
            finally:
                try:
                    fp.close()
                except OSError:
                    pass
            try:
                self._lock_path.unlink(missing_ok=True)
            except OSError as exc:
                self._logger.warning("ロックファイル削除時に警告が発生しました: %s", exc)
            self._logger.info("排他ロックを解放しました: %s", self._lock_path)

    def _call_execution_state(self, flags: int) -> bool:
        """SetThreadExecutionState を安全に呼び出す内部ヘルパー。"""
        fn = self._execution_state_fn
        if fn is None:
            if sys.platform != "win32":
                return False
            try:
                fn = ctypes.windll.kernel32.SetThreadExecutionState
            except (AttributeError, OSError) as exc:
                self._logger.warning("Windows電源API取得に失敗しました: %s", exc)
                return False
        result = fn(flags)
        if result == 0:
            self._logger.warning("SetThreadExecutionState(0x%08X) が失敗しました。", flags)
            return False
        return True

    def keep_awake(self) -> bool:
        """Windowsの自動スリープを抑止する（30秒周期での定期再適用にも対応）。"""
        return self._call_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    def restore_sleep(self) -> bool:
        """Windowsの自動スリープ抑止を解除する。"""
        return self._call_execution_state(ES_CONTINUOUS)

    @staticmethod
    def resolve_ffmpeg_executable(
        configured_path: str = "",
        which_fn: Callable[[str], str | None] = shutil.which,
    ) -> str:
        """FFmpeg実行ファイルパスを環境変数展開・ディレクトリ補完・PATH検索で解決する。"""
        raw = configured_path.strip()
        exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"

        if raw:
            expanded = os.path.expandvars(os.path.expanduser(raw))
            candidate = Path(expanded)
            try:
                if candidate.is_dir():
                    candidate = candidate / exe_name
                if not candidate.is_file():
                    raise OSError(f"指定されたFFmpeg実行ファイルが存在しません: {candidate}")
                if not os.access(candidate, os.R_OK):
                    raise OSError(f"指定されたFFmpeg実行ファイルへアクセスできません: {candidate}")
                if os.name != "nt" and not os.access(candidate, os.X_OK):
                    raise OSError(f"指定されたFFmpegに実行権限がありません: {candidate}")
                return str(candidate)
            except OSError as exc:
                raise OSError(f"FFmpegパス解決に失敗しました ({configured_path}): {exc}") from exc

        try:
            found = which_fn("ffmpeg")
        except OSError as exc:
            raise OSError(f"PATHからのFFmpeg検索中にアクセスエラーが発生しました: {exc}") from exc
        if not found:
            raise OSError("FFmpeg実行ファイルがPATH上に見つかりません。config.tomlでパスを指定してください。")
        return found

    @staticmethod
    def verify_staging_disk(
        staging_dir: Path,
        min_free_gb: float,
        disk_usage_fn: Callable[[Path], object] = shutil.disk_usage,
    ) -> float:
        """内蔵SSDステージング領域の書込権限と最低空き容量を事前検証する。"""
        if min_free_gb <= 0:
            raise ValueError("min_free_gb は正の値で指定してください。")
        target_dir = Path(staging_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        probe_file = target_dir / f".disk_probe_{os.getpid()}_{time.time_ns()}.tmp"
        try:
            with probe_file.open("wb") as fp:
                fp.write(b"disk_probe_ok")
                fp.flush()
                os.fsync(fp.fileno())
        except OSError as exc:
            raise OSError(f"ステージング領域への書込テストに失敗しました ({target_dir}): {exc}") from exc
        finally:
            try:
                probe_file.unlink(missing_ok=True)
            except OSError:
                pass

        try:
            usage = disk_usage_fn(target_dir)
            free_gb = float(usage.free) / BYTES_PER_GB
        except OSError as exc:
            raise OSError(f"ステージング領域の空き容量取得に失敗しました ({target_dir}): {exc}") from exc

        if free_gb < min_free_gb:
            raise OSError(
                f"ステージング領域の空き容量不足です: 空き {free_gb:.2f}GB < 最低基準 {min_free_gb:.2f}GB ({target_dir})"
            )
        return free_gb
