"""第2層：ロギング基盤・CLI出力・イベントサマリー記録。

日次ローテーションUTF-8ファイルログ、タイムスタンプ付きCLI標準出力、
および ./logs/events_summary.log への即時フラッシュ1行追記を提供する。
"""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Callable, TextIO

from recorder.config import LoggingConfig

LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(threadName)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


class _DailyUtf8FileHandler(logging.Handler):
    """日付ごとに drive_recorder_YYYY-MM-DD.log へ自動切替するUTF-8ファイルハンドラ。"""

    def __init__(
        self,
        log_dir: Path,
        prefix: str = "drive_recorder",
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__()
        self._log_dir = Path(log_dir)
        self._prefix = prefix
        self._now_fn = now_fn or datetime.now
        self._current_date: str | None = None
        self._stream: TextIO | None = None
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_stream()

    @property
    def current_file_path(self) -> Path:
        """現在出力中のログファイルパスを返す。"""
        date_str = self._current_date or self._now_fn().strftime("%Y-%m-%d")
        return self._log_dir / f"{self._prefix}_{date_str}.log"

    def _ensure_stream(self) -> TextIO:
        """現在日付に対応するファイルストリームを確保し、日付変更時はローテーションする。"""
        today = self._now_fn().strftime("%Y-%m-%d")
        if self._stream is not None and self._current_date == today:
            return self._stream
        if self._stream is not None:
            self._stream.flush()
            self._stream.close()
        self._log_dir.mkdir(parents=True, exist_ok=True)
        target = self._log_dir / f"{self._prefix}_{today}.log"
        self._stream = target.open("a", encoding="utf-8", newline="\n")
        self._current_date = today
        return self._stream

    def emit(self, record: logging.LogRecord) -> None:
        """ログレコードをUTF-8ファイルへ書き込み即時フラッシュする。"""
        try:
            msg = self.format(record)
            with self.lock:
                stream = self._ensure_stream()
                stream.write(msg + "\n")
                stream.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        """開いているファイルストリームを安全にクローズする。"""
        try:
            with self.lock:
                if self._stream is not None:
                    try:
                        self._stream.flush()
                    finally:
                        self._stream.close()
                        self._stream = None
        finally:
            super().close()


class LoggerFactory:
    """標準ロギング・CLI標準出力・events_summary.log の統一管理ファクトリ。"""

    _summary_lock = threading.RLock()
    _default_summary_path: Path = Path("./logs/events_summary.log")

    @classmethod
    def setup(
        cls,
        config: LoggingConfig,
        logger_name: str = "recorder",
        console_stream: TextIO | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> logging.Logger:
        """日次ローテーションUTF-8ファイルハンドラとCLI標準出力ハンドラを構成する。"""
        cls.shutdown(logger_name)

        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT)

        file_handler = _DailyUtf8FileHandler(
            log_dir=Path(config.log_dir),
            now_fn=now_fn,
        )
        file_handler.setLevel(getattr(logging, config.level.upper(), logging.INFO))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler(console_stream or sys.stdout)
        stream_handler.setLevel(getattr(logging, config.console_level.upper(), logging.INFO))
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        with cls._summary_lock:
            cls._default_summary_path = Path(config.summary_log)

        return logger

    @classmethod
    def shutdown(cls, logger_name: str = "recorder") -> None:
        """指定ロガーの全ハンドラをフラッシュ・クローズして解除する。"""
        logger = logging.getLogger(logger_name)
        for handler in list(logger.handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                logger.removeHandler(handler)

    @classmethod
    def append_summary(
        cls,
        event_type: str,
        detail: str,
        summary_path: Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> Path:
        """状態遷移・異常発生・自動復旧の1行要約ログを即時フラッシュで追記する。"""
        ts = (now_fn or datetime.now)().strftime(LOG_DATEFMT)
        clean_type = " ".join(event_type.strip().splitlines())
        clean_detail = " ".join(detail.strip().splitlines())
        line = f"{ts} [{clean_type}] {clean_detail}\n"

        with cls._summary_lock:
            target = Path(summary_path) if summary_path is not None else cls._default_summary_path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8", newline="\n") as fp:
                fp.write(line)
                fp.flush()
                os.fsync(fp.fileno())
            return target

    @staticmethod
    def emit_pre_init_error(
        message: str,
        stream: TextIO | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        """ロガー初期化前の起動エラーを統一タイムスタンプ形式で標準エラーへ出力する。"""
        ts = (now_fn or datetime.now)().strftime(LOG_DATEFMT)
        out = stream or sys.stderr
        out.write(f"{ts} [ERROR] [MainThread] recorder.bootstrap: {message}\n")
        out.flush()
