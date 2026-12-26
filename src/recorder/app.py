"""第5層：アプリケーション・オーケストレーター（8ステップ起動＆逆順安全終了）。

統合要求仕様書 第7.1節に準拠し、設定読込→ロガー→排他ロック→スリープ抑止→
FFmpeg解決→SSD検査＆リカバリ→コンポーネント組立→TCP起動と、finally逆順解放を統括する。
"""

from __future__ import annotations

import logging
from pathlib import Path
import signal
import sys
import threading
from typing import Any, Callable, TextIO

from recorder.camera import CameraCapture
from recorder.config import AppConfig
from recorder.controller import DriveRecorderController
from recorder.event_manager import EventManager
from recorder.ffmpeg_writer import FFmpegPipeWriter
from recorder.logger import LoggerFactory
from recorder.normal_recorder import NormalRecorder
from recorder.overlay import FrameOverlay
from recorder.ring_buffer import PreTriggerRingBuffer
from recorder.storage_manager import StorageManager
from recorder.system_guard import InstanceAlreadyRunningError, SystemGuard
from recorder.tcp_server import TcpCommandServer


class DriveRecorderApp:
    """8ステップ起動初期化と逆順安全終了シーケンスを統括するオーケストレーター。"""

    def __init__(
        self,
        config_path: Path = Path("config/config.toml"),
        segment_seconds_override: float | None = None,
        lock_path: Path = Path(".recorder.lock"),
        install_signals: bool = True,
        ffmpeg_resolver: Callable[[str], str] | None = None,
        writer_factory: Callable[..., Any] = FFmpegPipeWriter,
        capture_factory: Callable[[int, int], Any] | None = None,
        run_cmd_fn: Callable[..., Any] | None = None,
        disk_usage_fn: Callable[[Path], Any] | None = None,
        archive_available_fn: Callable[[Path], bool] | None = None,
        execution_state_fn: Callable[[int], int] | None = None,
        enable_background_loops: bool = True,
    ) -> None:
        self._config_path = Path(config_path)
        self._segment_seconds_override = segment_seconds_override
        self._lock_path = Path(lock_path)
        self._install_signals = install_signals
        self._ffmpeg_resolver = ffmpeg_resolver or SystemGuard.resolve_ffmpeg_executable
        self._writer_factory = writer_factory
        self._capture_factory = capture_factory
        self._run_cmd_fn = run_cmd_fn
        self._disk_usage_fn = disk_usage_fn
        self._archive_available_fn = archive_available_fn
        self._execution_state_fn = execution_state_fn
        self._enable_bg = enable_background_loops

        self._shutdown_event = threading.Event()
        self._logger: logging.Logger | None = None
        self._config: AppConfig | None = None
        self._system_guard: SystemGuard | None = None
        self._storage_manager: StorageManager | None = None
        self._camera: CameraCapture | None = None
        self._controller: DriveRecorderController | None = None
        self._tcp_server: TcpCommandServer | None = None
        self._sleep_inhibited = False
        self._started = False

    @property
    def config(self) -> AppConfig | None:
        return self._config

    @property
    def controller(self) -> DriveRecorderController | None:
        return self._controller

    @property
    def tcp_server(self) -> TcpCommandServer | None:
        return self._tcp_server

    @property
    def storage_manager(self) -> StorageManager | None:
        return self._storage_manager

    def request_shutdown(self) -> None:
        """外部（quitコマンド・シグナル）から安全終了シーケンスを要求する。"""
        self._shutdown_event.set()

    def _register_signals(self) -> None:
        """SIGINT / SIGTERM 受信時に安全終了イベントをセットするハンドラを登録する。"""
        if not self._install_signals or threading.current_thread() is not threading.main_thread():
            return

        def _handler(signum: int, _frame: Any) -> None:
            if self._logger is not None:
                self._logger.info("終了シグナル(%s)を受信しました。安全終了シーケンスを開始します。", signum)
            self.request_shutdown()

        signal.signal(signal.SIGINT, _handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handler)

    def startup(self) -> None:
        """8ステップ起動初期化シーケンスを順次実行する。"""
        # ステップ1: 設定ファイル読込・補完・バリデーション（CLI短縮オーバーライド反映）
        try:
            cfg = AppConfig.load_or_create(self._config_path)
            if self._segment_seconds_override is not None:
                cfg.recording.segment_seconds = float(self._segment_seconds_override)
                cfg.validate()
        except Exception as exc:
            LoggerFactory.emit_pre_init_error(f"設定ファイル初期化エラー: {exc}")
            raise
        self._config = cfg

        # ステップ2: ロギング基盤の初期化
        logger = LoggerFactory.setup(cfg.logging, logger_name="recorder")
        self._logger = logger
        logger.info("Drive Recorder V5 を起動しています (config=%s)", self._config_path)

        # ステップ3: 多重起動防止排他ロックの獲得
        guard = SystemGuard(
            lock_path=self._lock_path,
            logger=logger,
            execution_state_fn=self._execution_state_fn,
        )
        self._system_guard = guard
        guard.acquire_instance_lock()

        # ステップ4: Windows自動スリープ抑止の適用
        self._sleep_inhibited = guard.keep_awake()

        # ステップ5: FFmpeg実行ファイルパスの解決
        ffmpeg_exe = self._ffmpeg_resolver(cfg.ffmpeg.executable_path)
        logger.info("FFmpeg実行ファイルを解決しました: %s", ffmpeg_exe)

        # ステップ6: ストレージ構築・内蔵SSD事前検査・起動時リカバリ・転送ワーカー開始
        sm_kwargs: dict[str, Any] = {"config": cfg.storage, "logger": logger}
        if self._disk_usage_fn is not None:
            sm_kwargs["disk_usage_fn"] = self._disk_usage_fn
        if self._archive_available_fn is not None:
            sm_kwargs["archive_available_fn"] = self._archive_available_fn
        storage_mgr = StorageManager(**sm_kwargs)
        self._storage_manager = storage_mgr

        archive_ready = (
            self._archive_available_fn(Path(cfg.storage.archive_dir))
            if self._archive_available_fn is not None
            else storage_mgr._default_archive_available(Path(cfg.storage.archive_dir))
        )
        required_staging_gb = (
            cfg.storage.staging_min_free_gb
            if archive_ready
            else max(cfg.storage.staging_min_free_gb, cfg.storage.staging_evacuate_free_gb)
        )
        verify_kwargs: dict[str, Any] = {}
        if self._disk_usage_fn is not None:
            verify_kwargs["disk_usage_fn"] = self._disk_usage_fn
        free_gb = SystemGuard.verify_staging_disk(
            Path(cfg.storage.staging_dir),
            min_free_gb=required_staging_gb,
            **verify_kwargs,
        )
        logger.info("内蔵SSDステージング検査OK: 空き %.2fGB (基準 %.2fGB)", free_gb, required_staging_gb)

        if cfg.storage.auto_recover_staging:
            storage_mgr.recover_staging()
        storage_mgr.start_worker()

        # ステップ7: 全コンポーネント組立・カメラ一覧ログ・要約ログ・auto_start処理
        overlay = FrameOverlay(cfg.overlay, logger=logger)
        cam_kwargs: dict[str, Any] = {"config": cfg.camera, "ffmpeg_exe": ffmpeg_exe, "logger": logger}
        if self._run_cmd_fn is not None:
            cam_kwargs["run_cmd_fn"] = self._run_cmd_fn
        if self._capture_factory is not None:
            cam_kwargs["capture_factory"] = self._capture_factory
        camera = CameraCapture(**cam_kwargs)
        self._camera = camera

        ring_buffer = PreTriggerRingBuffer(
            record_fps=cfg.record_fps,
            pre_trigger_seconds=cfg.event.pre_trigger_seconds,
            jpeg_quality=cfg.event.jpeg_quality,
        )
        evt_kwargs: dict[str, Any] = {
            "event_config": cfg.event,
            "recording_config": cfg.recording,
            "storage_config": cfg.storage,
            "ffmpeg_exe": ffmpeg_exe,
            "overlay": overlay,
            "ring_buffer": ring_buffer,
            "storage_manager": storage_mgr,
            "logger": logger,
            "writer_factory": self._writer_factory,
        }
        if self._disk_usage_fn is not None:
            evt_kwargs["disk_usage_fn"] = self._disk_usage_fn
        event_mgr = EventManager(**evt_kwargs)

        normal_rec = NormalRecorder(
            camera_config=cfg.camera,
            recording_config=cfg.recording,
            storage_config=cfg.storage,
            ffmpeg_exe=ffmpeg_exe,
            overlay=overlay,
            ring_buffer=ring_buffer,
            storage_manager=storage_mgr,
            on_buffered_frame=event_mgr.on_frame,
            logger=logger,
            writer_factory=self._writer_factory,
        )
        controller = DriveRecorderController(
            config=cfg,
            camera=camera,
            overlay=overlay,
            normal_recorder=normal_rec,
            event_manager=event_mgr,
            storage_manager=storage_mgr,
            system_guard=guard,
            logger=logger,
            enable_background_loops=self._enable_bg,
        )
        self._controller = controller

        LoggerFactory.append_summary(
            "STARTUP",
            f"Drive Recorder V5 起動完了 (auto_start={cfg.recording.auto_start}, port={cfg.network.port})",
            summary_path=Path(cfg.logging.summary_log),
        )
        controller.start_monitor_threads()
        if cfg.recording.auto_start:
            controller.start_recording(manual=False)

        # ステップ8: TCPコマンドサーバー起動およびシグナル登録
        tcp = TcpCommandServer(
            config=cfg.network,
            controller=controller,
            on_quit=self.request_shutdown,
            logger=logger,
        )
        tcp.start()
        self._tcp_server = tcp
        self._register_signals()
        self._started = True

    def shutdown(self) -> None:
        """逆順安全終了シーケンスを実行する（例外発生時・途中起動失敗時も安全に全解放）。"""
        # 1. TCPサーバー停止
        if self._tcp_server is not None:
            try:
                self._tcp_server.stop()
            finally:
                self._tcp_server = None

        # 2. コントローラー停止（進行中イベント・通常録画の正常クローズ）
        if self._controller is not None:
            try:
                self._controller.shutdown()
            finally:
                self._controller = None

        # 3. ステージング転送ワーカーのドレイン完了待機（最大 shutdown_drain_timeout_seconds）
        if self._storage_manager is not None:
            try:
                drain_sec = self._config.storage.shutdown_drain_timeout_seconds if self._config else 180.0
                self._storage_manager.stop_and_drain(timeout=drain_sec)
            finally:
                self._storage_manager = None

        # 4. カメラハンドルの安全な解放
        if self._camera is not None:
            try:
                self._camera.release()
            finally:
                self._camera = None

        # 5. Windowsスリープ抑止の解除
        if self._system_guard is not None and self._sleep_inhibited:
            try:
                self._system_guard.restore_sleep()
            finally:
                self._sleep_inhibited = False

        # 6. 多重起動排他ロックの解放・削除
        if self._system_guard is not None:
            try:
                self._system_guard.release_instance_lock()
            finally:
                self._system_guard = None

        # 7. 要約ログ記録およびロガー終了
        if self._config is not None and self._started:
            try:
                LoggerFactory.append_summary(
                    "SHUTDOWN",
                    "Drive Recorder V5 安全終了完了",
                    summary_path=Path(self._config.logging.summary_log),
                )
            except OSError:
                pass
        if self._logger is not None:
            LoggerFactory.shutdown("recorder")
            self._logger = None
        self._started = False

    def run(self) -> int:
        """アプリを起動し、終了要求まで待機したのち finally で必ず逆順終了を実行する。"""
        try:
            self.startup()
            while not self._shutdown_event.wait(timeout=0.5):
                pass
            return 0
        except InstanceAlreadyRunningError as exc:
            if self._logger is not None:
                self._logger.error("%s", exc)
            else:
                LoggerFactory.emit_pre_init_error(str(exc))
            return 2
        except Exception as exc:
            if self._logger is not None:
                self._logger.exception("致命的エラーにより終了します: %s", exc)
            else:
                LoggerFactory.emit_pre_init_error(f"致命的起動エラー: {exc}")
            return 1
        finally:
            self.shutdown()

    @staticmethod
    def list_cameras_and_print(
        config_path: Path = Path("config/config.toml"),
        stream: TextIO | None = None,
        ffmpeg_resolver: Callable[[str], str] | None = None,
        run_cmd_fn: Callable[..., Any] | None = None,
    ) -> int:
        """--list-cameras オプション処理：接続カメラ一覧を [番号] カメラ名 形式で表示し0を返す。"""
        out = stream or sys.stdout
        cfg = AppConfig.load_or_create(Path(config_path))
        resolver = ffmpeg_resolver or SystemGuard.resolve_ffmpeg_executable
        ffmpeg_exe = resolver(cfg.ffmpeg.executable_path)
        kwargs: dict[str, Any] = {}
        if run_cmd_fn is not None:
            kwargs["run_cmd_fn"] = run_cmd_fn
        devices = CameraCapture.list_devices(ffmpeg_exe, **kwargs)
        if not devices:
            out.write("接続されているDirectShowビデオカメラは見つかりませんでした。\n")
            out.flush()
            return 0
        for dev in devices:
            out.write(f"[{dev.device_id}] {dev.name}\n")
        out.flush()
        return 0
