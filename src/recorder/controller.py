"""第5層：ドライブレコーダー統括コントローラー。

単一状態優先順位（ERROR > STOPPED > EVENT_RECORDING > RECORDING）、
RLock上位→下位順序、2秒ウォッチドッグ（10秒フリーズ検知・5秒自律再接続）、
および30秒ディスク監視（DISK_EMERGENCY手動回復・容量退避後自動復帰）を統括する。
"""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from recorder.camera import CameraCapture
from recorder.config import AppConfig
from recorder.event_manager import EventManager, TriggerResult
from recorder.logger import LoggerFactory
from recorder.models import ErrorReason, RecorderState, StorageStatus
from recorder.normal_recorder import NormalRecorder
from recorder.overlay import FrameOverlay
from recorder.storage_manager import StorageManager
from recorder.system_guard import SystemGuard

WATCHDOG_INTERVAL_SEC = 2.0
DISK_MONITOR_INTERVAL_SEC = 30.0


class DriveRecorderController:
    """全コンポーネントを統括し、状態遷移と自律復旧を担う最上位コントローラー。"""

    def __init__(
        self,
        config: AppConfig,
        camera: CameraCapture,
        overlay: FrameOverlay,
        normal_recorder: NormalRecorder,
        event_manager: EventManager,
        storage_manager: StorageManager,
        system_guard: SystemGuard | None = None,
        logger: logging.Logger | None = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
        wall_clock_fn: Callable[[], datetime] = datetime.now,
        enable_background_loops: bool = True,
    ) -> None:
        self._config = config
        self._camera = camera
        self._overlay = overlay
        self._normal_recorder = normal_recorder
        self._event_manager = event_manager
        self._storage_manager = storage_manager
        self._system_guard = system_guard
        self._logger = logger or logging.getLogger("recorder.controller")
        self._monotonic_fn = monotonic_fn
        self._wall_clock_fn = wall_clock_fn
        self._enable_bg = enable_background_loops

        # 最上位ロック：必ず controller.lock -> 下位コンポーネント の順序でのみ取得
        self.lock = threading.RLock()
        self._base_state: RecorderState = RecorderState.STOPPED
        self._error_reason: ErrorReason = ErrorReason.NONE
        self._evacuated_stop: bool = False
        self._started_mono: float = float(self._monotonic_fn())
        self._reconnect_count: int = 0
        self._last_reconnect_attempt_mono: float = 0.0

        self._last_real_frame: np.ndarray | None = None
        self._last_real_frame_mono: float = 0.0
        self._fps_window_start: float = self._started_mono
        self._fps_window_count: int = 0
        self._actual_fps: float = 0.0

        self._record_stop_event = threading.Event()
        self._monitor_stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._record_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._disk_thread: threading.Thread | None = None

    @property
    def state(self) -> RecorderState:
        """優先順位 ERROR > STOPPED > EVENT_RECORDING > RECORDING に基づく現在状態を返す。"""
        with self.lock:
            candidates = [self._base_state]
            if self._base_state == RecorderState.RECORDING and self._event_manager.active_count > 0:
                candidates.append(RecorderState.EVENT_RECORDING)
            return RecorderState.highest_priority(*candidates)

    @property
    def error_reason(self) -> ErrorReason:
        with self.lock:
            return self._error_reason

    @property
    def evacuated_stop(self) -> bool:
        with self.lock:
            return self._evacuated_stop

    @property
    def reconnect_count(self) -> int:
        with self.lock:
            return self._reconnect_count

    def _set_state_locked(self, new_base: RecorderState, reason: ErrorReason, detail: str) -> None:
        """controller.lock保持下で状態を更新し、CLIログおよびevents_summary.logへ記録する。"""
        old_state = self._base_state
        old_reason = self._error_reason
        self._base_state = new_base
        self._error_reason = reason
        if old_state != new_base or old_reason != reason:
            msg = f"{old_state.value} -> {new_base.value} (reason={reason.value}, {detail})"
            level = logging.ERROR if new_base == RecorderState.ERROR else logging.INFO
            self._logger.log(level, "[状態変化] %s", msg)
            LoggerFactory.append_summary(
                "STATE_CHANGE",
                msg,
                summary_path=Path(self._config.logging.summary_log),
                now_fn=self._wall_clock_fn,
            )

    def start_monitor_threads(self) -> None:
        """2秒周期ウォッチドッグと30秒周期ディスク監視スレッドを起動する。"""
        if not self._enable_bg:
            return
        with self.lock:
            self._monitor_stop_event.clear()
            if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_loop, name="WatchdogThread", daemon=True
                )
                self._watchdog_thread.start()
            if self._disk_thread is None or not self._disk_thread.is_alive():
                self._disk_thread = threading.Thread(
                    target=self._disk_monitor_loop, name="DiskMonitorThread", daemon=True
                )
                self._disk_thread.start()

    def _start_recording_workers_locked(self) -> None:
        """カメラキャプチャおよび通常録画ワーカーを起動する。"""
        if not self._enable_bg:
            return
        self._record_stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="CameraCaptureThread", daemon=True
        )
        self._record_thread = threading.Thread(
            target=self._record_loop, name="NormalRecorderThread", daemon=True
        )
        self._capture_thread.start()
        self._record_thread.start()

    def _stop_recording_workers(self) -> None:
        """録画系スレッドを停止待機する（デッドロック回避のためロック外でjoin）。"""
        self._record_stop_event.set()
        with self.lock:
            threads = [self._capture_thread, self._record_thread]
            self._capture_thread = None
            self._record_thread = None
        for th in threads:
            if th is not None and th.is_alive() and th is not threading.current_thread():
                th.join(timeout=5.0)

    def start_recording(self, manual: bool = False) -> tuple[bool, ErrorReason]:
        """録画を開始する。DISK_EMERGENCY手動回復判定・カメラ照合・スナップショット保存を実行する。"""
        with self.lock:
            if self._base_state == RecorderState.RECORDING:
                return True, ErrorReason.NONE

            # DISK_EMERGENCY 中は外付け空き容量が archive_min_free_gb(20.0GB) 以上へ回復時のみ許可
            if self._error_reason == ErrorReason.DISK_EMERGENCY or self._storage_manager.disk_emergency:
                st = self._storage_manager.monitor_disks()
                if not (st.archive_available and st.archive_free_gb >= self._config.storage.archive_min_free_gb):
                    self._set_state_locked(
                        RecorderState.ERROR,
                        ErrorReason.DISK_EMERGENCY,
                        f"手動再開拒否: 外付け空き={st.archive_free_gb:.2f}GB < {self._config.storage.archive_min_free_gb:.1f}GB",
                    )
                    return False, ErrorReason.DISK_EMERGENCY
                self._storage_manager.clear_disk_emergency()

            ok, err = self._camera.resolve_and_open()
            if not ok:
                if err == ErrorReason.CAMERA_MISMATCH:
                    self._set_state_locked(RecorderState.STOPPED, ErrorReason.CAMERA_MISMATCH, "機種名不一致のため待機")
                    return False, ErrorReason.CAMERA_MISMATCH
                self._last_reconnect_attempt_mono = float(self._monotonic_fn())
                self._set_state_locked(RecorderState.ERROR, ErrorReason.CAMERA_DISCONNECTED, "カメラ未認識・自律再接続待機")
                return False, ErrorReason.CAMERA_DISCONNECTED

            actual_w, actual_h = self._camera.actual_resolution
            snap_wall = self._wall_clock_fn()

            # 初期フレーム取得＋診断スナップショット保存（last_frame.jpg）を録画開始前に完了させる
            r_ok, first_frame, r_ts = self._camera.read_frame()
            self._last_real_frame = first_frame if r_ok else None
            if r_ok and first_frame is not None:
                try:
                    stamped = self._overlay.draw_timestamp(first_frame, snap_wall, copy=True)
                    self._overlay.save_snapshot(stamped, Path(self._config.logging.snapshot_path))
                except Exception as exc:
                    self._logger.warning("スナップショット保存に失敗しました: %s", exc)

            # 初回FFmpegオープン完了直後の最新単調時刻をCFR基準とするため start_mono=None で開始
            self._normal_recorder.start(
                width=actual_w,
                height=actual_h,
                record_fps=self._config.record_fps,
                start_mono=None,
                start_wall=self._wall_clock_fn(),
            )
            post_open_mono = float(self._monotonic_fn())
            self._last_real_frame_mono = post_open_mono if r_ok else r_ts
            self._evacuated_stop = False
            self._fps_window_start = post_open_mono
            self._fps_window_count = 0
            self._set_state_locked(
                RecorderState.RECORDING,
                ErrorReason.NONE,
                f"開始 ({'manual' if manual else 'auto'}, {actual_w}x{actual_h}@{self._config.record_fps}fps)",
            )
            self._start_recording_workers_locked()
            return True, ErrorReason.NONE

    def stop_recording(self, evacuated: bool = False, reason: str = "manual_stop") -> None:
        """進行中の通常・イベント録画を正常クローズし、カメラを解放して STOPPED へ遷移する。"""
        self._stop_recording_workers()
        with self.lock:
            self._event_manager.stop_all(timeout=15.0)
            self._normal_recorder.stop_and_flush(timeout=10.0)
            self._camera.release()
            self._last_real_frame = None
            self._evacuated_stop = bool(evacuated)
            self._set_state_locked(RecorderState.STOPPED, ErrorReason.NONE, reason)

    def _enter_error_state(self, reason: ErrorReason, detail: str) -> None:
        """異常検知時に進行中録画を正常クローズ・カメラ解放して最優先 ERROR へ遷移する。"""
        self._stop_recording_workers()
        with self.lock:
            self._event_manager.stop_all(timeout=15.0)
            self._normal_recorder.stop_and_flush(timeout=10.0)
            self._camera.release()
            self._last_real_frame = None
            self._last_reconnect_attempt_mono = float(self._monotonic_fn())
            self._set_state_locked(RecorderState.ERROR, reason, detail)

    def trigger_event(self) -> TriggerResult:
        """イベント録画トリガを処理する（STOPPED/ERROR中はエラーにせず安全無視）。"""
        with self.lock:
            cur = self.state
            if cur in (RecorderState.STOPPED, RecorderState.ERROR):
                return TriggerResult(
                    accepted=False,
                    ignored=True,
                    reason=cur.value.lower(),
                    active_events=0,
                )
            w, h = self._camera.actual_resolution
            return self._event_manager.trigger(
                width=w,
                height=h,
                record_fps=self._config.record_fps,
            )

    def record_real_frame_for_test(self, frame: np.ndarray, mono_ts: float) -> None:
        """テスト・キャプチャループ共通：最新実フレームと実フレーム取得単調時刻を更新する。"""
        with self.lock:
            self._last_real_frame = frame
            self._last_real_frame_mono = float(mono_ts)
            self._fps_window_count += 1
            elapsed = mono_ts - self._fps_window_start
            if elapsed >= 1.0:
                self._actual_fps = self._fps_window_count / elapsed
                self._fps_window_start = mono_ts
                self._fps_window_count = 0

    def watchdog_tick(self, now_mono: float | None = None) -> None:
        """2秒周期監視：10秒実フレーム停滞の検知・ERROR遷移、および5秒間隔自律再接続を行う。"""
        mono = float(self._monotonic_fn()) if now_mono is None else float(now_mono)
        action = "none"
        with self.lock:
            if self._base_state == RecorderState.RECORDING:
                if self._normal_recorder.last_write_error:
                    action = "ffmpeg_error"
                elif (mono - self._last_real_frame_mono) >= self._config.camera.freeze_timeout_seconds:
                    action = "freeze"
            elif (
                self._base_state == RecorderState.ERROR
                and self._error_reason == ErrorReason.CAMERA_DISCONNECTED
                and (mono - self._last_reconnect_attempt_mono) >= self._config.camera.reconnect_interval_seconds
            ):
                action = "reconnect"

        if action == "ffmpeg_error":
            self._enter_error_state(ErrorReason.FFMPEG_ERROR, "FFmpegパイプ書込異常を検知")
        elif action == "freeze":
            self._enter_error_state(
                ErrorReason.CAMERA_DISCONNECTED,
                f"実カメラフレーム取得が{self._config.camera.freeze_timeout_seconds:.1f}秒間停滞（フリーズ検知）",
            )
        elif action == "reconnect":
            with self.lock:
                self._last_reconnect_attempt_mono = mono
            ok, _ = self.start_recording(manual=False)
            if ok:
                with self.lock:
                    self._reconnect_count += 1
                self._logger.info("カメラ自律再接続に成功し録画へ復帰しました（累計=%d回）。", self._reconnect_count)

    def check_storage_recovery(self, status: StorageStatus | None = None) -> bool:
        """容量退避停止中にHDD再接続＋転送キュー空化を確認したら自動で RECORDING へ復帰する。"""
        st = status or self._storage_manager.get_status()
        should_recover = False
        with self.lock:
            if (
                self._evacuated_stop
                and self._base_state == RecorderState.STOPPED
                and st.archive_available
                and self._storage_manager.pending_count() == 0
            ):
                should_recover = True
        if not should_recover:
            return False
        ok, _ = self.start_recording(manual=False)
        return ok

    def disk_monitor_tick(self) -> StorageStatus:
        """30秒周期ディスク監視：スリープ抑止再適用・緊急停止・容量退避・自動復帰を判定する。"""
        if self._system_guard is not None:
            self._system_guard.keep_awake()
        status = self._storage_manager.monitor_disks()

        if self._storage_manager.disk_emergency:
            with self.lock:
                need_err = self._base_state != RecorderState.ERROR or self._error_reason != ErrorReason.DISK_EMERGENCY
            if need_err:
                self._enter_error_state(
                    ErrorReason.DISK_EMERGENCY,
                    f"外付けHDD空き容量が緊急下限以下 ({status.archive_free_gb:.2f}GB)",
                )
        elif self._storage_manager.evacuation_required:
            with self.lock:
                need_evac = self._base_state == RecorderState.RECORDING
            if need_evac:
                self.stop_recording(evacuated=True, reason="staging_capacity_evacuation")
        else:
            self.check_storage_recovery(status)
        return status

    def get_status(self) -> dict[str, Any]:
        """TCP stat（JSON/Simple共通）向けの詳細ステータス辞書を生成する。"""
        with self.lock:
            st = self._storage_manager.get_status()
            cur_file = self._normal_recorder.current_file_path
            return {
                "status": "ok",
                "state": self.state.value,
                "error_reason": self._error_reason.value,
                "pid": os.getpid(),
                "uptime_sec": round(max(0.0, float(self._monotonic_fn()) - self._started_mono), 2),
                "camera": {
                    "device_id": self._camera.active_device_id,
                    "name": self._camera.active_device_name,
                    "available": self._camera.is_opened,
                    "actual_fps": round(self._actual_fps, 2),
                    "reconnect_count": self._reconnect_count,
                },
                "recording": {
                    "current_file": cur_file.name if cur_file is not None else "",
                    "total_frames": self._normal_recorder.total_frames,
                    "dropped_frames": self._normal_recorder.dropped_frames,
                    "duplicated_frames": self._normal_recorder.duplicated_frames,
                    "active_events": self._event_manager.active_count,
                },
                "storage": {
                    "staging_free_gb": round(st.staging_free_gb, 3),
                    "staging_usage_percent": round(st.staging_usage_percent, 2),
                    "archive_available": st.archive_available,
                    "archive_free_gb": round(st.archive_free_gb, 3),
                    "warning_active": st.warning_active,
                },
                "transfers": {
                    "pending": self._storage_manager.pending_count(),
                    "failed": st.failed_transfers,
                    "last_mbps": round(st.last_transfer_mbps, 2),
                },
            }

    def shutdown(self) -> None:
        """全監視スレッドおよび録画パイプラインを安全停止する。"""
        self._monitor_stop_event.set()
        self.stop_recording(evacuated=False, reason="shutdown")
        with self.lock:
            monitors = [self._watchdog_thread, self._disk_thread]
            self._watchdog_thread = None
            self._disk_thread = None
        for th in monitors:
            if th is not None and th.is_alive() and th is not threading.current_thread():
                th.join(timeout=3.0)

    def _capture_loop(self) -> None:
        """実カメラからフレームを取得し続けるキャプチャスレッド。"""
        while not self._record_stop_event.is_set():
            ok, frame, ts = self._camera.read_frame()
            if ok and frame is not None:
                self.record_real_frame_for_test(frame, ts)
            else:
                self._record_stop_event.wait(timeout=0.05)

    def _record_loop(self) -> None:
        """CFR固定スロット間隔で NormalRecorder.process_slot を駆動するスレッド。"""
        sleep_step = max(0.002, min(0.01, 0.25 / max(1, self._config.record_fps)))
        while not self._record_stop_event.is_set():
            with self.lock:
                frame = self._last_real_frame
                real_ts = self._last_real_frame_mono if frame is not None else None
            now_mono = float(self._monotonic_fn())
            now_wall = self._wall_clock_fn()
            self._normal_recorder.process_slot(frame, now_mono=now_mono, now_wall=now_wall, latest_real_ts=real_ts)
            self._record_stop_event.wait(timeout=sleep_step)

    def _watchdog_loop(self) -> None:
        while not self._monitor_stop_event.wait(timeout=WATCHDOG_INTERVAL_SEC):
            try:
                self.watchdog_tick()
            except Exception as exc:
                self._logger.error("ウォッチドッグ処理エラー: %s", exc)

    def _disk_monitor_loop(self) -> None:
        while not self._monitor_stop_event.wait(timeout=DISK_MONITOR_INTERVAL_SEC):
            try:
                self.disk_monitor_tick()
            except Exception as exc:
                self._logger.error("ディスク監視処理エラー: %s", exc)
