"""第4層：二段階ステージング非同期転送・破損防止・多層ディスク防衛。

内蔵SSD（staging_recordings / temp_events）から外付けHDD（normal / events）への
.part 経由サイズ検証付きアトミック転送、リネームリトライ、起動時リカバリ、
および30秒周期の容量防衛（25h/20GB/5GB、未接続時90%・5.0GB退避）を担う。
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable

from recorder.config import StorageConfig
from recorder.models import StorageStatus

BYTES_PER_GB = 1024 ** 3
BYTES_PER_MB = 1024 ** 2
RENAME_MAX_RETRIES = 5
RENAME_RETRY_INTERVAL_SEC = 0.1
COPY_CHUNK_BYTES = 1024 * 1024  # 1MB チャンク（シャットダウン時の中断対応）


@dataclass(order=True)
class _TransferItem:
    """優先度付き転送キュー要素（イベント=0、通常=1）。"""

    priority: int
    seq: int
    src_path: Path
    is_event: bool


class StorageManager:
    """非同期転送ワーカーと多層ディスク容量防衛を統括するクラス。"""

    def __init__(
        self,
        config: StorageConfig,
        logger: logging.Logger | None = None,
        disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
        archive_available_fn: Callable[[Path], bool] | None = None,
        time_fn: Callable[[], float] = time.time,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rename_fn: Callable[[Path, Path], None] = os.replace,
        same_volume_fn: Callable[[Path, Path], bool] | None = None,
    ) -> None:
        self._config = config
        self._logger = logger or logging.getLogger("recorder.storage_manager")
        self._disk_usage_fn = disk_usage_fn
        self._archive_available_fn = archive_available_fn or self._default_archive_available
        self._time_fn = time_fn
        self._monotonic_fn = monotonic_fn
        self._sleep_fn = sleep_fn
        self._rename_fn = rename_fn
        self._same_volume_fn = same_volume_fn or self._default_same_volume

        self._staging_dir = Path(config.staging_dir)
        self._temp_event_dir = Path(config.temp_event_dir)
        self._archive_dir = Path(config.archive_dir)
        self._archive_normal_dir = self._archive_dir / "normal"
        self._archive_events_dir = self._archive_dir / "events"

        self._rlock = threading.RLock()
        self._queue_cond = threading.Condition(self._rlock)
        self._queue: list[_TransferItem] = []
        self._queued_paths: set[Path] = set()
        self._inflight_path: Path | None = None
        self._seq = 0
        self._active_file_providers: list[Callable[[], set[Path]]] = []

        self._stop_event = threading.Event()
        self._abort_copy_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._failed_transfers = 0
        self._last_transfer_mbps = 0.0
        self._storage_disconnected = False
        self._disk_emergency = False
        self._evacuation_required = False
        self._last_status = StorageStatus(0.0, 0.0, False, 0.0)

    @property
    def storage_disconnected(self) -> bool:
        with self._rlock:
            return self._storage_disconnected

    @property
    def disk_emergency(self) -> bool:
        with self._rlock:
            return self._disk_emergency

    @property
    def evacuation_required(self) -> bool:
        with self._rlock:
            return self._evacuation_required

    def clear_disk_emergency(self) -> None:
        """手動回復確認後に DISK_EMERGENCY フラグを解除する。"""
        with self._rlock:
            self._disk_emergency = False

    def register_active_files_provider(self, provider: Callable[[], set[Path]]) -> None:
        """削除保護対象となるアクティブファイル集合プロバイダを登録する。"""
        with self._rlock:
            if provider not in self._active_file_providers:
                self._active_file_providers.append(provider)

    def get_active_files(self) -> set[Path]:
        """現在書込中・プリオープン・非同期クローズ中・転送待ちの和集合を返す。"""
        with self._rlock:
            providers = list(self._active_file_providers)
            active: set[Path] = {p.resolve() for p in self._queued_paths}
            if self._inflight_path is not None:
                active.add(self._inflight_path.resolve())
        # デッドロック防止のため外部プロバイダは自身のロック外で呼び出す
        for provider in providers:
            for path in provider():
                active.add(Path(path).resolve())
        return active

    def pending_count(self) -> int:
        """転送待ち＋転送中ファイル件数を返す。"""
        with self._rlock:
            return len(self._queue) + (1 if self._inflight_path is not None else 0)

    def get_status(self) -> StorageStatus:
        """直近のストレージ監視スナップショットを返す。"""
        with self._rlock:
            return self._last_status

    def _default_archive_available(self, archive_dir: Path) -> bool:
        """外付けHDDのルートまたは親ディレクトリが存在し到達可能か判定する。"""
        try:
            anchor = Path(archive_dir.anchor) if archive_dir.anchor else archive_dir.parent
            if not anchor.exists():
                return False
            archive_dir.mkdir(parents=True, exist_ok=True)
            return True
        except OSError:
            return False

    @staticmethod
    def _default_same_volume(src: Path, dest_dir: Path) -> bool:
        """転送元と転送先が同一ファイルシステム（同一ボリューム）かを st_dev で判定する。"""
        try:
            return os.stat(src).st_dev == os.stat(dest_dir).st_dev
        except OSError:
            return False

    def enqueue_transfer(self, file_path: Path, is_event: bool = False) -> bool:
        """確定済みファイルを非同期転送キューへ登録する（イベントは最優先）。"""
        target = Path(file_path)
        with self._queue_cond:
            if target in self._queued_paths or target == self._inflight_path:
                return False
            self._seq += 1
            item = _TransferItem(priority=0 if is_event else 1, seq=self._seq, src_path=target, is_event=is_event)
            heapq.heappush(self._queue, item)
            self._queued_paths.add(target)
            self._queue_cond.notify_all()
            return True

    def recover_staging(self) -> int:
        """起動時に0バイト・孤立.partを掃除し、未転送MP4をメモリ転送キューへ登録のみ行う。"""
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        self._temp_event_dir.mkdir(parents=True, exist_ok=True)
        active = self.get_active_files()
        recovered = 0

        for directory, is_event in ((self._temp_event_dir, True), (self._staging_dir, False)):
            for path in sorted(directory.iterdir()):
                if not path.is_file() or path.resolve() in active:
                    continue
                try:
                    if path.suffix == ".part" or path.stat().st_size == 0:
                        path.unlink(missing_ok=True)
                        self._logger.info("起動時リカバリで不要ファイルを削除しました: %s", path)
                    elif path.suffix.lower() == ".mp4":
                        if self.enqueue_transfer(path, is_event=is_event):
                            recovered += 1
                except OSError as exc:
                    self._logger.warning("起動時リカバリ処理でエラー (%s): %s", path, exc)

        # 外付けHDD接続済みならアーカイブ側の孤立 .part も掃除
        if self._archive_available_fn(self._archive_dir):
            for sub in (self._archive_normal_dir, self._archive_events_dir):
                if sub.exists():
                    for part in sub.glob("*.part"):
                        try:
                            part.unlink(missing_ok=True)
                        except OSError:
                            pass

        self._logger.info("起動時ステージングリカバリ完了: 再登録=%d件", recovered)
        return recovered

    def start_worker(self) -> None:
        """非同期転送ワーカースレッドを起動する。"""
        with self._rlock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._abort_copy_event.clear()
            self._worker_thread = threading.Thread(
                target=self._transfer_worker_loop,
                name="StorageTransferThread",
                daemon=True,
            )
            self._worker_thread.start()

    def stop_and_drain(self, timeout: float | None = None) -> bool:
        """未転送ファイルの吸い上げ完了を最大timeout秒待機し、超過時はコピー中断＆.part削除する。"""
        wait_sec = self._config.shutdown_drain_timeout_seconds if timeout is None else float(timeout)
        deadline = self._monotonic_fn() + max(0.0, wait_sec)
        with self._queue_cond:
            self._stop_event.set()
            self._queue_cond.notify_all()
            worker = self._worker_thread

        if worker is not None:
            while worker.is_alive():
                remaining = deadline - self._monotonic_fn()
                if remaining <= 0:
                    self._logger.warning("終了時転送ドレインがタイムアウト(%.1f秒)したため転送を中断します。", wait_sec)
                    self._abort_copy_event.set()
                    with self._queue_cond:
                        self._queue_cond.notify_all()
                    worker.join(timeout=5.0)
                    return False
                worker.join(timeout=min(0.2, remaining))
        return self.pending_count() == 0

    def process_next_transfer(self) -> bool:
        """キュー先頭1件の転送を試行する（単体テスト・ワーカー共通処理）。"""
        with self._queue_cond:
            if not self._queue:
                return False
            if not self._archive_available_fn(self._archive_dir):
                self._mark_disconnected_locked()
                return False
            self._mark_connected_locked()
            item = heapq.heappop(self._queue)
            self._queued_paths.discard(item.src_path)
            self._inflight_path = item.src_path

        try:
            ok = self._transfer_single_file(item)
            if not ok and item.src_path.exists():
                # 転送未完了ファイルは再キューしてSSD側を保全
                with self._queue_cond:
                    heapq.heappush(self._queue, item)
                    self._queued_paths.add(item.src_path)
            return ok
        finally:
            with self._queue_cond:
                self._inflight_path = None

    def _transfer_worker_loop(self) -> None:
        """常駐非同期転送ワーカーのメインループ。"""
        while True:
            with self._queue_cond:
                if self._abort_copy_event.is_set():
                    return
                if not self._queue:
                    if self._stop_event.is_set():
                        return
                    self._queue_cond.wait(timeout=0.5)
                    continue
                if not self._archive_available_fn(self._archive_dir):
                    self._mark_disconnected_locked()
                    if self._stop_event.is_set():
                        return
                    self._queue_cond.wait(timeout=1.0)
                    continue
            if not self.process_next_transfer():
                if self._abort_copy_event.is_set():
                    return
                self._sleep_fn(0.2)

    def _transfer_single_file(self, item: _TransferItem) -> bool:
        """単一ファイルを転送する（同一ボリュームはos.replace即移動、異ドライブは.partコピー＋サイズ検証）。"""
        src = item.src_path
        if not src.exists():
            return True
        dest_dir = self._archive_events_dir if item.is_event else self._archive_normal_dir
        dest_final = dest_dir / src.name
        dest_part = dest_dir / f"{src.name}.part"

        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            expected_size = src.stat().st_size
            t0 = self._monotonic_fn()

            if self._same_volume_fn(src, dest_dir):
                # 同一ボリューム間は .part 全量コピー・fsync を回避し os.replace()（最大5回リトライ）で即移動
                self._rename_with_retry(src, dest_final)
                actual_size = dest_final.stat().st_size
                if actual_size != expected_size:
                    raise OSError(f"同一ボリューム移動後サイズ不一致: expected={expected_size}, actual={actual_size}")
                elapsed = max(1e-6, self._monotonic_fn() - t0)
                mbps = (expected_size / BYTES_PER_MB) / elapsed
                with self._rlock:
                    self._last_transfer_mbps = mbps
                self._logger.info("アーカイブ高速移動完了（同一ボリューム）: %s -> %s", src.name, dest_final)
                return True

            copied = 0
            with src.open("rb") as rfp, dest_part.open("wb") as wfp:
                while True:
                    if self._abort_copy_event.is_set():
                        wfp.close()
                        dest_part.unlink(missing_ok=True)
                        return False
                    chunk = rfp.read(COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    wfp.write(chunk)
                    copied += len(chunk)
                wfp.flush()
                os.fsync(wfp.fileno())

            actual_size = dest_part.stat().st_size
            if actual_size != expected_size or copied != expected_size:
                dest_part.unlink(missing_ok=True)
                raise OSError(f"転送サイズ不一致: expected={expected_size}, actual={actual_size}")

            self._rename_with_retry(dest_part, dest_final)
            elapsed = max(1e-6, self._monotonic_fn() - t0)
            mbps = (expected_size / BYTES_PER_MB) / elapsed
            with self._rlock:
                self._last_transfer_mbps = mbps
            if expected_size >= BYTES_PER_MB and mbps < self._config.min_transfer_speed_mbps:
                self._logger.warning(
                    "外付けHDD転送速度低下を検知: %.2f MB/s < %.2f MB/s (%s)",
                    mbps, self._config.min_transfer_speed_mbps, src.name,
                )
            src.unlink(missing_ok=True)
            self._logger.info("アーカイブ転送完了: %s -> %s (%.2f MB/s)", src.name, dest_final, mbps)
            return True
        except OSError as exc:
            try:
                dest_part.unlink(missing_ok=True)
            except OSError:
                pass
            if not self._archive_available_fn(self._archive_dir):
                with self._rlock:
                    self._mark_disconnected_locked()
            else:
                with self._rlock:
                    self._failed_transfers += 1
                self._logger.error("アーカイブ転送失敗 (%s): %s", src.name, exc)
            return False

    def _rename_with_retry(self, part_path: Path, final_path: Path) -> None:
        """Defender等の一時ロック対策として0.1秒間隔×最大5回リネームをリトライする。"""
        last_exc: OSError | None = None
        for attempt in range(RENAME_MAX_RETRIES):
            try:
                self._rename_fn(part_path, final_path)
                return
            except OSError as exc:
                last_exc = exc
                if not self._archive_available_fn(self._archive_dir):
                    raise
                if attempt < RENAME_MAX_RETRIES - 1:
                    self._sleep_fn(RENAME_RETRY_INTERVAL_SEC)
        assert last_exc is not None
        raise last_exc

    def _mark_disconnected_locked(self) -> None:
        if not self._storage_disconnected:
            self._storage_disconnected = True
            self._logger.error("外付けHDDの切断を検知しました（内蔵SSDステージング録画を継続します）: %s", self._archive_dir)

    def _mark_connected_locked(self) -> None:
        if self._storage_disconnected:
            self._storage_disconnected = False
            self._logger.info("外付けHDDの再接続を検知しました（保留ファイルの回収を再開します）: %s", self._archive_dir)

    def monitor_disks(self) -> StorageStatus:
        """外付けHDDの25h/20GB/5GB防衛と未接続時の内蔵SSD90%/5.0GB退避判定を実行する。"""
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        st_usage = self._disk_usage_fn(self._staging_dir)
        staging_free_gb = float(st_usage.free) / BYTES_PER_GB
        staging_usage_pct = (float(st_usage.used) / float(st_usage.total) * 100.0) if st_usage.total > 0 else 0.0

        archive_avail = self._archive_available_fn(self._archive_dir)
        archive_free_gb = 0.0
        warning_active = False

        if archive_avail:
            with self._rlock:
                self._mark_connected_locked()
                self._evacuation_required = False
            archive_free_gb, warning_active = self._enforce_archive_policies()
        else:
            with self._rlock:
                self._mark_disconnected_locked()
                evacuate = (
                    staging_usage_pct >= self._config.staging_max_usage_percent
                    or staging_free_gb < self._config.staging_evacuate_free_gb
                )
                self._evacuation_required = evacuate
                warning_active = evacuate
                if evacuate:
                    self._logger.warning(
                        "外付けHDD未接続かつ内蔵SSD容量限界に到達（使用率=%.1f%%, 空き=%.2fGB）: 安全退避停止を要求します。",
                        staging_usage_pct, staging_free_gb,
                    )

        with self._rlock:
            status = StorageStatus(
                staging_free_gb=staging_free_gb,
                staging_usage_percent=staging_usage_pct,
                archive_available=archive_avail,
                archive_free_gb=archive_free_gb,
                pending_transfers=self.pending_count(),
                failed_transfers=self._failed_transfers,
                last_transfer_mbps=self._last_transfer_mbps,
                warning_active=warning_active or self._disk_emergency,
            )
            self._last_status = status
            return status

    def _enforce_archive_policies(self) -> tuple[float, bool]:
        """外付けHDD normal/ 対象の25時間保持・20GB FIFO削除・5GB緊急停止を実行する。"""
        warning = False
        active = self.get_active_files()
        now_ts = self._time_fn()

        if self._archive_normal_dir.exists():
            normal_files = sorted(
                (p for p in self._archive_normal_dir.glob("*.mp4") if p.is_file()),
                key=lambda p: (p.stat().st_mtime, p.name),
            )
            # 1. 保持時間超過削除（retention_hours > 0 のときのみ）
            if self._config.retention_hours > 0:
                cutoff = now_ts - self._config.retention_hours * 3600.0
                for path in list(normal_files):
                    if path.resolve() in active:
                        continue
                    try:
                        if path.stat().st_mtime < cutoff:
                            path.unlink()
                            normal_files.remove(path)
                            self._logger.info("保持期限(%dh)超過の通常録画を削除: %s", self._config.retention_hours, path.name)
                    except (FileNotFoundError, PermissionError, OSError):
                        pass

            # 2. 空き20GB以下の第1段階FIFO削除
            free_gb = float(self._disk_usage_fn(self._archive_dir).free) / BYTES_PER_GB
            if free_gb <= self._config.archive_min_free_gb:
                warning = True
                for path in normal_files:
                    if free_gb > self._config.archive_min_free_gb:
                        break
                    if path.resolve() in active:
                        continue
                    try:
                        path.unlink()
                        self._logger.warning("外付けHDD空き不足(%.2fGB)のため最古通常録画を削除: %s", free_gb, path.name)
                    except (FileNotFoundError, PermissionError, OSError):
                        continue
                    free_gb = float(self._disk_usage_fn(self._archive_dir).free) / BYTES_PER_GB
        else:
            free_gb = float(self._disk_usage_fn(self._archive_dir).free) / BYTES_PER_GB

        # 3. events/ 上限管理（warn_only または delete_oldest）
        self._enforce_event_archive_limits(active)

        # 4. 第2段階防衛：空き5GB以下で DISK_EMERGENCY
        if free_gb <= self._config.archive_emergency_stop_gb:
            warning = True
            with self._rlock:
                if not self._disk_emergency:
                    self._disk_emergency = True
                    self._logger.error(
                        "外付けHDD緊急容量不足 (%.2fGB <= %.2fGB): DISK_EMERGENCY を発報します。",
                        free_gb, self._config.archive_emergency_stop_gb,
                    )
        return free_gb, warning

    def _enforce_event_archive_limits(self, active: set[Path]) -> None:
        """外付けHDD events/ の件数・総容量上限を個別ポリシーに従い管理する。"""
        if not self._archive_events_dir.exists():
            return
        files = sorted(
            (p for p in self._archive_events_dir.glob("*.mp4") if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        total_gb = sum(p.stat().st_size for p in files) / BYTES_PER_GB
        over_limit = len(files) > self._config.event_max_files or total_gb > self._config.event_max_total_gb
        if not over_limit:
            return
        if self._config.event_overflow_policy == "warn_only":
            self._logger.warning(
                "イベントアーカイブ上限超過（件数=%d/%d, 容量=%.2f/%.2fGB, policy=warn_only）",
                len(files), self._config.event_max_files, total_gb, self._config.event_max_total_gb,
            )
            return
        remaining_files = len(files)
        for path in files:
            if remaining_files <= self._config.event_max_files and total_gb <= self._config.event_max_total_gb:
                break
            if path.resolve() in active:
                continue
            try:
                size_gb = path.stat().st_size / BYTES_PER_GB
                path.unlink()
                remaining_files -= 1
                total_gb = max(0.0, total_gb - size_gb)
                self._logger.warning("イベント上限超過(delete_oldest)のため削除: %s", path.name)
            except (FileNotFoundError, PermissionError, OSError):
                continue
