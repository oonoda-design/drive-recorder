"""第5層：外部制御用TCPコマンドサーバー（simple / json デュアル電文）。

IPv4 TCP、allowed_ips接続フィルタ、最大同時接続数制限、SO_KEEPALIVE、
無通信30秒タイムアウト、1行最大1024バイト制限、およびコマンド小文字正規化を提供する。
"""

from __future__ import annotations

import json
import logging
import socket
import threading
from typing import Any, Callable

from recorder.config import NetworkConfig
from recorder.controller import DriveRecorderController


class TcpCommandServer:
    """外部マイコンおよび管理ツールからのTCP制御コマンドを受け付けるサーバー。"""

    def __init__(
        self,
        config: NetworkConfig,
        controller: DriveRecorderController,
        on_quit: Callable[[], None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._controller = controller
        self._on_quit = on_quit
        self._logger = logger or logging.getLogger("recorder.tcp_server")

        self._rlock = threading.RLock()
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._client_semaphore = threading.Semaphore(max(1, int(config.max_clients)))
        self._active_clients: set[socket.socket] = set()
        self._worker_threads: list[threading.Thread] = []
        self._bound_port: int = int(config.port)

    @property
    def bound_port(self) -> int:
        """実際にバインドされたTCPポート番号を返す（テスト時のport=0指定に対応）。"""
        with self._rlock:
            return self._bound_port

    @property
    def is_running(self) -> bool:
        with self._rlock:
            return self._server_sock is not None and not self._stop_event.is_set()

    def is_ip_allowed(self, client_ip: str) -> bool:
        """allowed_ips が空なら全許可、指定ありなら完全一致のみ許可する。"""
        allowed = self._config.allowed_ips
        if not allowed:
            return True
        return client_ip in allowed

    def start(self) -> int:
        """TCPソケットをバインド・リッスンし、受付スレッドを起動する。"""
        with self._rlock:
            if self._server_sock is not None:
                return self._bound_port
            self._stop_event.clear()
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((self._config.host, int(self._config.port)))
                sock.listen(max(5, int(self._config.max_clients)))
                sock.settimeout(0.5)
                self._bound_port = int(sock.getsockname()[1])
            except OSError:
                sock.close()
                raise

            self._server_sock = sock
            self._accept_thread = threading.Thread(
                target=self._accept_loop,
                name="TcpServerThread",
                daemon=True,
            )
            self._accept_thread.start()
            self._logger.info(
                "TCPコマンドサーバーを起動しました: %s:%d (mode=%s, max_clients=%d)",
                self._config.host, self._bound_port, self._config.response_mode, self._config.max_clients,
            )
            return self._bound_port

    def stop(self, timeout: float = 5.0) -> None:
        """新規接続受付を停止し、既存クライアントソケットを安全にクローズする。"""
        self._stop_event.set()
        with self._rlock:
            server_sock = self._server_sock
            self._server_sock = None
            accept_thread = self._accept_thread
            self._accept_thread = None
            clients = list(self._active_clients)
            workers = list(self._worker_threads)

        if server_sock is not None:
            try:
                server_sock.close()
            except OSError:
                pass
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

        if accept_thread is not None and accept_thread.is_alive() and accept_thread is not threading.current_thread():
            accept_thread.join(timeout=timeout)
        for th in workers:
            if th.is_alive() and th is not threading.current_thread():
                th.join(timeout=timeout)
        self._logger.info("TCPコマンドサーバーを停止しました。")

    def _accept_loop(self) -> None:
        """クライアント接続を受け付け、IP検証・同時接続数制御のうえワーカースレッドを起動する。"""
        seq = 0
        while not self._stop_event.is_set():
            with self._rlock:
                sock = self._server_sock
            if sock is None:
                return
            try:
                conn, addr = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return

            client_ip = addr[0]
            if not self.is_ip_allowed(client_ip):
                self._logger.warning("許可リスト外IPからのTCP接続を即時切断しました: %s", client_ip)
                conn.close()
                continue

            if not self._client_semaphore.acquire(blocking=False):
                self._logger.warning("最大同時TCP接続数(%d)超過のため接続を拒否しました: %s", self._config.max_clients, client_ip)
                conn.close()
                continue

            try:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                conn.settimeout(float(self._config.timeout_seconds))
            except OSError:
                conn.close()
                self._client_semaphore.release()
                continue

            seq += 1
            with self._rlock:
                self._active_clients.add(conn)
                self._worker_threads = [t for t in self._worker_threads if t.is_alive()]
                worker = threading.Thread(
                    target=self._handle_client,
                    args=(conn, addr),
                    name=f"TcpWorkerThread-{seq}",
                    daemon=True,
                )
                self._worker_threads.append(worker)
            worker.start()

    def _handle_client(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        """単一クライアントの1行最大1024B制限付きコマンド受信・応答ループ。"""
        max_bytes = int(self._config.max_line_bytes)
        buf = bytearray()
        try:
            while not self._stop_event.is_set():
                chunk = conn.recv(1024)
                if not chunk:
                    break
                buf.extend(chunk)

                while True:
                    nl_pos = buf.find(b"\n")
                    if nl_pos == -1:
                        if len(buf) > max_bytes:
                            self._logger.warning("TCP 1行最大バイト数(%dB)超過のため切断します: %s", max_bytes, addr[0])
                            return
                        break
                    line_bytes = bytes(buf[:nl_pos])
                    del buf[: nl_pos + 1]
                    if len(line_bytes) > max_bytes:
                        self._logger.warning("TCP 1行最大バイト数(%dB)超過のため切断します: %s", max_bytes, addr[0])
                        return

                    text = line_bytes.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    response, should_quit = self.dispatch_command(text)
                    conn.sendall(response.encode("utf-8"))
                    if should_quit:
                        if self._on_quit is not None:
                            self._on_quit()
                        return
        except (socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            with self._rlock:
                self._active_clients.discard(conn)
            try:
                conn.close()
            except OSError:
                pass
            self._client_semaphore.release()

    def dispatch_command(self, raw_line: str) -> tuple[str, bool]:
        """コマンド文字列を小文字正規化して実行し (応答電文, quit要否) を返す。"""
        cmd = raw_line.strip().lower()
        is_json = self._config.response_mode == "json"

        if cmd == "stat":
            info = self._controller.get_status()
            if is_json:
                return json.dumps(info, ensure_ascii=False, separators=(",", ":")) + "\n", False
            if info["state"] == "ERROR":
                return f"stat ERROR:{info['error_reason']}\n", False
            return f"stat {info['state']}\n", False

        if cmd == "start":
            ok, reason = self._controller.start_recording(manual=True)
            if is_json:
                if ok:
                    return json.dumps({"status": "ok", "state": self._controller.state.value}, separators=(",", ":")) + "\n", False
                return json.dumps({"status": "error", "error_reason": reason.value}, separators=(",", ":")) + "\n", False
            return ("start\n" if ok else "ERROR\n"), False

        if cmd == "stop":
            self._controller.stop_recording(evacuated=False, reason="tcp_stop")
            if is_json:
                return json.dumps({"status": "ok", "state": "STOPPED"}, separators=(",", ":")) + "\n", False
            return "stop\n", False

        if cmd == "trg":
            res = self._controller.trigger_event()
            if is_json:
                if res.accepted:
                    payload: dict[str, Any] = {
                        "status": "ok",
                        "event_id": res.event_id,
                        "active_events": res.active_events,
                    }
                elif res.ignored:
                    payload = {"status": "ok", "ignored": True, "reason": res.reason}
                else:
                    payload = {"status": "error", "reason": res.reason}
                return json.dumps(payload, separators=(",", ":")) + "\n", False
            # シンプルモード：停止中・クールダウン無視も trg\n に統一、上限/容量満杯のみ ERROR\n
            return ("trg\n" if (res.accepted or res.ignored) else "ERROR\n"), False

        if cmd == "quit":
            if is_json:
                return json.dumps({"status": "ok", "message": "shutting down"}, separators=(",", ":")) + "\n", True
            return "quit\n", True

        if is_json:
            return json.dumps({"status": "error", "message": "unknown command"}, separators=(",", ":")) + "\n", False
        return "ERROR\n", False
