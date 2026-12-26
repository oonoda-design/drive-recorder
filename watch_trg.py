import argparse
import csv
import socket
import time
from datetime import datetime
from pathlib import Path


def send_tcp(host: str, port: int, cmd: str, timeout: float = 5.0) -> str:
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.settimeout(timeout)
        s.sendall(f"{cmd}\n".encode("ascii"))
        return s.recv(4096).decode("utf-8", errors="replace").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="定期 trg 送信＆stat 監視スクリプト")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--interval-min", type=float, default=60.0, help="trg 送信間隔（分）")
    parser.add_argument("--duration-hours", type=float, default=24.0, help="合計監視時間（時間）")
    parser.add_argument("--out", default="endurance_logs/trg_schedule.csv", help="記録先CSV")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out_path.exists()

    start_mono = time.monotonic()
    end_mono = start_mono + args.duration_hours * 3600.0
    interval_sec = args.interval_min * 60.0
    next_trg_mono = start_mono + interval_sec  # 最初は1間隔後に送信

    print(
        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 監視開始: "
        f"{args.host}:{args.port} / 間隔={args.interval_min}分 / 期間={args.duration_hours}時間"
    )

    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "action", "ok", "response", "elapsed_ms"])

        # 起動直後に疎通確認
        t0 = time.monotonic()
        try:
            resp = send_tcp(args.host, args.port, "stat")
            ok = True
        except Exception as e:
            resp = f"EXCEPTION: {e}"
            ok = False
        ms = round((time.monotonic() - t0) * 1000, 1)
        writer.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", "stat_init", ok, resp, ms])
        f.flush()
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] stat_init ok={ok} ({ms}ms)")

        while time.monotonic() < end_mono:
            now_mono = time.monotonic()
            if now_mono >= next_trg_mono:
                t0 = time.monotonic()
                try:
                    resp = send_tcp(args.host, args.port, "trg")
                    ok = "error" not in resp.lower()
                except Exception as e:
                    resp = f"EXCEPTION: {e}"
                    ok = False
                ms = round((time.monotonic() - t0) * 1000, 1)
                ts = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
                writer.writerow([ts, "trg", ok, resp, ms])
                f.flush()
                print(f"[{ts}] trg ok={ok} ({ms}ms) -> {resp}")

                next_trg_mono += interval_sec
            else:
                time.sleep(min(5.0, max(0.1, next_trg_mono - now_mono)))

    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 監視完了: {out_path}")


if __name__ == "__main__":
    main()
