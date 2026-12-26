"""OpenCVドライブレコーダーシステム Ver5 CLIエントリーポイント。

対応CLIオプション:
  --config <path>           設定ファイルパス（既定: config/config.toml）
  --list-cameras            接続カメラ一覧 [番号] カメラ名 を表示して即終了
  --segment-seconds <sec>   通常録画分割周期の短縮オーバーライド（最小 5.0 秒）
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# プロジェクトルートの src/ をモジュール検索パスへ追加
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from recorder.app import DriveRecorderApp  # noqa: E402
from recorder.logger import LoggerFactory  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI引数パーサを構築する。"""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="高信頼性ドライブレコーダーシステム",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.toml"),
        help="設定ファイル(TOML)のパス（既定: config/config.toml）",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="接続中のDirectShowカメラ一覧を表示して終了コード0で終了する",
    )
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=None,
        help="通常録画の分割周期オーバーライド（秒、最小5.0秒）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI引数を解析し、一覧表示または録画本体を起動する。"""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.segment_seconds is not None and args.segment_seconds < 5.0:
        LoggerFactory.emit_pre_init_error(
            f"--segment-seconds は 5.0 秒以上で指定してください: {args.segment_seconds}"
        )
        return 1

    if args.list_cameras:
        try:
            return DriveRecorderApp.list_cameras_and_print(config_path=args.config)
        except Exception as exc:
            LoggerFactory.emit_pre_init_error(f"カメラ一覧取得エラー: {exc}")
            return 1

    app = DriveRecorderApp(
        config_path=args.config,
        segment_seconds_override=args.segment_seconds,
    )
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
