@echo off
chcp 65001 > nul
title Drive Recorder V5 - 安全停止 (quit)

echo ========================================================
echo   Drive Recorder V5 安全停止 (TCP quit 送信)
echo ========================================================
echo.

rem 各自のフォルダパスに書き換えてください
cd /d "C:\python-workspace_drive_recorder_V5"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

"%PY%" -c "import socket, sys; host='127.0.0.1'; port=8080; \
try: \
    s=socket.create_connection((host, port), timeout=5); \
    s.settimeout(5); \
    s.sendall(b'quit\n'); \
    resp=s.recv(4096).decode('utf-8', errors='replace').strip(); \
    s.close(); \
    print('[OK] 停止コマンドを送信しました。応答:', resp); \
except Exception as e: \
    print('[ERROR] 接続または送信に失敗しました:', e); \
    sys.exit(1)"

echo.
if %errorlevel% equ 0 (
    echo 進行中のファイル転送完了後、自動的にプロセスが終了します。
    echo 終了確認は logs\drive_recorder_YYYY-MM-DD.log の「排他ロックを解放しました」で確認できます。
) else (
    echo すでに停止しているか、TCP サーバー (127.0.0.1:8080) が応答していません。
)

echo.
pause
