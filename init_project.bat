@echo off
chcp 65001 > nul
title Drive Recorder - 環境構築 (init_project)

echo ========================================================
echo   Drive Recorder 初期環境構築スクリプト
echo ========================================================
echo.

cd /d "%~dp0"

echo [1/4] Python の確認...
python --version > nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python が見つかりません。Python 3.12 等をインストールして PATH に追加してください。
    pause
    exit /b 1
)

echo [2/4] 仮想環境 (.venv) の作成...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] 仮想環境の作成に失敗しました。
        pause
        exit /b 1
    )
    echo .venv を作成しました。
) else (
    echo .venv は既に存在します。スキップします。
)

echo [3/4] 依存ライブラリのインストール...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\pip.exe" install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] ライブラリのインストールに失敗しました。
    pause
    exit /b 1
)

echo [4/4] 設定ファイル (config\config.toml) の準備...
if not exist "config\config.toml" (
    if exist "config\config.example.toml" (
        copy "config\config.example.toml" "config\config.toml" > nul
        echo config\config.toml を作成しました。
    ) else (
        echo [WARN] config\config.example.toml が見つかりません。
    )
) else (
    echo config\config.toml は既に存在します。スキップします。
)

echo.
echo ========================================================
echo   環境構築が完了しました。
echo   次は config\config.toml を環境に合わせて編集し、
echo   .venv\Scripts\python.exe main.py で起動してください。
echo ========================================================
echo.
pause
