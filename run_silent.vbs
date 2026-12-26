' OpenCVドライブレコーダーシステム 非表示バックグラウンド起動スクリプト
' コンソール誤クリック（PowerShell簡易編集モード）による停止を防ぎ、完全非表示で起動します。
Option Explicit

Dim fso, shell, baseDir, venvPyw, pythonExe, mainPy, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
venvPyw = fso.BuildPath(baseDir, ".venv\Scripts\pythonw.exe")
mainPy = fso.BuildPath(baseDir, "main.py")

If fso.FileExists(venvPyw) Then
    pythonExe = venvPyw
Else
    pythonExe = "pythonw.exe"
End If

shell.CurrentDirectory = baseDir
cmd = """" & pythonExe & """ """ & mainPy & """"
' 第2引数 0 = ウィンドウ非表示, 第3引数 False = 終了を待たずバックグラウンド起動
shell.Run cmd, 0, False
