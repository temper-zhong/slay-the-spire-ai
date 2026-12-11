$ErrorActionPreference='Stop'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\fleet.py" start
Read-Host '按回车关闭'
