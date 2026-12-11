$ErrorActionPreference='Stop'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\fleet.py" stop
Read-Host '按回车关闭'
