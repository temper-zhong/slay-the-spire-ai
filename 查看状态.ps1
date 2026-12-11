$ErrorActionPreference='Stop'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\fleet.py" status
Read-Host '按回车关闭'
