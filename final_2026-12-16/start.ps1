param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv/Scripts/python.exe')) { throw 'Run install.ps1 first.' }
$env:TORCH_HOME = Join-Path $PSScriptRoot 'model-cache'
$env:PYTHONNOUSERSITE = '1'
if ($Cpu) { $env:CAP_INSPECTION_DEVICE = 'cpu' }
& .\.venv\Scripts\python.exe -X utf8 panel_server.py run operator_panel.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none --runner.postScriptGC false
