param([string]$Python = '')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if ($Python) {
    & $Python -m venv .venv
} else {
    py -3.11 -m venv .venv
}
if ($LASTEXITCODE) { throw 'Creating the virtual environment failed. Provide a Python 3.11 or 3.12 executable with -Python.' }
& .\.venv\Scripts\python.exe -m pip install -c constraints.txt torch==2.12.1 torchvision==0.27.1 -r requirements.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed. See README.' }
& .\.venv\Scripts\python.exe -m pip check
if ($LASTEXITCODE) { throw 'Installed dependencies are inconsistent.' }
Write-Host 'Installation completed.'
