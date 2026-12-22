$ErrorActionPreference='Stop'
Push-Location (Split-Path $PSScriptRoot)
try {
    $files='operator_panel.py','station.css','station.py','station_model.py','ramp_region.py','app.py','model_evaluation.py'
    $resources=foreach($file in $files) { "/resource:$file,$file" }
    & "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /optimize+ /out:desktop\CapInspection.exe /reference:System.Windows.Forms.dll /reference:System.Drawing.dll @resources desktop\CapInspection.cs
    if ($LASTEXITCODE) {throw 'Compilation failed.'}
    $test=Start-Process -FilePath "$PSScriptRoot\CapInspection.exe" -ArgumentList '--self-test' -WindowStyle Hidden -Wait -PassThru
    if($test.ExitCode) {throw 'Server self-test failed. See outputs/desktop_error.log.'}
    Get-FileHash "$PSScriptRoot\CapInspection.exe"
} finally {Pop-Location}
