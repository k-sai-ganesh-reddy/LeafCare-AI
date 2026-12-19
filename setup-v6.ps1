$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
foreach ($file in @('models/leafcare.keras','models/classes.json','requirements.txt')) { if (!(Test-Path $file)) { throw "Missing $file" } }
python convert_model.py
if ($LASTEXITCODE -ne 0) { throw 'Conversion failed' }
Write-Host 'Conversion complete. Compare models before enabling TFLite.'
