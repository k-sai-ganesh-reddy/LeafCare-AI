$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Check { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
$pythonVersion = $null
foreach ($version in @('3.13', '3.11')) {
    & py "-$version" --version *> $null
    if ($LASTEXITCODE -eq 0) {
        $pythonVersion = $version
        break
    }
}
if (-not $pythonVersion) { throw 'Install Python 3.13 or Python 3.11 before setup.' }
& py "-$pythonVersion" -m venv .venv
Check
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
Check
& $python download_dataset.py
Check
& $python train.py
Check
& $python -m streamlit run app.py
Check
