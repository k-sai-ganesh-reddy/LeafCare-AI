$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$pythonVersion=$null
foreach ($version in @('3.13','3.11')) {
    & py "-$version" --version *> $null
    if ($LASTEXITCODE -eq 0) {
        $pythonVersion=$version
        break
    }
}
if (-not $pythonVersion) { throw 'Install Python 3.13 or Python 3.11 before setup.' }
& py "-$pythonVersion" -m venv .venv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$p='.\.venv\Scripts\python.exe'
& $p -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $p download_dataset.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $p train.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $p -m uvicorn mobile:app --host 0.0.0.0 --port 8000
