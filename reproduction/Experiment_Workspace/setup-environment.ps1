param([Parameter(Mandatory=$true)][string]$BasePython)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$projectVenv = Join-Path $projectRoot '.venv'
$projectPython = Join-Path $projectVenv 'Scripts\python.exe'
$packageCache = Join-Path $projectRoot '.pip-cache'
& $BasePython -c "import sys; assert sys.version_info[:2] == (3,12), 'The verified lock uses Python 3.12'"
if ($LASTEXITCODE -ne 0) { throw 'Use a Python 3.12 base interpreter' }
if (-not (Test-Path -LiteralPath $projectPython)) {
    & $BasePython -m venv $projectVenv
    if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
}
$venvConfig = Get-Content -LiteralPath (Join-Path $projectVenv 'pyvenv.cfg') -Raw
if ($venvConfig -notmatch 'include-system-site-packages = false') {
    throw 'Existing project venv inherits packages; inspect and explicitly rebuild it before setup'
}
& $projectPython -m pip install --cache-dir $packageCache --index-url 'https://pypi.org/simple' --extra-index-url 'https://download.pytorch.org/whl/cu128' -r (Join-Path $projectRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Pinned dependency installation failed' }
& $projectPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency check failed' }
& $projectPython -B (Join-Path $projectRoot 'tools\environment_check.py')
if ($LASTEXITCODE -ne 0) { throw 'Runtime verification failed' }
