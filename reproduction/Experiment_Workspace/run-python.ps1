param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArguments)
$ErrorActionPreference = 'Stop'
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run setup-environment.ps1 first' }
& $projectPython @PythonArguments
exit $LASTEXITCODE
