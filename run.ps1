$ErrorActionPreference = 'Stop'
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Create the Python environment before running a task.' }
Push-Location $PSScriptRoot
try { & $projectPython -m cobot @args; $taskExit = $LASTEXITCODE } finally { Pop-Location }
exit $taskExit
