# All arguments are passed to install.py. No elevation or global pip changes.
$ErrorActionPreference = 'Stop'
$installer = Join-Path $PSScriptRoot 'install.py'
if ($env:MANA_ENGINE_SETUP_PYTHON) {
    & $env:MANA_ENGINE_SETUP_PYTHON -I -B $installer @args
} elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3 -I -B $installer @args
} elseif (Get-Command python.exe -ErrorAction SilentlyContinue) {
    & python.exe -I -B $installer @args
} else {
    throw 'Install 64-bit Python 3.9+ with pip and venv, or set MANA_ENGINE_SETUP_PYTHON.'
}
exit $LASTEXITCODE
