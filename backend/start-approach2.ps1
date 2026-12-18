[CmdletBinding()]
param([ValidateRange(1024,65535)][int]$Port = 8002,
      [string]$ConfigPath = '',
      [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not $ConfigPath) { $ConfigPath = Join-Path $PSScriptRoot 'server.approach2.local.json' }
$config = [System.IO.Path]::GetFullPath($ConfigPath)
$tools = Join-Path $PSScriptRoot 'tools\ffmpeg'
foreach ($path in @($python, $config, "$tools\ffmpeg.exe", "$tools\ffprobe.exe")) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Approach 2 setup is incomplete: $path" }
}
$env:BARK_CONFIG = $config
# Do not inherit Approach 1 authentication overrides or module search paths.
Remove-Item Env:BARK_API_TOKEN -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:PATH = "$tools;$env:PATH"
$env:IMAGEIO_FFMPEG_EXE = Join-Path $tools 'ffmpeg.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location -LiteralPath $root
$check = @'
from backend.settings import Settings
s = Settings.load()
assert s.weights.is_file() and s.breed_weights.is_file()
assert s.audio_visual_enabled
print(f'Approach 2 config/visual checkpoints ready; bark attribution enabled={s.bark_attribution_enabled}; audio preflight is a separate check.')
'@
$check | & $python -
if ($LASTEXITCODE -ne 0) { throw 'Approach 2 settings check failed' }
if ($CheckOnly) { return }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is already in use; do not stop another service automatically."
}
Write-Host "Starting Approach 2 on http://127.0.0.1:$Port; keep this window open. Ctrl+C stops only this instance."
# One in-memory registry, one worker; never use --reload or multiple workers.
& $python -m uvicorn backend.app:create_app --factory --host 127.0.0.1 --port $Port --workers 1 --no-access-log
if ($LASTEXITCODE -ne 0) { throw 'Approach 2 server exited with an error' }
