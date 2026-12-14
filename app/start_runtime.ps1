param([ValidateSet(1,2)][int]$Parallel = 2)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$portable = Join-Path $workspace '.runtime\ollama\ollama.exe'
if (Test-Path -LiteralPath $portable) {
    $ollamaExe = $portable
    $env:OLLAMA_MODELS = Join-Path $workspace '.models'
} else {
    $ollamaExe = (Get-Command ollama -ErrorAction Stop).Source
}
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_NUM_PARALLEL = "$Parallel"
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_CONTEXT_LENGTH = '4096'
$env:OLLAMA_FLASH_ATTENTION = '1'
$env:OLLAMA_KEEP_ALIVE = '30m'
& $ollamaExe serve
