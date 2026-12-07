param(
  [int]$Port = 4173,
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Auto-detect Node.js (global node -> T3_ACP_MCP_NODE -> T3 Code bundled Electron Node 24)
$NodeExe = $null
$NeedElectronFlag = $false

$GlobalNode = Get-Command node -ErrorAction SilentlyContinue
if ($GlobalNode) {
  $NodeExe = $GlobalNode.Source
} elseif ($env:T3_ACP_MCP_NODE -and (Test-Path $env:T3_ACP_MCP_NODE)) {
  $NodeExe = $env:T3_ACP_MCP_NODE
  $NeedElectronFlag = $true
} elseif (Test-Path "$env:LOCALAPPDATA\Programs\t3code\T3 Code (Beta).exe") {
  $NodeExe = "$env:LOCALAPPDATA\Programs\t3code\T3 Code (Beta).exe"
  $NeedElectronFlag = $true
} else {
  Write-Error "未检测到 Node.js 运行时，请先安装 Node.js >= 20。"
  exit 1
}

$env:PORT = "$Port"
if ($NeedElectronFlag) {
  $env:ELECTRON_RUN_AS_NODE = "1"
}

Write-Host "Using runtime: $NodeExe" -ForegroundColor Cyan
Write-Host "Starting AutoResearch Loop Studio on http://127.0.0.1:$Port ..." -ForegroundColor Green
if (-not $NoBrowser) {
  Start-Job -ScriptBlock {
    param($p)
    Start-Sleep -Seconds 1
    Start-Process "http://127.0.0.1:$p"
  } -ArgumentList $Port | Out-Null
}

& $NodeExe "server.mjs" 2>&1 | ForEach-Object { $_ }
