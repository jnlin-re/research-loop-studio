param(
  [int]$Port = 4173,
  [switch]$NoBrowser,
  [switch]$Detached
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

# Clean up any stale AutoResearch server.mjs occupying $Port, or pick the next free port if occupied by another app
function Resolve-CleanPort([int]$PreferredPort) {
  $Candidate = $PreferredPort
  for ($try = 0; $try -lt 20; $try++) {
    $Conns = Get-NetTCPConnection -LocalPort $Candidate -State Listen -ErrorAction SilentlyContinue
    if (-not $Conns) {
      return $Candidate
    }
    $KilledStale = $false
    foreach ($c in $Conns) {
      $ProcId = $c.OwningProcess
      if ($ProcId -and $ProcId -gt 4) {
        $Wmi = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcId" -ErrorAction SilentlyContinue
        if ($Wmi -and $Wmi.CommandLine -match 'server\.mjs') {
          Write-Host "Stopping stale AutoResearch server process (PID=$ProcId) on port $Candidate ..." -ForegroundColor Yellow
          Stop-Process -Id $ProcId -Force -ErrorAction SilentlyContinue
          $KilledStale = $true
        }
      }
    }
    if ($KilledStale) {
      for ($w = 0; $w -lt 15; $w++) {
        Start-Sleep -Milliseconds 150
        if (-not (Get-NetTCPConnection -LocalPort $Candidate -State Listen -ErrorAction SilentlyContinue)) {
          return $Candidate
        }
      }
    }
    Write-Host "Port $Candidate is in use by another application, trying $($Candidate + 1) ..." -ForegroundColor Yellow
    $Candidate += 1
  }
  return $Candidate
}

$ActivePort = Resolve-CleanPort -PreferredPort $Port
$env:PORT = "$ActivePort"
if ($NeedElectronFlag) {
  $env:ELECTRON_RUN_AS_NODE = "1"
}

Write-Host "Using runtime: $NodeExe" -ForegroundColor Cyan
Write-Host "Starting AutoResearch Loop Studio on http://127.0.0.1:$ActivePort ..." -ForegroundColor Green
if (-not $NoBrowser) {
  Start-Job -ScriptBlock {
    param($p)
    Start-Sleep -Seconds 1
    Start-Process "http://127.0.0.1:$p"
  } -ArgumentList $ActivePort | Out-Null
}

if ($Detached) {
  $LogOut = Join-Path $ScriptDir ".autoresearch_server.out.log"
  $LogErr = Join-Path $ScriptDir ".autoresearch_server.err.log"
  $Proc = Start-Process -FilePath $NodeExe -ArgumentList @("server.mjs") -WorkingDirectory $ScriptDir -WindowStyle Hidden -RedirectStandardOutput $LogOut -RedirectStandardError $LogErr -PassThru
  $Proc.Id | Set-Content (Join-Path $ScriptDir ".autoresearch_server.pid")
  for ($w = 0; $w -lt 25; $w++) {
    Start-Sleep -Milliseconds 200
    if (Get-NetTCPConnection -LocalPort $ActivePort -State Listen -ErrorAction SilentlyContinue) {
      Write-Host "Detached AutoResearch server is live (PID=$($Proc.Id)) on http://127.0.0.1:$ActivePort" -ForegroundColor Green
      exit 0
    }
  }
  Write-Error "Detached server failed to bind port $ActivePort. Check $LogErr"
  exit 1
}

& $NodeExe "server.mjs" 2>&1 | ForEach-Object { $_ }
