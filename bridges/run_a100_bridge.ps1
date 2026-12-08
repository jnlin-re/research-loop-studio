param(
  [string]$RemoteHost = "node106",
  [string]$RemoteDir = "~/autoresearch-wam"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "[1/4] Uploading single-GPU guard & A100 PyTorch bridge scripts to $RemoteHost ..." -ForegroundColor Cyan
ssh $RemoteHost "mkdir -p $RemoteDir/bridges $RemoteDir/outputs"
scp "$ProjectRoot\bridges\single_gpu_guard.py" "$ProjectRoot\bridges\export_wam_trace_a100.py" "$ProjectRoot\bridges\benchmark_icdcs_dfmb_a100.py" "${RemoteHost}:${RemoteDir}/bridges/"

Write-Host "[2/4] Running Track A (ICML 2027 v3.1-A) & Track B (ICDCS 2027 v3.1-B) on ONE idle A100 80GB ..." -ForegroundColor Cyan
ssh $RemoteHost "cd $RemoteDir && CUDA_VISIBLE_DEVICES=0 .venv/bin/python bridges/export_wam_trace_a100.py --out-trace outputs/a100_wam_trace.json --out-bench outputs/a100_v31a_benchmark.json && CUDA_VISIBLE_DEVICES=0 .venv/bin/python bridges/benchmark_icdcs_dfmb_a100.py --out outputs/a100_v31b_dfmb_benchmark.json"

$LocalTraceDirA = "$ProjectRoot\workspaces\icml2027-streaming-wam-inference\traces"
$LocalTraceDirB = "$ProjectRoot\workspaces\icdcs2027-edge-cloud-wam\traces"
New-Item -ItemType Directory -Force -Path $LocalTraceDirA | Out-Null
New-Item -ItemType Directory -Force -Path $LocalTraceDirB | Out-Null

Write-Host "[3/4] Downloading exported A100 WAM_TRACE_JSON & hardware benchmarks to local workspace ..." -ForegroundColor Cyan
scp "${RemoteHost}:${RemoteDir}/outputs/a100_wam_trace.json" "${RemoteHost}:${RemoteDir}/outputs/a100_v31a_benchmark.json" $LocalTraceDirA
scp "${RemoteHost}:${RemoteDir}/outputs/a100_v31b_dfmb_benchmark.json" $LocalTraceDirB

Write-Host "[4/4] Verifying local Track A immutable eval.mjs with WAM_TRACE_JSON from node106 A100 ..." -ForegroundColor Green
$env:ELECTRON_RUN_AS_NODE = "1"
$NodeExe = if ($env:T3_ACP_MCP_NODE -and (Test-Path $env:T3_ACP_MCP_NODE)) { $env:T3_ACP_MCP_NODE } else { "$env:LOCALAPPDATA\Programs\t3code\T3 Code (Beta).exe" }
$env:WAM_TRACE_JSON = "$LocalTraceDirA\a100_wam_trace.json"
& $NodeExe "$ProjectRoot\workspaces\icml2027-streaming-wam-inference\eval.mjs" 2>&1 | ForEach-Object { $_ }
