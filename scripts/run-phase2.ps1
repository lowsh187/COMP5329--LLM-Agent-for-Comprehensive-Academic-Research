[CmdletBinding()]
param(
    [string]$Config = "",
    [string]$Output = "",
    [switch]$Live,
    [switch]$Resume,
    [switch]$PrepareOne
)

$ErrorActionPreference = "Stop"
$taskRoot = Split-Path -Parent $PSScriptRoot
if (-not $Config) { $Config = Join-Path $taskRoot "backend/experiments/phase2.json" }
if (-not $Output) { $Output = Join-Path $taskRoot "experiment-results/phase2-development" }
$taskConfigPath = (Resolve-Path -LiteralPath $Config).Path
$taskConfigDirectory = Split-Path -Parent $taskConfigPath
$taskConfigName = Split-Path -Leaf $taskConfigPath
if (-not [IO.Path]::IsPathRooted($Output)) { $Output = Join-Path $taskRoot $Output }
$taskOutputPath = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Force -Path $taskOutputPath | Out-Null

$taskArguments = @(
    "compose", "--project-directory", $taskRoot,
    "-f", (Join-Path $taskRoot "compose.local.yaml"), "-p", "research-local",
    "run", "--rm", "--no-deps", "-T",
    "-v", "$($taskRoot)/backend:/experiment-code:ro",
    "-v", "$($taskConfigDirectory):/experiment-config:ro",
    "-v", "$($taskOutputPath):/experiment-output",
    "-w", "/experiment-code", "-e", "PYTHONPATH=/experiment-code",
    "api", "python", "-u", "-m", "app.phase2_runner",
    "--config", "/experiment-config/$taskConfigName", "--output", "/experiment-output"
)
if ($Live) { $taskArguments += "--live" }
if ($Resume) { $taskArguments += "--resume" }
if ($PrepareOne) { $taskArguments += "--prepare-one" }
& docker @taskArguments
if ($LASTEXITCODE -ne 0) { throw "Experiment stopped (exit $LASTEXITCODE). Review the output records before resuming." }
Write-Host "Output: $taskOutputPath"
