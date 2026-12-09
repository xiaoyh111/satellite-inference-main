#!/usr/bin/env pwsh
# satellite-inference helper: run project commands inside the Ubuntu-26.04 WSL distro.
#
# Usage:
#   .\satellite-inference-main\scripts\satlab.ps1 sync            copy the Windows checkout into WSL (keeps models/runtime)
#   .\satellite-inference-main\scripts\satlab.ps1 plan            resolve the 7-sat example and print the deployment plan
#   .\satellite-inference-main\scripts\satlab.ps1 run             full end-to-end experiment + verify + metrics
#   .\satellite-inference-main\scripts\satlab.ps1 demo            up + two generate calls + down (all in one WSL session)
#   .\satellite-inference-main\scripts\satlab.ps1 moe-plan        print the 9-sat MoE plan
#   .\satellite-inference-main\scripts\satlab.ps1 moe-run         T1-12 MoE run + verify + metrics
#   .\satellite-inference-main\scripts\satlab.ps1 moe-dynamic     T2-12 dynamic MoE run + verify + metrics
#   .\satellite-inference-main\scripts\satlab.ps1 moe-hetero      heterogeneous 9-sat MoE run + verify + metrics
#   .\satellite-inference-main\scripts\satlab.ps1 rebuild-opensn  rebuild OpenSN NodeDaemon with Go overlay hooks
#   .\satellite-inference-main\scripts\satlab.ps1 spacemoe-plan [strategy]       48-sat SpaceMoE plan (default spacemoe)
#   .\satellite-inference-main\scripts\satlab.ps1 spacemoe-run [strategy ...]     48-sat TinyMixtral matrix (default all 4)
#   .\satellite-inference-main\scripts\satlab.ps1 spacemoe-run-8e [strategy ...]  48-sat 8-expert TinyMoE matrix
#   .\satellite-inference-main\scripts\satlab.ps1 spacemoe-eval [args ...]        1056-sat offline evaluator
#   .\satellite-inference-main\scripts\satlab.ps1 status | down
#   .\satellite-inference-main\scripts\satlab.ps1 shell           open a WSL shell in the project directory
#   .\satellite-inference-main\scripts\satlab.ps1 wsl "<command>" run an arbitrary command in the project directory
[CmdletBinding()]
param(
    [Parameter(Position = 0)][string]$Command = 'help',
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)][string[]]$Rest
)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
$env:WSL_UTF8 = '1'
$Distro     = 'Ubuntu-26.04'
$ProjectDir = '/home/satlab/satellite-inference'
$Config     = 'examples/local-rtx4060-qwen3-7sat/experiment.yaml'
$MoeConfig  = 'examples/local-rtx4060-moe-9sat-ep/experiment.yaml'
$MoeDynamic = 'examples/local-rtx4060-moe-9sat-ep/experiment-dynamic.yaml'
$MoeHetero  = 'examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml'
$SpaceMoe   = 'examples/local-rtx4060-spacemoe-48sat/experiment.yaml'
$SpaceMoe8e = 'examples/local-rtx4060-spacemoe-48sat/experiment-tinymoe-8e.yaml'

function ConvertTo-WslPath {
    param([string]$Path)
    if ($Path -match '^([A-Za-z]):\\(.*)$') {
        return '/mnt/' + $matches[1].ToLower() + '/' + ($matches[2] -replace '\\', '/')
    }
    return $Path
}

function Invoke-Satlab {
    # Write the bash script to a temp file and execute it in WSL. This avoids
    # PowerShell re-quoting and its CRLF/UTF-8-BOM handling on native pipes.
    param([string]$Script)
    $Script = $Script -replace "`r`n", "`n" -replace "`r", "`n"
    $local = Join-Path $env:TEMP ('satlab-' + [guid]::NewGuid().ToString('N') + '.sh')
    [IO.File]::WriteAllText($local, $Script, (New-Object System.Text.UTF8Encoding($false)))
    $remote = ConvertTo-WslPath $local
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & wsl.exe -d $Distro -- bash $remote 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                Write-Output ('[stderr] ' + $_.TargetObject)
            } else {
                Write-Output $_
            }
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
        Remove-Item $local -Force -ErrorAction SilentlyContinue
    }
    if ($code -ne 0) { exit $code }
}

switch ($Command.ToLower()) {
    'sync' {
        Write-Output 'syncing Windows checkout -> WSL (models/runtime/.git excluded) ...'
        Invoke-Satlab @"
set -e
mkdir -p $ProjectDir
tar -C '/mnt/e/Git/projects/satellite-inference-main/satellite-inference-main' \
    --exclude='./models' --exclude='./runtime' --exclude='./.git' -cf - . \
  | tar -C $ProjectDir -xf -
echo 'synced: $ProjectDir'
"@
    }
    'plan' {
        Invoke-Satlab "cd $ProjectDir && ./satctl plan --config $Config"
    }
    'run' {
        Invoke-Satlab @"
set -e
cd $ProjectDir
sudo ./satctl run --config $Config
run_dir="runtime/runs/`$(cat runtime/active-run)"
./satctl verify "`$run_dir"
echo '--- metrics.json ---'
cat "`$run_dir/metrics.json"
echo '--- responses.jsonl ---'
cat "`$run_dir/responses.jsonl"
"@
    }
    'demo' {
        Invoke-Satlab @"
set -e
cd $ProjectDir
sudo ./satctl up --config $Config
echo '--- generate #1 (cold) ---'
sudo ./satctl generate 'Introduce the moon in one sentence.' --tokens 24
echo '--- generate #2 (warm) ---'
sudo ./satctl generate 'List three prime numbers.' --tokens 24
sudo ./satctl down
"@
    }
    'moe-plan' {
        Invoke-Satlab "cd $ProjectDir && ./satctl plan --config $MoeConfig"
    }
    'moe-run' {
        Invoke-Satlab @"
set -e
cd $ProjectDir
sudo ./satctl run --config $MoeConfig
run_dir="runtime/runs/`$(cat runtime/active-run)"
./satctl verify "`$run_dir"
echo '--- metrics.json ---'
cat "`$run_dir/metrics.json"
echo '--- responses.jsonl ---'
cat "`$run_dir/responses.jsonl"
"@
    }
    'moe-dynamic' {
        Invoke-Satlab @"
set -e
cd $ProjectDir
sudo ./satctl run --config $MoeDynamic
run_dir="runtime/runs/`$(cat runtime/active-run)"
./satctl verify "`$run_dir"
echo '--- metrics.json ---'
cat "`$run_dir/metrics.json"
"@
    }
    'moe-hetero' {
        Invoke-Satlab @"
set -e
cd $ProjectDir
sudo ./satctl run --config $MoeHetero
run_dir="runtime/runs/`$(cat runtime/active-run)"
./satctl verify "`$run_dir"
echo '--- metrics.json ---'
cat "`$run_dir/metrics.json"
echo '--- resource-map.json ---'
cat "`$run_dir/resource-map.json"
echo '--- status ---'
sudo ./satctl status
"@
    }
    'rebuild-opensn' {
        Invoke-Satlab @"
set -e
cd $ProjectDir
sudo ./satctl down || true
bash deploy/opensn/install.sh
"@
    }
    'spacemoe-plan' {
        $strategy = if ($Rest) { $Rest[0] } else { 'spacemoe' }
        Invoke-Satlab "cd $ProjectDir && ./satctl plan --config $SpaceMoe --strategy $strategy"
    }
    'spacemoe-run' {
        Invoke-Satlab "cd $ProjectDir && bash scripts/spacemoe_matrix.sh $SpaceMoe $($Rest -join ' ')"
    }
    'spacemoe-run-8e' {
        Invoke-Satlab "cd $ProjectDir && bash scripts/spacemoe_matrix.sh $SpaceMoe8e $($Rest -join ' ')"
    }
    'spacemoe-eval' {
        Invoke-Satlab "cd $ProjectDir && PYTHONPATH=. runtime/worker/python/bin/python tools/eval_spacemoe_constellation.py $($Rest -join ' ')"
    }
    'status' { Invoke-Satlab "cd $ProjectDir && sudo ./satctl status" }
    'down'   { Invoke-Satlab "cd $ProjectDir && sudo ./satctl down" }
    'shell'  { wsl.exe -d $Distro --cd $ProjectDir }
    'wsl' {
        if (-not $Rest -or $Rest.Count -eq 0) { Write-Error 'usage: .\satellite-inference-main\scripts\satlab.ps1 wsl "<command>"'; exit 2 }
        Invoke-Satlab "cd $ProjectDir && $($Rest -join ' ')"
    }
    default {
        Get-Help $PSCommandPath -Detailed
    }
}
