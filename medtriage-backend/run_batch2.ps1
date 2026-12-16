# Batch 2 evaluation suite: Tier 1 (Task 3) -> Faithfulness (Task 5) -> Tier 2 latency (Task 4)
# Outputs: medtriage-backend/results/  (tier1_metrics.json, faithfulness.json, tier2_latency.json + summary CSVs)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$sw = [Diagnostics.Stopwatch]::StartNew()

Write-Host "`n===== Task 3: Tier 1 model comparison (XGBoost / LightGBM / RandomForest) =====" -ForegroundColor Cyan
python -W ignore eval_tier1.py
if ($LASTEXITCODE -ne 0) { throw "eval_tier1.py failed" }

Write-Host "`n===== Task 5: Explainer faithfulness (TreeSHAP / KernelSHAP / LIME) =====" -ForegroundColor Cyan
python -W ignore eval_faithfulness.py
if ($LASTEXITCODE -ne 0) { throw "eval_faithfulness.py failed" }

Write-Host "`n===== Task 4: Tier 2 latency, Config A / B / C (100 iterations per test record) =====" -ForegroundColor Cyan
# Config C stays PENDING (no LLM calls) until the provider key is fixed; then drop --skip-llm
python -W ignore eval_latency.py --iters 100 --kernel-iters 100 --skip-llm
if ($LASTEXITCODE -ne 0) { throw "eval_latency.py failed" }

Write-Host "`n===== Finalize: selection decision + same-model consistency check =====" -ForegroundColor Cyan
python -W ignore eval_finalize.py
if ($LASTEXITCODE -ne 0) { throw "eval_finalize.py failed" }

Write-Host "`n===== Output files =====" -ForegroundColor Cyan
Get-ChildItem results | Format-Table Name, Length, LastWriteTime -AutoSize
Write-Host ("Total time: {0:N1} min" -f $sw.Elapsed.TotalMinutes) -ForegroundColor Green
