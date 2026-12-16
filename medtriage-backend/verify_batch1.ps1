# Batch 1 verification: thresholds config, UCI pipeline, dynamic IQR / Omega
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

Write-Host "`n===== 1) Data pipeline audit =====" -ForegroundColor Cyan
python data_pipeline.py

Write-Host "`n===== 2) Retrain model (fixed seed 42) =====" -ForegroundColor Cyan
python ml_model.py

Write-Host "`n===== 3) thresholds.py check =====" -ForegroundColor Cyan
python -c "import thresholds as t; print(t.classify('HR',55), t.classify('SBP',188), t.classify('SpO2',89))"

Write-Host "`n===== 4) Endpoint checks =====" -ForegroundColor Cyan
$b = 'http://127.0.0.1:8000/api'
$th = Invoke-RestMethod "$b/thresholds"
Write-Host "/api/thresholds -> version $($th.version), vitals: $(($th.vitals.PSObject.Properties.Name) -join ', ')"
$sc = Invoke-RestMethod "$b/scenarios"
$sc.scenarios | Format-Table id, title, synthetic, guidelineLabel -AutoSize | Out-String | Write-Host
$mi = Invoke-RestMethod "$b/model/info"
Write-Host "/api/model/info -> clean_rows=$($mi.dataAudit.clean_rows), features=$($mi.features -join ',')"
foreach ($c in 'Normal','Warning','Critical') {
  foreach ($v in 'SBP','DBP','MAP','HR') {
    $r = $mi.aiRanges.$c.$v
    Write-Host ("  {0,-8} {1,-4} IQR [{2}, {3}]  n={4}  Omega={5}" -f $c, $v, $r.q25, $r.q75, $r.n, $r.omega)
  }
}

Write-Host "`n===== 5) No hardcoded IQR / Omega left in report_engine.py =====" -ForegroundColor Cyan
$hits = Select-String -Path report_engine.py -Pattern "omega=0\.|IQR: \d"
if ($hits) { $hits; Write-Host "FAIL: hardcoded values found" -ForegroundColor Red } else { Write-Host "PASS: no matches" -ForegroundColor Green }
