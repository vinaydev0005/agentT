# Trading Agent End-to-End Pipeline
# Chain: download-history -> seed -> learn
# Run: .\run_pipeline.ps1 -Symbol EUR_USD -Days 365 -Strategy <your-strategy-id>
param(
    [string]$Symbol = "EUR_USD",
    [int]$Days = 365,
    [string]$Strategy = ""
)

# Guard against argv flag smuggling: reject values that start with '-'
if ($Symbol -match '^-') { throw "Symbol must not start with '-': $Symbol" }
if ($Strategy -match '^-') { throw "Strategy must not start with '-': $Strategy" }

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " TRADING AGENT PIPELINE" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Symbol: $Symbol  Days: $Days" -ForegroundColor Cyan
Write-Host ""

# Step 1: Download history (HistData primary, Dukascopy fallback)
Write-Host "[1/3] download-history $Symbol ..." -ForegroundColor Yellow
& python -m tradingagent.cli download-history --config-dir config --symbol -- $Symbol --days $Days
if ($LASTEXITCODE -ne 0) {
    Write-Host "STEP 1 FAILED: download-history exited $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "[1/3] download-history complete" -ForegroundColor Green
Write-Host ""

# Step 2: Seed the archive
Write-Host "[2/3] seed ..." -ForegroundColor Yellow
& python -m tradingagent.cli seed --config-dir config
if ($LASTEXITCODE -ne 0) {
    Write-Host "STEP 2 FAILED: seed exited $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "[2/3] seed complete" -ForegroundColor Green
Write-Host ""

# Step 3: Learn (ML training with min_samples=300 gate, never weakened)
Write-Host "[3/3] learn (ML training, min_samples=300) ..." -ForegroundColor Yellow
& python -m tradingagent.cli learn --skip-tuning --no-notify --config-dir config
if ($LASTEXITCODE -ne 0) {
    Write-Host "STEP 3 FAILED: learn exited $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "[3/3] learn complete" -ForegroundColor Green
Write-Host ""

# Step 4: Go live (shadow strategies only; operator-only live Telegram)
if ($Strategy) {
    Write-Host "[4/4] live on $Strategy ..." -ForegroundColor Yellow
    & python -m tradingagent.cli live --on -- $Strategy --config-dir config
    if ($LASTEXITCODE -ne 0) {
        Write-Host "STEP 4 FAILED: live exited $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[4/4] live complete" -ForegroundColor Green
} else {
    Write-Host "[SKIP] live: no -Strategy provided. Run manually: python -m tradingagent.cli live on <strategy>" -ForegroundColor Gray
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host " PIPELINE DONE" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
