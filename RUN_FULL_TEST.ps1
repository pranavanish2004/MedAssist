# MedAssist full test: unit tests, app smoke test, retrieval audit, answer benchmark.
# Run from PowerShell in this folder:   powershell -ExecutionPolicy Bypass -File .\RUN_FULL_TEST.ps1
# Add -Full to run the answer benchmark on both manuals with the Gemini judge (~90 Gemini calls).
# Everything is also written to test_results.txt in this folder.
param([switch]$Full)

Set-Location -Path $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$log = Join-Path $PSScriptRoot "test_results.txt"
"=== MedAssist full test - $(Get-Date) ===" | Out-File -FilePath $log -Encoding utf8

function Run-Step($title, $arguments) {
    $header = "`n==================== $title ===================="
    Write-Host $header -ForegroundColor Cyan
    $header | Out-File -FilePath $log -Append -Encoding utf8
    $started = Get-Date
    $output = & python @arguments 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $output | Write-Host
    $output | Out-File -FilePath $log -Append -Encoding utf8
    $footer = "exit code: $code  ({0:N0}s)" -f ((Get-Date) - $started).TotalSeconds
    Write-Host $footer -ForegroundColor $(if ($code -eq 0) { "Green" } else { "Red" })
    $footer | Out-File -FilePath $log -Append -Encoding utf8
}

Run-Step "0. Python and packages" @("-c", "import sys, streamlit, chromadb, sentence_transformers, fitz, rank_bm25; print(sys.version); print('streamlit', streamlit.__version__, '| chromadb', chromadb.__version__)")
Run-Step "1. pytest (all tests)" @("-m", "pytest", "-q", "-p", "no:cacheprovider")
Run-Step "2. App smoke test (every page + chat follow-up)" @("-m", "scripts.smoke_test_app")
Run-Step "3. Retrieval audit (all profiles)" @("-m", "scripts.retrieval_audit")
if ($Full) {
    Run-Step "4. Answer benchmark (both datasets, Gemini judge)" @("-m", "evaluation.answer_eval", "--dataset", "evaluation/eval_questions.json", "--dataset", "evaluation/eval_mp5_questions.json", "--judge", "--delay", "4", "--json", "answer_eval_report.json")
} else {
    Run-Step "4. Answer benchmark (demo manual, 12 questions)" @("-m", "evaluation.answer_eval", "--dataset", "evaluation/eval_questions.json", "--delay", "4", "--json", "answer_eval_report.json")
}

Write-Host "`nDone. Results saved to test_results.txt - tell Claude it has finished." -ForegroundColor Green
