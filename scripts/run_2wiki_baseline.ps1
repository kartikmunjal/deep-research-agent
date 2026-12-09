param(
    [string]$DenseRevision = "b207367332321f8e44f96e224ef15bc607f4dbf0",
    [string]$RerankerRevision = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$LogPath = Join-Path $RepoRoot "baseline.transcript.log"
Start-Transcript -Path $LogPath -Force

try {
    & .\.venv\Scripts\python.exe -u scripts\run_retrieval_baselines.py `
        --data-dir data\knowledge_architectures\2wiki `
        --dense-model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 `
        --dense-revision $DenseRevision `
        --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 `
        --reranker-revision $RerankerRevision `
        --device cuda `
        --embedding-batch-size 128 `
        --reranker-batch-size 128 `
        --candidate-k 20 `
        --max-k 20 `
        --index-dir artifacts\indexes\2wiki_minilm `
        --output eval\knowledge_architectures\results\2wiki_baselines.json
    $ExitCode = $LASTEXITCODE
}
catch {
    Write-Error ($_ | Out-String)
    $ExitCode = 1
}
finally {
    Stop-Transcript
}

exit $ExitCode
