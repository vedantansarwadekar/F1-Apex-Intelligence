# Regenerate the synthetic demo dataset and retrain every synthetic model + RAG index.
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
& $py -m apex demo
& $py -m apex train all --dataset synthetic
& $py -m apex rag build --dataset synthetic
