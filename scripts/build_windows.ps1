$ErrorActionPreference = 'Stop'
$jccRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).ProviderPath
$jccPython = Join-Path $jccRoot '.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path $jccRoot 'src'
$env:PYTHONUTF8 = '1'
$jccModel = Join-Path $jccRoot 'var/models/mobilenet-v3-small.features.int8.onnx'
if (-not (Test-Path -LiteralPath $jccModel)) {
    throw 'Run scripts/prepare_pc_embedder.py before building.'
}

Push-Location (Join-Path $jccRoot 'web')
try {
    npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Web frontend build failed.' }
}
finally { Pop-Location }

Push-Location $jccRoot
try {
    $jccDist = Join-Path $jccRoot 'dist'
    if (Test-Path -LiteralPath (Join-Path $jccDist 'JCC-Brain')) {
        $jccDist = Join-Path $jccDist ('windows-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    }
    $jccBuildOptions = @(
        '--onedir', '--windowed', '--name', 'JCC-Brain', '--paths', 'src', '--distpath', $jccDist,
        '--collect-data', 'jccbrain', '--collect-data', 'rapidocr_onnxruntime',
        '--collect-binaries', 'onnxruntime', '--collect-all', 'windows_capture',
        '--hidden-import', 'webview.platforms.edgechromium',
        '--add-data', "$jccModel;jccbrain/vision/eye/models", 'scripts/windows_app.py'
    )
    & $jccPython -m PyInstaller @jccBuildOptions
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed.' }
    & $jccPython scripts/seed_windows_distribution.py (Join-Path $jccDist 'JCC-Brain')
    if ($LASTEXITCODE -ne 0) { throw 'Portable data setup failed.' }
}
finally { Pop-Location }
