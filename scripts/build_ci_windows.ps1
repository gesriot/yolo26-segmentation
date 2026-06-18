[CmdletBinding()]
param(
    [ValidateRange(1, 256)]
    [int]$Jobs = [Environment]::ProcessorCount
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

. (Join-Path $PSScriptRoot 'windows_common.ps1')

# windows-latest already contains a complete LLVM installation. Keep CI lean by
# using the runner image rather than downloading another copy.
$llvmBinDirectory = Get-LibClangDirectory
$clangPath = Join-Path $llvmBinDirectory 'clang.exe'
$libClang = Join-Path $llvmBinDirectory 'libclang.dll'
if (-not (Test-Path -LiteralPath $clangPath -PathType Leaf) -or
    -not (Test-Path -LiteralPath $libClang -PathType Leaf)) {
    throw "The LLVM installation at $llvmBinDirectory is incomplete."
}

$clangVersionText = (& $clangPath --version | Select-Object -First 1)
if ($LASTEXITCODE -ne 0 -or $clangVersionText -notmatch 'version\s+(\d+)') {
    throw 'Unable to determine the preinstalled Clang version.'
}
$clangMajor = [int]$Matches[1]
if ($clangMajor -lt 19) {
    throw "Clang 19 or newer is required by the Rust OpenCV bindings; found $clangMajor."
}

$env:LIBCLANG_PATH = $llvmBinDirectory
Write-Host "Using GitHub runner LLVM: $clangVersionText"
Write-Host "LIBCLANG_PATH=$llvmBinDirectory"

$ninja = Get-NinjaPath
if (-not $ninja) {
    throw 'ninja.exe is not available on this GitHub-hosted Windows runner.'
}

& (Join-Path $PSScriptRoot 'build_windows.ps1') `
    -Configuration Release `
    -Jobs $Jobs `
    -NinjaPath $ninja

if ($LASTEXITCODE -ne 0) {
    throw "Windows CI build failed with exit code $LASTEXITCODE."
}

Write-Host 'GitHub Actions Windows build completed successfully.'
