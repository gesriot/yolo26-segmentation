[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^v\d+\.\d+\.\d+([.-][0-9A-Za-z.-]+)?$')]
    [string]$Version,

    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$rootDirectory = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'windows_common.ps1')

if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $rootDirectory 'dist'
}
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)

$opencvRoot = Join-Path $rootDirectory 'third_party\opencv\5.0.0-alpha'
$opencvBinDirectory = Join-Path $opencvRoot 'install\bin'
$cppExecutable = Join-Path $rootDirectory 'build\windows-release-ninja\cpp\yolo26-seg.exe'
$rustExecutable = Join-Path $rootDirectory 'rust\target\release\yolo26-seg.exe'
$stagingRoot = Join-Path $OutputDirectory '.staging-windows'

foreach ($path in @($cppExecutable, $rustExecutable)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Release executable not found: $path"
    }
}

$opencvDlls = @(Get-ChildItem -LiteralPath $opencvBinDirectory -Filter '*.dll' -File)
if ($opencvDlls.Count -eq 0) {
    throw "No OpenCV runtime DLLs were found in $opencvBinDirectory"
}

# Bundle the MSVC runtime as well, so the archives do not depend on a separately
# installed Visual C++ Redistributable package.
Import-MsvcEnvironment
$redistRoot = $env:VCToolsRedistDir
if (-not $redistRoot -or -not (Test-Path -LiteralPath $redistRoot -PathType Container)) {
    throw 'VCToolsRedistDir was not provided by the MSVC environment.'
}
$crtDirectory = Get-ChildItem -LiteralPath $redistRoot -Directory -Recurse |
    Where-Object { $_.Name -like 'Microsoft.VC*.CRT' -and $_.FullName -match '[\\/]x64[\\/]' } |
    Sort-Object FullName -Descending |
    Select-Object -First 1
if (-not $crtDirectory) {
    throw "The x64 MSVC runtime directory was not found below $redistRoot"
}
$crtDlls = @(Get-ChildItem -LiteralPath $crtDirectory.FullName -Filter '*.dll' -File)
if ($crtDlls.Count -eq 0) {
    throw "No MSVC runtime DLLs were found in $($crtDirectory.FullName)"
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
if (Test-Path -LiteralPath $stagingRoot) {
    Remove-Item -LiteralPath $stagingRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stagingRoot | Out-Null

function Copy-OpenCvThirdPartyLicenses {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Destination
    )

    $installedLicenses = Join-Path $opencvRoot 'install\share\licenses\opencv5'
    if (Test-Path -LiteralPath $installedLicenses -PathType Container) {
        Copy-Item -LiteralPath $installedLicenses -Destination $Destination -Recurse
        return
    }

    # OpenCV's Windows install does not always emit share/licenses. The pinned
    # source checkout is always present, so preserve the bundled dependencies'
    # license files directly from there instead of failing the runtime package.
    $sourceLicenseRoot = Join-Path $opencvRoot 'src\3rdparty'
    $sourceLicenses = @(
        Get-ChildItem -LiteralPath $sourceLicenseRoot -File -Recurse |
            Where-Object { $_.Name -match '(?i)(license|copying|copyright)' }
    )
    if ($sourceLicenses.Count -eq 0) {
        throw "No OpenCV third-party licenses were found below $sourceLicenseRoot"
    }

    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    foreach ($license in $sourceLicenses) {
        $relativePath = [IO.Path]::GetRelativePath($sourceLicenseRoot, $license.FullName)
        $archiveName = $relativePath -replace '[\\/:*?"<>|]', '_'
        Copy-Item -LiteralPath $license.FullName -Destination (Join-Path $Destination $archiveName)
    }
}

function New-ReleasePackage {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Implementation,

        [Parameter(Mandatory = $true)]
        [string]$Executable
    )

    $assetName = "yolo26-seg-$Version-$Implementation-windows-latest"
    $packageDirectory = Join-Path $stagingRoot $assetName
    $archive = Join-Path $OutputDirectory "$assetName.zip"

    foreach ($directory in @(
        $packageDirectory
        (Join-Path $packageDirectory 'classes')
        (Join-Path $packageDirectory 'sample')
        (Join-Path $packageDirectory 'licenses')
    )) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }

    Copy-Item -LiteralPath $Executable -Destination (Join-Path $packageDirectory 'yolo26-seg.exe')
    Copy-Item -LiteralPath (Join-Path $rootDirectory 'shared\classes\coco80.txt') `
        -Destination (Join-Path $packageDirectory 'classes')
    Copy-Item -LiteralPath (Join-Path $rootDirectory 'shared\testdata\bus.jpg') `
        -Destination (Join-Path $packageDirectory 'sample')
    Copy-Item -LiteralPath (Join-Path $rootDirectory 'LICENSE') -Destination $packageDirectory
    Copy-Item -LiteralPath (Join-Path $rootDirectory 'models\README.md') `
        -Destination (Join-Path $packageDirectory 'MODEL_REQUIRED.md')
    Copy-Item -LiteralPath (Join-Path $opencvRoot 'src\LICENSE') `
        -Destination (Join-Path $packageDirectory 'licenses\OpenCV-LICENSE')
    Copy-OpenCvThirdPartyLicenses `
        -Destination (Join-Path $packageDirectory 'licenses\OpenCV-third-party')
    Copy-Item -LiteralPath $opencvDlls.FullName -Destination $packageDirectory
    Copy-Item -LiteralPath $crtDlls.FullName -Destination $packageDirectory

    @"
YOLO26 segmentation $Version ($Implementation, windows-latest)

This archive is self-contained except for the ONNX model. OpenCV 5 and MSVC
runtime DLLs, the COCO class list and a sample image are included.

Example (PowerShell):
  .\yolo26-seg.exe --model C:\path\to\yolo26s-seg.onnx --input sample\bus.jpg --classes classes\coco80.txt --output result.png --json result.json

See MODEL_REQUIRED.md for the expected model names and tensor contract.
"@ | Set-Content -LiteralPath (Join-Path $packageDirectory 'README.txt') -Encoding utf8

    $unexpectedModel = Get-ChildItem -LiteralPath $packageDirectory -Filter '*.onnx' `
        -File -Recurse | Select-Object -First 1
    if ($unexpectedModel) {
        throw "An ONNX model was accidentally added to $packageDirectory"
    }

    & (Join-Path $packageDirectory 'yolo26-seg.exe') --help | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "$Implementation packaged executable failed its runtime smoke test."
    }

    if (Test-Path -LiteralPath $archive) {
        Remove-Item -LiteralPath $archive -Force
    }
    Compress-Archive -LiteralPath $packageDirectory -DestinationPath $archive -CompressionLevel Optimal
    Write-Host "Created $archive"
}

New-ReleasePackage -Implementation 'cpp' -Executable $cppExecutable
New-ReleasePackage -Implementation 'rust' -Executable $rustExecutable
Remove-Item -LiteralPath $stagingRoot -Recurse -Force
