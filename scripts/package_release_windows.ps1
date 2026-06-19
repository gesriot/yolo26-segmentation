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
$modelDirectory = if ($env:RELEASE_MODEL_DIR) {
    $env:RELEASE_MODEL_DIR
}
else {
    Join-Path $rootDirectory 'models\yolo26'
}
$modelPath = Join-Path $modelDirectory 'yolo26n-seg.onnx'
$modelInfo = Join-Path $modelDirectory 'MODEL_INFO.md'
$modelLicense = Join-Path $modelDirectory 'ULTRALYTICS-AGPL-3.0.txt'

foreach ($path in @($cppExecutable, $rustExecutable, $modelPath, $modelInfo, $modelLicense)) {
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
        (Join-Path $packageDirectory 'models')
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
    Copy-Item -LiteralPath $modelPath `
        -Destination (Join-Path $packageDirectory 'models\yolo26n-seg.onnx')
    Copy-Item -LiteralPath $modelInfo `
        -Destination (Join-Path $packageDirectory 'models\MODEL_INFO.md')
    Copy-Item -LiteralPath $modelLicense `
        -Destination (Join-Path $packageDirectory 'licenses\Ultralytics-AGPL-3.0.txt')
    Copy-Item -LiteralPath (Join-Path $opencvRoot 'src\LICENSE') `
        -Destination (Join-Path $packageDirectory 'licenses\OpenCV-LICENSE')
    Copy-OpenCvThirdPartyLicenses `
        -Destination (Join-Path $packageDirectory 'licenses\OpenCV-third-party')
    Copy-Item -LiteralPath $opencvDlls.FullName -Destination $packageDirectory
    Copy-Item -LiteralPath $crtDlls.FullName -Destination $packageDirectory

    @"
YOLO26 segmentation $Version ($Implementation, windows-latest)

This archive is self-contained. It includes the YOLO26n segmentation ONNX model,
OpenCV 5 and MSVC runtime DLLs, the COCO class list and a sample image.

Example (PowerShell):
  .\yolo26-seg.exe --model models\yolo26n-seg.onnx --input sample\bus.jpg --classes classes\coco80.txt --output result.png --json result.json

The project code is MIT licensed. The bundled Ultralytics model is AGPL-3.0;
see models\MODEL_INFO.md and licenses\Ultralytics-AGPL-3.0.txt.
"@ | Set-Content -LiteralPath (Join-Path $packageDirectory 'README.txt') -Encoding utf8

    $binaryHash = (Get-FileHash -LiteralPath (Join-Path $packageDirectory 'yolo26-seg.exe') `
        -Algorithm SHA256).Hash.ToLowerInvariant()
    $modelHash = (Get-FileHash -LiteralPath (Join-Path $packageDirectory 'models\yolo26n-seg.onnx') `
        -Algorithm SHA256).Hash.ToLowerInvariant()
    @(
        "$binaryHash *yolo26-seg.exe"
        "$modelHash *models/yolo26n-seg.onnx"
    ) | Set-Content -LiteralPath (Join-Path $packageDirectory 'SHA256SUMS.txt') -Encoding ascii

    if (Test-Path -LiteralPath $archive) {
        Remove-Item -LiteralPath $archive -Force
    }
    Compress-Archive -LiteralPath $packageDirectory -DestinationPath $archive -CompressionLevel Optimal

    # Exercise the executable and model extracted from the final ZIP.
    $verifyRoot = Join-Path $stagingRoot "verify-$Implementation"
    if (Test-Path -LiteralPath $verifyRoot) {
        Remove-Item -LiteralPath $verifyRoot -Recurse -Force
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $verifyRoot
    $verifyPackage = Join-Path $verifyRoot $assetName
    $verifyExecutable = Join-Path $verifyPackage 'yolo26-seg.exe'
    $verifyModel = Join-Path $verifyPackage 'models\yolo26n-seg.onnx'
    if (-not (Test-Path -LiteralPath $verifyExecutable -PathType Leaf)) {
        throw "Executable is missing from final archive: $archive"
    }
    if (-not (Test-Path -LiteralPath $verifyModel -PathType Leaf)) {
        throw "Bundled model is missing from final archive: $archive"
    }
    $verifyArguments = @(
        '--model', $verifyModel,
        '--input', (Join-Path $verifyPackage 'sample\bus.jpg'),
        '--classes', (Join-Path $verifyPackage 'classes\coco80.txt'),
        '--output', (Join-Path $verifyRoot 'result.png'),
        '--json', (Join-Path $verifyRoot 'result.json'),
        '--warmup', '0',
        '--iterations', '1'
    )
    & $verifyExecutable @verifyArguments | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "$Implementation archived executable failed its end-to-end smoke test."
    }
    Remove-Item -LiteralPath $verifyRoot -Recurse -Force
    Write-Host "Created $archive"
}

New-ReleasePackage -Implementation 'cpp' -Executable $cppExecutable
New-ReleasePackage -Implementation 'rust' -Executable $rustExecutable
Remove-Item -LiteralPath $stagingRoot -Recurse -Force
