[CmdletBinding()]
param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',

    [ValidateRange(1, 256)]
    [int]$Jobs = [Environment]::ProcessorCount,

    [string]$NinjaPath,

    [switch]$SkipOpenCV,

    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

. (Join-Path $PSScriptRoot 'windows_common.ps1')
$physicalRootDirectory = Split-Path -Parent $PSScriptRoot
$workspaceMapping = New-SafeWorkspaceMapping $physicalRootDirectory
if ($workspaceMapping.Root -ne (Resolve-Path -LiteralPath $physicalRootDirectory).Path.TrimEnd('\')) {
    try {
        & (Join-Path $workspaceMapping.Root 'scripts\build_windows.ps1') @PSBoundParameters
    }
    finally {
        Remove-SafeWorkspaceMapping $workspaceMapping
    }
    return
}

$rootDirectory = $physicalRootDirectory
$opencvInstall = Join-Path $rootDirectory 'third_party\opencv\5.0.0-alpha\install'
$configurationName = $Configuration.ToLowerInvariant()
$rustDirectory = Join-Path $rootDirectory 'rust'
$cargoWrapper = Join-Path $PSScriptRoot 'cargo_opencv.ps1'

Import-MsvcEnvironment

if (-not $SkipOpenCV) {
    & (Join-Path $PSScriptRoot 'build_opencv_windows.ps1') `
        -Configuration $Configuration -Jobs $Jobs -NinjaPath $NinjaPath
}
if (-not (Test-Path -LiteralPath $opencvInstall -PathType Container)) {
    throw "OpenCV install is missing at $opencvInstall"
}

& (Join-Path $PSScriptRoot 'get_onnxruntime_windows.ps1')

$opencvCMakeDirectory = Get-OpenCvCMakeDirectory $opencvInstall
$opencvBinDirectory = Join-Path $opencvInstall 'bin'
$env:Path = "$opencvBinDirectory;$env:Path"

$ninja = Get-NinjaPath $NinjaPath
$generator = if ($ninja) { 'Ninja' } else { 'NMake Makefiles' }
$generatorName = if ($ninja) { 'ninja' } else { 'nmake' }
$cppBuildDirectory = Join-Path $rootDirectory "build\windows-$configurationName-$generatorName"
$configureArguments = @(
    '-S', $rootDirectory,
    '-B', $cppBuildDirectory,
    '-G', $generator,
    "-DCMAKE_BUILD_TYPE=$Configuration",
    '-DCMAKE_CXX_STANDARD=20',
    '-DCMAKE_CXX_STANDARD_REQUIRED=ON',
    '-DCMAKE_CXX_EXTENSIONS=OFF',
    "-DOpenCV_DIR=$opencvCMakeDirectory"
)
if ($ninja) {
    $configureArguments += "-DCMAKE_MAKE_PROGRAM=$ninja"
}

Write-Host "Configuring C++ project ($generator, $Configuration)"
Invoke-Checked cmake $configureArguments
$cppBuildArguments = @('--build', $cppBuildDirectory)
if ($ninja) {
    $cppBuildArguments += @('--parallel', $Jobs.ToString())
}
Invoke-Checked cmake $cppBuildArguments

if (-not $SkipTests) {
    Invoke-Checked ctest @('--test-dir', $cppBuildDirectory, '--output-on-failure')
}

[string[]]$cargoProfileArguments = if ($Configuration -eq 'Release') { @('--release') } else { @() }
Push-Location $rustDirectory
try {
    & $cargoWrapper cargo build --locked --workspace @cargoProfileArguments
    if (-not $SkipTests) {
        & $cargoWrapper cargo test --locked --workspace @cargoProfileArguments
    }
}
finally {
    Pop-Location
}

if (-not $SkipTests) {
    $model = @('n', 's', 'm', 'l', 'x') |
        ForEach-Object { Join-Path $rootDirectory "models\yolo26\yolo26${_}-seg.onnx" } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1

    if ($model) {
        $modelSize = [IO.Path]::GetFileNameWithoutExtension($model).Replace('yolo26', '').Replace('-seg', '')
        $image = Join-Path $rootDirectory 'shared\testdata\bus.jpg'
        $classes = Join-Path $rootDirectory 'shared\classes\coco80.txt'
        $outputDirectory = Join-Path $cppBuildDirectory 'test-output'
        New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
        $rustExecutable = Join-Path $rustDirectory "target\$configurationName\yolo26-seg.exe"
        $rustImage = Join-Path $outputDirectory "yolo26${modelSize}-bus-rust.png"
        $rustJson = Join-Path $outputDirectory "yolo26${modelSize}-bus-rust.json"

        Invoke-Checked $rustExecutable @(
            '--model', $model,
            '--input', $image,
            '--classes', $classes,
            '--output', $rustImage,
            '--json', $rustJson,
            '--warmup', '0',
            '--iterations', '1'
        )

        $cppJson = Join-Path $outputDirectory "yolo26${modelSize}-bus-ort.json"
        if (Test-Path -LiteralPath $cppJson -PathType Leaf) {
            $cppResult = Get-Content -LiteralPath $cppJson -Raw | ConvertFrom-Json
            $rustResult = Get-Content -LiteralPath $rustJson -Raw | ConvertFrom-Json
            if ($cppResult.detections.Count -ne $rustResult.detections.Count) {
                throw "C++ and Rust detection counts differ: $($cppResult.detections.Count) vs $($rustResult.detections.Count)"
            }
            for ($index = 0; $index -lt $cppResult.detections.Count; $index++) {
                $cppDetection = $cppResult.detections[$index]
                $rustDetection = $rustResult.detections[$index]
                $sameDiscreteValues =
                    $cppDetection.class_id -eq $rustDetection.class_id -and
                    $cppDetection.box.x -eq $rustDetection.box.x -and
                    $cppDetection.box.y -eq $rustDetection.box.y -and
                    $cppDetection.box.width -eq $rustDetection.box.width -and
                    $cppDetection.box.height -eq $rustDetection.box.height
                $confidenceDelta = [Math]::Abs(
                    [double]$cppDetection.confidence - [double]$rustDetection.confidence
                )
                # Both implementations reconstruct masks from the same cropped
                # prototype region, but they run different ONNX Runtime builds
                # (the C++ CLI links the pinned release, the Rust CLI the `ort`
                # crate binaries), so confidences may differ in the last ulps
                # and mask_pixels within a small relative tolerance. Boxes and
                # classes must still match exactly.
                $maskTolerance = 0.15
                $cppMaskPixels = [double]$cppDetection.mask_pixels
                $maskDelta = [Math]::Abs($cppMaskPixels - [double]$rustDetection.mask_pixels)
                $maskWithinTolerance =
                    $cppMaskPixels -eq 0 -or ($maskDelta / $cppMaskPixels) -le $maskTolerance
                if (-not $sameDiscreteValues -or $confidenceDelta -gt 0.0001 -or
                    -not $maskWithinTolerance) {
                    throw "C++ and Rust detection $index differ."
                }
            }
            Write-Host "C++ and Rust end-to-end results match ($($cppResult.detections.Count) detections)."
        }
    }
    else {
        Write-Warning 'No local YOLO26 ONNX model was found; end-to-end inference was skipped.'
    }
}

Write-Host 'Windows C++ and Rust build completed successfully.'
