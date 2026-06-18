[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Command
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

. (Join-Path $PSScriptRoot 'windows_common.ps1')
$physicalRootDirectory = Split-Path -Parent $PSScriptRoot
$workspaceMapping = New-SafeWorkspaceMapping $physicalRootDirectory
if ($workspaceMapping.Root -ne (Resolve-Path -LiteralPath $physicalRootDirectory).Path.TrimEnd('\')) {
    try {
        & (Join-Path $workspaceMapping.Root 'scripts\cargo_opencv.ps1') @PSBoundParameters
    }
    finally {
        Remove-SafeWorkspaceMapping $workspaceMapping
    }
    return
}

$rootDirectory = $physicalRootDirectory
$opencvInstall = Join-Path $rootDirectory 'third_party\opencv\5.0.0-alpha\install'

if (-not $Command -or $Command.Count -eq 0) {
    throw 'Usage: scripts\cargo_opencv.ps1 cargo <arguments>'
}
if (-not (Test-Path -LiteralPath $opencvInstall -PathType Container)) {
    throw "OpenCV was not found at $opencvInstall. Run scripts\build_opencv_windows.ps1 first."
}

Import-MsvcEnvironment
$libClangDirectory = Get-LibClangDirectory
$clangBinDirectory = Get-ClangBinDirectory $libClangDirectory
$opencvCMakeDirectory = Get-OpenCvCMakeDirectory $opencvInstall
$opencvBinDirectory = Join-Path $opencvInstall 'bin'
$opencvLibDirectory = Join-Path $opencvInstall 'lib'
$opencvIncludeDirectory = Join-Path $opencvInstall 'include'

# Drive the `opencv` crate through its deterministic "environment" probe instead of the
# cmake probe. On Windows the cmake probe mangles the absolute library paths it gets back
# from CMake (backslashes are stripped, so paths collapse into a single broken token), which
# produces unusable link directives. Supplying the libraries, search path and headers
# explicitly links the project-local OpenCV DLLs dynamically against the fresh import
# libraries (no static bundling, so a later OpenCV rebuild is always picked up).
$env:OPENCV_INCLUDE_PATHS = $opencvIncludeDirectory
$env:OPENCV_LINK_PATHS = $opencvLibDirectory
$env:OPENCV_LINK_LIBS = 'opencv_core500,opencv_dnn500,opencv_imgproc500,opencv_imgcodecs500,opencv_highgui500,opencv_videoio500'
$env:OPENCV_CMAKE_NAME = 'OpenCV'
$env:OPENCV_DISABLE_PROBES = 'cmake,vcpkg_cmake,vcpkg,pkg_config'
$env:OPENCV_MSVC_CRT = 'dynamic'

# libclang.dll (the parser) and clang.exe (system include discovery) must come from the same
# LLVM install, and it must be Clang 19 or newer: the MSVC 14.5x STL rejects older Clang
# (STL1000), and a mismatched clang.exe resource dir trips "undeclared builtin" errors. The
# project-local pip libclang (18, and DLL-only) is therefore not usable here. LIBCLANG_PATH
# selects the parser; the matching clang.exe is put on PATH below.
$env:LIBCLANG_PATH = $libClangDirectory
$pathPrefix = @($opencvBinDirectory, $libClangDirectory)
if ($clangBinDirectory) {
    $pathPrefix += $clangBinDirectory
}
$env:Path = "$($pathPrefix -join ';');$env:Path"

$executable = $Command[0]
$arguments = if ($Command.Count -gt 1) { $Command[1..($Command.Count - 1)] } else { @() }
Invoke-Checked $executable $arguments
