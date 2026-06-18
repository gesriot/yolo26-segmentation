Set-StrictMode -Version Latest

function New-SafeWorkspaceMapping {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RootDirectory
    )

    $resolvedRoot = (Resolve-Path -LiteralPath $RootDirectory).Path.TrimEnd('\')
    if (-not $resolvedRoot.Contains('!')) {
        return [pscustomobject]@{
            Root = $resolvedRoot
            Drive = $null
            Created = $false
        }
    }

    foreach ($line in & subst.exe) {
        if ($line -match '^([A-Z]:)\\: => (.+)$') {
            $mappedRoot = $Matches[2].TrimEnd('\')
            if ($mappedRoot -ieq $resolvedRoot) {
                return [pscustomobject]@{
                    Root = "$($Matches[1])\"
                    Drive = $Matches[1]
                    Created = $false
                }
            }
        }
    }

    foreach ($letter in @('Y', 'X', 'W', 'V', 'U', 'T')) {
        $drive = "${letter}:"
        if (Test-Path -LiteralPath "$drive\") {
            continue
        }
        & subst.exe $drive $resolvedRoot
        if ($LASTEXITCODE -eq 0) {
            return [pscustomobject]@{
                Root = "$drive\"
                Drive = $drive
                Created = $true
            }
        }
    }

    throw "Unable to create a temporary drive mapping for $resolvedRoot"
}

function Remove-SafeWorkspaceMapping {
    param(
        [Parameter(Mandatory = $true)]
        [psobject]$Mapping
    )

    if ($Mapping.Created -and $Mapping.Drive) {
        & subst.exe $Mapping.Drive /d
    }
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,

        [Parameter()]
        [string[]]$ArgumentList = @()
    )

    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($ArgumentList -join ' ')"
    }
}

function Get-VcVarsPath {
    if ($env:VCVARS64_PATH -and (Test-Path -LiteralPath $env:VCVARS64_PATH -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $env:VCVARS64_PATH).Path
    }

    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $instances = & $vswhere -all -products '*' -format json | ConvertFrom-Json
        foreach ($instance in @($instances | Sort-Object installationVersion -Descending)) {
            $candidate = Join-Path $instance.installationPath 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return $candidate
            }
        }
    }

    $roots = @(
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio'),
        (Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio')
    )
    foreach ($root in $roots) {
        if (-not (Test-Path -LiteralPath $root -PathType Container)) {
            continue
        }
        $candidate = Get-ChildItem -LiteralPath $root -Filter vcvars64.bat -File -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($candidate) {
            return $candidate.FullName
        }
    }

    throw 'MSVC x64 tools were not found. Install the Visual Studio C++ desktop workload.'
}

function Import-MsvcEnvironment {
    $currentCompiler = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($currentCompiler -and $env:VSCMD_ARG_TGT_ARCH -eq 'x64') {
        return
    }

    $vcvars = Get-VcVarsPath
    Write-Host "Loading MSVC x64 environment from $vcvars"
    $environmentLines = & $env:ComSpec /d /s /c "`"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "vcvars64.bat failed with exit code $LASTEXITCODE"
    }

    # Some PowerShell hosts pass both PATH and Path to cmd.exe. vcvars updates
    # PATH, while the stale mixed-case duplicate can otherwise overwrite it.
    $importedNames = [Collections.Generic.HashSet[string]]::new(
        [StringComparer]::OrdinalIgnoreCase
    )
    foreach ($line in $environmentLines) {
        if ($line -match '^([^=]+)=(.*)$') {
            if ($importedNames.Add($Matches[1])) {
                [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
            }
        }
    }

    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        throw 'vcvars64.bat completed, but cl.exe is still unavailable.'
    }
}

function Get-NinjaPath {
    param([string]$RequestedPath)

    if ($RequestedPath) {
        if (-not (Test-Path -LiteralPath $RequestedPath -PathType Leaf)) {
            throw "Ninja was not found at $RequestedPath"
        }
        return (Resolve-Path -LiteralPath $RequestedPath).Path
    }

    $command = Get-Command ninja.exe -ErrorAction SilentlyContinue
    if ($command) {
        $item = Get-Item -LiteralPath $command.Source -Force
        if ($item.LinkType -eq 'SymbolicLink' -and $item.Target) {
            return [string]$item.Target
        }
        return $command.Source
    }

    $repoRoot = Split-Path -Parent $PSScriptRoot
    $localNinja = Get-ChildItem -LiteralPath (Join-Path $repoRoot 'third_party\tools') `
        -Filter ninja.exe -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($localNinja) {
        return $localNinja.FullName
    }

    return $null
}

function Get-LibClangDirectory {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $candidates = @()

    if ($env:LIBCLANG_PATH) {
        $candidates += $env:LIBCLANG_PATH
    }
    # Prefer a full LLVM install (its libclang.dll matches the clang.exe used for include
    # discovery and is new enough for the toolchain's headers). The project-local pip libclang
    # is only a last-resort fallback because it ships an older libclang without a clang.exe.
    $candidates += @(
        (Join-Path $env:ProgramFiles 'LLVM\bin'),
        'H:\Program Files\LLVM\bin',
        'C:\Program Files\LLVM\bin',
        (Join-Path $repoRoot 'third_party\llvm\bin')
    )

    $llvmInstall = Get-ItemProperty `
        'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*', `
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*', `
        'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*' `
        -ErrorAction SilentlyContinue |
        Where-Object {
            $_.PSObject.Properties['DisplayName'] -and $_.DisplayName -eq 'LLVM'
        } |
        Select-Object -First 1
    if ($llvmInstall) {
        if ($llvmInstall.PSObject.Properties['InstallLocation'] -and $llvmInstall.InstallLocation) {
            $candidates += Join-Path $llvmInstall.InstallLocation 'bin'
        }
        elseif ($llvmInstall.PSObject.Properties['UninstallString'] -and $llvmInstall.UninstallString) {
            $uninstaller = $llvmInstall.UninstallString.Trim('"')
            $candidates += Join-Path (Split-Path -Parent $uninstaller) 'bin'
        }
    }

    try {
        $vcvars = Get-VcVarsPath
        $visualStudioRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $vcvars))
        $candidates += Join-Path $visualStudioRoot 'Tools\Llvm\x64\bin'
        $candidates += Join-Path $visualStudioRoot 'Tools\Llvm\bin'
    }
    catch {
        # The final diagnostic below covers a missing Visual Studio installation too.
    }

    $clang = Get-Command clang.exe -ErrorAction SilentlyContinue
    if ($clang) {
        $candidates += Split-Path -Parent $clang.Source
    }

    # Last resort: the pip "libclang" wheel (libclang.dll only, no clang.exe).
    $candidates += (Join-Path $repoRoot 'third_party\libclang\clang\native')

    foreach ($candidate in $candidates | Where-Object { $_ } | Select-Object -Unique) {
        if (Test-Path -LiteralPath (Join-Path $candidate 'libclang.dll') -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    throw @'
libclang.dll was not found. Rust OpenCV bindings require LLVM/Clang.
Install the LLVM toolchain, or set LIBCLANG_PATH to the directory containing libclang.dll.
'@
}

function Get-ClangBinDirectory {
    param([string]$LibClangDirectory)

    # The opencv binding generator shells out to a clang executable to learn the system
    # include search paths. libclang.dll alone (for example the pip "libclang" wheel) does not
    # provide it, so locate a clang.exe and let the caller put its directory on PATH. The
    # actual libclang that gets loaded is still chosen through LIBCLANG_PATH.
    $command = Get-Command clang.exe -ErrorAction SilentlyContinue
    if ($command) {
        return (Split-Path -Parent $command.Source)
    }

    $candidates = @()
    if ($LibClangDirectory) {
        $candidates += $LibClangDirectory
    }
    if ($env:LIBCLANG_PATH) {
        $candidates += $env:LIBCLANG_PATH
    }
    foreach ($drive in @($env:ProgramFiles, 'H:\Program Files', 'C:\Program Files', 'H:\Program Files (x86)')) {
        if ($drive) {
            $candidates += (Join-Path $drive 'LLVM\bin')
        }
    }

    foreach ($candidate in $candidates | Where-Object { $_ } | Select-Object -Unique) {
        if (Test-Path -LiteralPath (Join-Path $candidate 'clang.exe') -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    return $null
}

function Get-OpenCvCMakeDirectory {
    param(
        [Parameter(Mandatory = $true)]
        [string]$InstallDirectory
    )

    $preferred = Join-Path $InstallDirectory 'lib\cmake\opencv5'
    $preferredModuleConfig = Join-Path $preferred 'lib'
    if (Test-Path -LiteralPath (Join-Path $preferredModuleConfig 'OpenCVModules.cmake') -PathType Leaf) {
        return $preferredModuleConfig
    }
    if (Test-Path -LiteralPath (Join-Path $preferred 'OpenCVConfig.cmake') -PathType Leaf) {
        return $preferred
    }

    $config = Get-ChildItem -LiteralPath $InstallDirectory -Filter OpenCVConfig.cmake `
        -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $config) {
        throw "OpenCVConfig.cmake was not found below $InstallDirectory"
    }
    return $config.Directory.FullName
}
