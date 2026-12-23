# ==============================================================================
# Mozenz Installer for Windows (PowerShell)
# ==============================================================================
# Installs Mozenz from a prebuilt release package (zip, msi, or directory).
# Run with: Set-ExecutionPolicy Bypass -Scope Process -Force; .\install.ps1
# ==============================================================================

$ErrorActionPreference = "Stop"

function Fail-Install {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [int]$ExitCode = 1
    )
    [Console]::Error.WriteLine($Message)
    exit $ExitCode
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "=== Mozenz Installer for Windows ===" -ForegroundColor Cyan

$PackageArg = ""
for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -in @("-h", "--help", "-Help")) {
        Write-Host "Usage: .\install.ps1 [ <path-to-Mozenz-windows-x64.zip-or-msi-or-dir> ]"
        Write-Host "       (When run inside extracted Mozenz package, arguments can be omitted)"
        exit 0
    } elseif ($args[$i] -in @("--binary", "-Binary", "-b")) {
        if ($i + 1 -lt $args.Count) {
            $PackageArg = $args[$i + 1]
            $i++
        }
    } elseif (-not $PackageArg) {
        $PackageArg = $args[$i]
    }
}

if (-not $PackageArg) {
    # Auto-detection when run without arguments inside extracted package or alongside zip
    $LocalMsi = Get-ChildItem -LiteralPath $ScriptDir -Filter "*.msi" -File -ErrorAction SilentlyContinue | Select-Object -First 1
    $LocalZip = Get-ChildItem -LiteralPath $ScriptDir -Filter "Mozenz-windows-*.zip" -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($LocalMsi) {
        $PackageArg = $LocalMsi.FullName
        Write-Host "[+] Auto-detected MSI installer at: $($LocalMsi.FullName)" -ForegroundColor Green
    } elseif ($LocalZip) {
        $PackageArg = $LocalZip.FullName
        Write-Host "[+] Auto-detected package archive at: $($LocalZip.FullName)" -ForegroundColor Green
    } else {
        # Check current directory (.msi or .zip)
        $CurrDir = (Get-Location).ProviderPath
        $CurrMsi = Get-ChildItem -LiteralPath $CurrDir -Filter "*.msi" -File -ErrorAction SilentlyContinue | Select-Object -First 1
        $CurrZip = Get-ChildItem -LiteralPath $CurrDir -Filter "Mozenz-windows-*.zip" -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($CurrMsi) {
            $PackageArg = $CurrMsi.FullName
        } elseif ($CurrZip) {
            $PackageArg = $CurrZip.FullName
        } else {
            Fail-Install "[!] No Mozenz package (.zip or .msi) found. Please run this script inside an extracted package or specify the path to Mozenz-windows-x64.zip."
        }
    }
}

# Check Administrator Rights
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "[*] Requesting Administrator privileges (UAC) for MSI installation..." -ForegroundColor Yellow
}

$MsiPath = ""
$TempExtractDir = ""

try {
    if (-not (Test-Path -LiteralPath $PackageArg)) {
        Fail-Install "[!] Specified package path not found: $PackageArg"
    }

    $ResolvedPath = (Resolve-Path -LiteralPath $PackageArg).Path
    $Item = Get-Item -LiteralPath $ResolvedPath

    if ($Item.PSIsContainer) {
        $FoundMsi = Get-ChildItem -LiteralPath $ResolvedPath -Filter "*.msi" -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundMsi) {
            $MsiPath = $FoundMsi.FullName
        } else {
            Fail-Install "[!] No .msi installer found inside directory: $ResolvedPath"
        }
    } elseif ($ResolvedPath -match '\.zip$') {
        $TempExtractDir = Join-Path ([System.IO.Path]::GetTempPath()) ("mozenz_install_" + [guid]::NewGuid().ToString("N"))
        Write-Host "[+] Extracting package archive: $ResolvedPath" -ForegroundColor Cyan
        Expand-Archive -LiteralPath $ResolvedPath -DestinationPath $TempExtractDir -Force
        $FoundMsi = Get-ChildItem -LiteralPath $TempExtractDir -Filter "*.msi" -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundMsi) {
            $MsiPath = $FoundMsi.FullName
        } else {
            Fail-Install "[!] No .msi installer found inside archive: $ResolvedPath"
        }
    } elseif ($ResolvedPath -match '\.msi$') {
        $MsiPath = $ResolvedPath
    } else {
        Fail-Install "[!] Unexpected file format: $ResolvedPath (expected .zip or .msi)"
    }

    Write-Host "[+] Installing MSI: $MsiPath" -ForegroundColor Green

    # 1. Run MSI Installation
    # Note: The MSI installer already bundles base models in C:\Program Files (x86)\Mozenz\models\,
    # and GruConfigManager automatically initializes %USERPROFILE%\AppData\LocalLow\Mozenz\mozenz_config.ini
    # on first launch (completely independent from MoGRU and Mozc).
    Write-Host "=== Installing Mozenz ===" -ForegroundColor Cyan
    $LogStamp = (Get-Date -Format "yyyyMMdd_HHmmss") + "_" + $PID
    $InstallLogPath = Join-Path ([System.IO.Path]::GetTempPath()) "mozenz_install_$LogStamp.log"
    $MsiArgs = "/i `"$MsiPath`" /qb /l*v `"$InstallLogPath`""
    try {
        if ($isAdmin) {
            $Process = Start-Process -FilePath "msiexec.exe" -ArgumentList $MsiArgs -Wait -PassThru
        } else {
            $Process = Start-Process -FilePath "msiexec.exe" -ArgumentList $MsiArgs -Verb RunAs -Wait -PassThru
        }
    } catch [System.ComponentModel.Win32Exception] {
        if ($_.Exception.NativeErrorCode -eq 1223) {
            Fail-Install "[!] Administrator elevation (UAC) was cancelled by user." 1223
        }
        throw
    }
    if ($Process.ExitCode -ne 0 -and $Process.ExitCode -ne 3010) {
        Fail-Install "[!] msiexec.exe failed with exit code $($Process.ExitCode). See log: $InstallLogPath" $Process.ExitCode
    }
} finally {
    if ($TempExtractDir -and (Test-Path -LiteralPath $TempExtractDir)) {
        Remove-Item -LiteralPath $TempExtractDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 2. Clean up stale duplicate base models in Mozenz user profile (independent from MoGRU and Mozc)
$UserMozenzDir = Join-Path $env:USERPROFILE "AppData\LocalLow\Mozenz"
if (Test-Path -LiteralPath $UserMozenzDir) {
    foreach ($ModelName in @("grumodel.bin", "chardata.bin", "grumodel_new.bin", "chardata_new.bin")) {
        $ModelFile = Join-Path $UserMozenzDir $ModelName
        if (Test-Path -LiteralPath $ModelFile) {
            Remove-Item -LiteralPath $ModelFile -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "=== Installation Complete! ===" -ForegroundColor Green
Write-Host "Mozenz (Mozc with Zenzai + GRU Language Models) is now installed on Windows."
Write-Host "You can switch to Mozenz using Windows Key + Space."
