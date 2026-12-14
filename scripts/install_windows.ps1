# ==============================================================================
# Mozenz Installer for Windows (PowerShell)
# ==============================================================================
# Installs Mozenz from a prebuilt release package (zip, msi, or directory).
# Run with: Set-ExecutionPolicy Bypass -Scope Process -Force; .\install.ps1
# ==============================================================================

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir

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
    $LocalMsi = Get-ChildItem -Path $ScriptDir -Filter "*.msi" -ErrorAction SilentlyContinue | Select-Object -First 1
    $LocalZip = Get-ChildItem -Path $ScriptDir -Filter "Mozenz-windows-*.zip" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($LocalMsi) {
        $PackageArg = $LocalMsi.FullName
        Write-Host "[+] Auto-detected MSI installer at: $($LocalMsi.FullName)" -ForegroundColor Green
    } elseif ($LocalZip) {
        $PackageArg = $LocalZip.FullName
        Write-Host "[+] Auto-detected package archive at: $($LocalZip.FullName)" -ForegroundColor Green
    } else {
        # Check current directory
        $CurrMsi = Get-ChildItem -Path "." -Filter "*.msi" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($CurrMsi) {
            $PackageArg = $CurrMsi.FullName
        } else {
            Write-Error "[!] No Mozenz package (.zip or .msi) found. Please run this script inside an extracted package or specify the path to Mozenz-windows-x64.zip."
            exit 1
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
$PackageModelsDir = ""

try {
    if (-not (Test-Path -LiteralPath $PackageArg)) {
        Write-Error "[!] Specified package path not found: $PackageArg"
        exit 1
    }

    $ResolvedPath = (Resolve-Path -LiteralPath $PackageArg).Path
    $Item = Get-Item -LiteralPath $ResolvedPath

    if ($Item.PSIsContainer) {
        $FoundMsi = Get-ChildItem -Path $ResolvedPath -Filter "*.msi" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundMsi) {
            $MsiPath = $FoundMsi.FullName
        } else {
            Write-Error "[!] No .msi installer found inside directory: $ResolvedPath"
            exit 1
        }
        $FoundModels = Get-ChildItem -Path $ResolvedPath -Filter "models" -Directory -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundModels) {
            $PackageModelsDir = $FoundModels.FullName
        }
    } elseif ($ResolvedPath -match '\.zip$') {
        $TempExtractDir = Join-Path ([System.IO.Path]::GetTempPath()) ("mozenz_install_" + [guid]::NewGuid().ToString("N"))
        Write-Host "[+] Extracting package archive: $ResolvedPath" -ForegroundColor Cyan
        Expand-Archive -LiteralPath $ResolvedPath -DestinationPath $TempExtractDir -Force
        $FoundMsi = Get-ChildItem -Path $TempExtractDir -Filter "*.msi" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundMsi) {
            $MsiPath = $FoundMsi.FullName
        } else {
            Write-Error "[!] No .msi installer found inside archive: $ResolvedPath"
            exit 1
        }
        $FoundModels = Get-ChildItem -Path $TempExtractDir -Filter "models" -Directory -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($FoundModels) {
            $PackageModelsDir = $FoundModels.FullName
        }
    } elseif ($ResolvedPath -match '\.msi$') {
        $MsiPath = $ResolvedPath
        $DirOfMsi = Split-Path -Parent $ResolvedPath
        $PossibleModels = Join-Path $DirOfMsi "models"
        if (Test-Path $PossibleModels) {
            $PackageModelsDir = $PossibleModels
        }
    } else {
        Write-Error "[!] Unexpected file format: $ResolvedPath (expected .zip or .msi)"
        exit 1
    }

    Write-Host "[+] Installing MSI: $MsiPath" -ForegroundColor Green

    # 1. Run MSI Installation
    # Note: The MSI installer already bundles base models in C:\Program Files (x86)\Mozenz\models\,
    # and GruConfigManager automatically initializes %USERPROFILE%\AppData\LocalLow\Mozenz\mozenz_config.ini
    # on first launch (completely independent from MoGRU and Mozc).
    Write-Host "=== Installing Mozenz ===" -ForegroundColor Cyan
    $InstallLogPath = Join-Path ([System.IO.Path]::GetTempPath()) "mozenz_install.log"
    $MsiArgs = "/i `"$MsiPath`" /qb /l*v `"$InstallLogPath`""
    if ($isAdmin) {
        $Process = Start-Process -FilePath "msiexec.exe" -ArgumentList $MsiArgs -Wait -PassThru
    } else {
        $Process = Start-Process -FilePath "msiexec.exe" -ArgumentList $MsiArgs -Verb RunAs -Wait -PassThru
    }
    if ($Process.ExitCode -ne 0 -and $Process.ExitCode -ne 3010) {
        Write-Error "msiexec.exe failed with exit code $($Process.ExitCode). See log: $InstallLogPath"
        exit $Process.ExitCode
    }
} finally {
    if ($TempExtractDir -and (Test-Path -LiteralPath $TempExtractDir)) {
        Remove-Item -LiteralPath $TempExtractDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 2. Clean up stale duplicate base models in Mozenz user profile (independent from MoGRU and Mozc)
$UserMozenzDir = Join-Path $env:USERPROFILE "AppData\LocalLow\Mozenz"
if (Test-Path $UserMozenzDir) {
    foreach ($ModelName in @("grumodel.bin", "chardata.bin", "grumodel_new.bin", "chardata_new.bin")) {
        Remove-Item -Path (Join-Path $UserMozenzDir $ModelName) -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "=== Installation Complete! ===" -ForegroundColor Green
Write-Host "Mozenz (Mozc with Zenzai + GRU Language Models) is now installed on Windows."
Write-Host "You can switch to Mozenz using Windows Key + Space."
