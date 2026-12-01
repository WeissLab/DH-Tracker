# DH-Tracker installer / updater (Windows).
#
# New computer: double-click "Install DH-Tracker.bat" (from the GitHub page), or in PowerShell:
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/WeissLab/DH-Tracker/main/install.ps1)))
#
# 1. asks where to install (default Documents\DH-Tracker)
# 2. downloads the newest version from github.com/WeissLab/DH-Tracker and unzips it there
# 3. offers to install Miniconda (winget) if there is no conda
# 4. runs "Setup DH-Tracker.bat" (Python environment, tests, your movies and results folders)
# 5. opens the install folder, which holds "Start DH-Tracker.bat"
#
# Update (Start DH-Tracker.bat offers it when GitHub has a newer version):
#   install.ps1 -Target <install folder> -Update
# replaces the program files only: results, calibration caches and settings are kept.
param(
    [string]$Target = "",
    [switch]$Update
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"          # Invoke-WebRequest is very slow with its progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Repo = "WeissLab/DH-Tracker"
$Name = "DH-Tracker"

function Say($msg) { Write-Host $msg }
function Fail($msg) {
    Write-Host ""; Write-Host "ERROR: $msg" -ForegroundColor Red
    try { Read-Host "Press Enter to close" | Out-Null } catch { }
    exit 1
}

function Choose-Folder($default) {
    Say "Choose the folder to install $Name in (a folder dialog; it may open behind this window)."
    try {
        Add-Type -AssemblyName System.Windows.Forms
        $d = New-Object System.Windows.Forms.FolderBrowserDialog
        $d.Description = "$Name`: install folder (a '$Name' folder is created inside the folder you pick)"
        $d.SelectedPath = [Environment]::GetFolderPath("MyDocuments")
        $d.ShowNewFolderButton = $true
        $top = New-Object System.Windows.Forms.Form -Property @{TopMost = $true}
        if ($d.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) { return (Join-Path $d.SelectedPath $Name) }
    } catch { }
    $a = Read-Host "Install folder [$default]"
    if ($a) { return $a } else { return $default }
}

# ---- which version: the newest commit on main
try {
    $sha = (Invoke-RestMethod -UseBasicParsing -TimeoutSec 20 -Headers @{Accept = "application/vnd.github.sha"} `
        "https://api.github.com/repos/$Repo/commits/main").ToString().Trim()
} catch { Fail "Could not reach GitHub ($($_.Exception.Message)). Check the internet connection." }
if ($sha -notmatch '^[0-9a-f]{40}$') { Fail "Unexpected answer from GitHub: $sha" }

if (-not $Target) {
    $Target = Choose-Folder (Join-Path ([Environment]::GetFolderPath("MyDocuments")) $Name)
}
$Target = [IO.Path]::GetFullPath($Target)
function Install-Version {
    $verFile = Join-Path $Target "version.txt"
    $setupPending = Join-Path $Target ".dhtracker-setup-pending"
    if ($Update -and -not (Test-Path -LiteralPath $setupPending) -and (Test-Path -LiteralPath $verFile) -and ([IO.File]::ReadAllText($verFile).Trim() -eq $sha)) {
        Say "$Name is up to date ($($sha.Substring(0,7)))."; return
    }
    Say ""
    Say "$(if ($Update) {'Updating'} else {'Installing'}) $Name ($($sha.Substring(0,7))) in $Target"

    # ---- download and unpack (into a temporary folder first)
    $tmpRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
    $tmp = Join-Path $tmpRoot ("dhtracker_" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        $zip = Join-Path $tmp "src.zip"
        Say "Downloading from github.com/$Repo ..."
        try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 300 "https://github.com/$Repo/archive/$sha.zip" -OutFile $zip }
        catch { Fail "Download failed ($($_.Exception.Message))." }
        Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
        $src = Get-ChildItem -LiteralPath $tmp -Directory | Select-Object -First 1
        if (-not $src -or -not (Test-Path -LiteralPath (Join-Path $src.FullName "DHPSF_pipeline\analyze.py"))) { Fail "The download does not look like $Name." }
        $oldReq = Join-Path $Target "DHPSF_pipeline\requirements.txt"
        $requirements = [IO.File]::ReadAllText((Join-Path $src.FullName "DHPSF_pipeline\requirements.txt"))
        $packagesChanged = -not [IO.File]::Exists($oldReq) -or [IO.File]::ReadAllText($oldReq) -cne $requirements
        $unfinishedSetup = (Test-Path -LiteralPath $setupPending) -and ([IO.File]::ReadAllText($setupPending).Trim() -notmatch '^files-only [0-9a-f]{40}$')
        $needsSetup = -not $Update -or $packagesChanged -or $unfinishedSetup
        $pendingStep = if ($needsSetup) { 'setup' } else { 'files-only' }
        Set-Content -LiteralPath $setupPending -Value "$pendingStep $sha" -Encoding ascii
        # copy over the program files; results (runs\), calibration caches and anything else already there are kept
        robocopy $src.FullName $Target /E /R:2 /W:1 /NFL /NDL /NJH /NJS /NP /XD runs calibrations exports /XF version.txt setup_log.txt .dhtracker-python .dhtracker-setup-pending .dhtracker-install.lock | Out-Null
        if ($LASTEXITCODE -ge 8) { Fail "Copying the files to $Target failed (robocopy code $LASTEXITCODE)." }
    } finally {
        $scratch = Get-Item -LiteralPath $tmp -ErrorAction SilentlyContinue
        if ($scratch -and $scratch.Parent.FullName -eq $tmpRoot -and $scratch.FullName -eq $tmp -and
            -not ($scratch.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            Remove-Item -LiteralPath $scratch.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    # ---- conda: offer Miniconda if there is none
    $condaFinder = Join-Path $Target 'conda.ps1'
    if ($needsSetup -and -not (& $condaFinder)) {
        Say ""
        Say "$Name needs Miniconda (free) for its Python packages, and it is not installed."
        $a = Read-Host "Install Miniconda now with winget? [Y/n]"
        if ($a -notmatch '^[nN]') {
            winget install --id Anaconda.Miniconda3 -e --source winget --accept-package-agreements --accept-source-agreements
            if (-not (& $condaFinder)) { Fail "Miniconda was not found after installing it. Install it from the Anaconda website, then run 'Setup $Name.bat' in $Target." }
        } else {
            Fail "Install Miniconda (from the Anaconda website), then run 'Setup $Name.bat' in $Target."
        }
    }

    # ---- set up (always on a new install; on an update only when the packages changed)
    $setup = Join-Path $Target "Setup $Name.bat"
    if ($needsSetup) {
        Say ""
        Say "Running the setup (Python environment, tests, your folders)..."
        & $setup
        if ($LASTEXITCODE -ne 0) { Fail "The setup did not finish; see setup_log.txt in $Target." }
    }
    Set-Content -LiteralPath $verFile -Value $sha -Encoding ascii
    if (Test-Path -LiteralPath $setupPending) { [IO.File]::Delete($setupPending) }

    Say ""
    Say "$Name $(if ($Update) {'updated'} else {'installed'}) in $Target ($($sha.Substring(0,7)))."
    if (-not $Update) {
        Say "To use it, double-click 'Start $Name.bat' in that folder (opening it now)."
        try { Start-Process explorer.exe -ArgumentList "`"$Target`"" } catch { }
    }
}

[IO.Directory]::CreateDirectory($Target) | Out-Null
$lockPath = Join-Path $Target '.dhtracker-install.lock'
try {
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    Fail "Could not lock $Target for this installation. Close any other DH-Tracker installer and retry. $($_.Exception.Message)"
}
try { Install-Version } finally { $lock.Dispose() }
if ($PSCommandPath) { exit 0 }
