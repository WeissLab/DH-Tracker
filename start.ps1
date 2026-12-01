# Windows double-click launcher. Keep the console attached to the Explorer server.
param([switch]$SkipUpdate)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

function Find-ExplorerPort {
    $free = $null
    foreach ($port in 8765..8774) {
        $probe = [Net.Sockets.Socket]::new('InterNetwork', 'Stream', 'Tcp')
        try {
            $probe.ExclusiveAddressUse = $true
            $probe.Bind([Net.IPEndPoint]::new([Net.IPAddress]::Loopback, $port))
            if ($null -eq $free) { $free = $port }
            continue
        } catch [Net.Sockets.SocketException] {
            # Occupied or reserved by Windows. Only reuse a verified instance below.
        } finally { $probe.Dispose() }
        # Another application or a different DH-Tracker installation can use the same port.
        $url = "http://127.0.0.1:$port"
        try {
            $req = [Net.HttpWebRequest]::Create("$url/api/instance")
            $req.Proxy = $null
            $req.AllowAutoRedirect = $false
            $req.Timeout = $req.ReadWriteTimeout = 800
            $res = $req.GetResponse()
            try {
                if ($res.Headers['Server'] -like 'DH-Tracker/*' -and $res.ContentLength -gt 0 -and $res.ContentLength -le 4096) {
                    $reader = [IO.StreamReader]::new($res.GetResponseStream())
                    try { $instance = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
                    if ($instance.install_dir -eq $root) { return @{Port=$port; Running=$true} }
                }
            } finally { $res.Dispose() }
        } catch [Net.WebException] {
            if ($_.Exception.Response) { $_.Exception.Response.Dispose() }
        } catch { }
    }
    if ($null -eq $free) { throw 'No Explorer port is available between 8765 and 8774.' }
    return @{Port=$free; Running=$false}
}

function Find-Python {
    $envName = if ($env:DHPSF_ENV) { $env:DHPSF_ENV } else { 'dh-tracker' }
    $saved = Join-Path $root '.dhtracker-python'
    $candidates = @(
        if (Test-Path -LiteralPath $saved -PathType Leaf) {
            $p = [IO.File]::ReadAllText($saved).Trim()
            if ($p -and (-not $env:DHPSF_ENV -or (Split-Path (Split-Path $p) -Leaf) -eq $envName)) { $p }
        }
        if ($env:CONDA_PREFIX -and $env:CONDA_DEFAULT_ENV -eq $envName) { Join-Path $env:CONDA_PREFIX 'python.exe' }
        $list = Join-Path $env:USERPROFILE '.conda\environments.txt'
        if (Test-Path -LiteralPath $list) {
            foreach ($dir in Get-Content -LiteralPath $list -Encoding UTF8) {
                if ($dir -and (Split-Path $dir -Leaf) -eq $envName) { Join-Path $dir 'python.exe' }
            }
        }
        foreach ($base in $env:USERPROFILE, $env:LOCALAPPDATA, $env:ProgramData) {
            if ($base) {
                foreach ($dist in 'miniconda3','anaconda3') { Join-Path $base "$dist\envs\$envName\python.exe" }
            }
        }
        Join-Path $env:USERPROFILE ".conda\envs\$envName\python.exe"
        if (-not $env:DHPSF_ENV) {
            Get-Command python.exe -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }
        }
    )
    foreach ($p in ($candidates | Select-Object -Unique)) {
        if ((Test-Path -LiteralPath $p -PathType Leaf) -and $p -notlike '*\Microsoft\WindowsApps\python.exe') {
            try { & $p -c 'import numpy, scipy, tifffile, networkx, torch, PIL, matplotlib, filelock' *> $null }
            catch { continue }
            if ($LASTEXITCODE -eq 0) { return $p }
        }
    }
    throw "Could not find a working Python for $envName. Run 'Setup DH-Tracker.bat' in $root."
}

$endpoint = Find-ExplorerPort
$url = "http://127.0.0.1:$($endpoint.Port)"
if ($endpoint.Running) {
    Write-Host "Opening the running DH-Tracker Explorer at $url"
    Start-Process $url
    exit 0
}

$installer = Join-Path $root 'install.ps1'
$versionFile = Join-Path $root 'version.txt'
$pending = Test-Path -LiteralPath (Join-Path $root '.dhtracker-setup-pending')
if (-not $SkipUpdate -and (Test-Path -LiteralPath $installer) -and ($pending -or (Test-Path -LiteralPath $versionFile))) {
    $update = $pending
    if ($pending) {
        Write-Host 'Completing the previous DH-Tracker installation.'
    } else {
        $current = [IO.File]::ReadAllText($versionFile).Trim()
        try {
            $latest = (Invoke-RestMethod -UseBasicParsing -TimeoutSec 5 -Headers @{Accept='application/vnd.github.sha'} -Uri 'https://api.github.com/repos/WeissLab/DH-Tracker/commits/main').Trim()
        } catch { $latest = $null }
        if ($latest -match '^[0-9a-f]{40}$' -and $latest -ne $current) {
            choice.exe /C YN /T 20 /D N /M 'Update DH-Tracker now? Your results, calibrations and settings are kept'
            $update = $LASTEXITCODE -eq 1
        }
    }
    if ($update) {
        & $installer -Target $root -Update
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & (Join-Path $root 'start.ps1') -SkipUpdate
        exit $LASTEXITCODE
    }
}

$python = Find-Python
Write-Host "Starting DH-Tracker with $python"
Write-Host 'Keep this window open while using the Explorer.'
Write-Host 'An analysis already running will continue if you close this window.'
# Two double-clicks can select the same free port before either Python server starts.
foreach ($attempt in 1..2) {
    & $python (Join-Path $root 'DHPSF_pipeline\explorer\app.py') --port $endpoint.Port --open-browser
    if ($LASTEXITCODE -ne 98 -or $attempt -eq 2) { exit $LASTEXITCODE }
    $endpoint = Find-ExplorerPort
    if ($endpoint.Running) {
        Start-Process "http://127.0.0.1:$($endpoint.Port)"
        exit 0
    }
}
