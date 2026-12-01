# Create or check DH-Tracker's named environment and save the verified interpreter.
$ErrorActionPreference = 'Stop'
$envName = if ($env:DHPSF_ENV) { $env:DHPSF_ENV } else { 'dh-tracker' }
$pipeline = Join-Path $PSScriptRoot 'DHPSF_pipeline'
$log = Join-Path $PSScriptRoot 'setup_log.txt'
$utf8 = [Text.UTF8Encoding]::new($false)

function Invoke-Logged($exe, [string[]]$arguments) {
    # Windows PowerShell represents a native program's stderr as ErrorRecord objects.
    $ErrorActionPreference = 'Continue'
    & $exe @arguments 2>&1 | Out-File -LiteralPath $log -Append -Encoding utf8
    return $LASTEXITCODE
}

function Find-EnvironmentPython {
    # A console code page can turn a valid Unicode interpreter path into question marks.
    $probe = [IO.Path]::GetTempFileName()
    try {
        $script = "import os,sys; from pathlib import Path; p=Path(sys.prefix); sys.exit(1) if p.resolve()!=Path(os.environ['CONDA_PREFIX']).resolve() else Path(sys.argv[1]).write_text(sys.executable, encoding='utf-8')"
        if ((Invoke-Logged $conda @('run', '-n', $envName, 'python', '-c', $script, $probe)) -ne 0) { return }
        $path = [IO.File]::ReadAllText($probe)
        if ($path -and [IO.File]::Exists($path)) { return $path }
    } finally { [IO.File]::Delete($probe) }
}

try {
    Write-Host "Checking the Python environment '$envName'. Setup log: $log"
    Set-Content -LiteralPath $log -Encoding UTF8 -Value "DH-Tracker setup $(Get-Date)"
    $conda = & (Join-Path $PSScriptRoot 'conda.ps1')
    if (-not $conda) { throw 'Could not find Conda. Install Miniconda and run Setup again.' }
    Add-Content -LiteralPath $log -Encoding UTF8 -Value "Conda: $conda"
    $python = Find-EnvironmentPython
    if (-not $python) {
        # A failed probe alone does not mean the environment is absent. With -y, Conda
        # can replace a broken environment. Check the structured inventory before creating.
        $inventory = & $conda env list --json
        if ($LASTEXITCODE -ne 0) { throw 'Could not list the existing Conda environments.' }
        $info = ($inventory -join [Environment]::NewLine) | ConvertFrom-Json
        if ($info.envs -isnot [array]) { throw 'Conda returned an incomplete environment list.' }
        $existing = $info.envs | Where-Object { [IO.Path]::GetFileName($_.TrimEnd('\', '/')) -eq $envName }
        if ($existing -or $envName -eq 'base' -or $envName -eq 'root') {
            throw "Environment '$envName' exists but its Python could not start. Check it in an Anaconda Prompt."
        }
        Write-Host "Creating environment '$envName' with Python 3.11..."
        # Accept Conda's default for the package transaction. If another setup created
        # the environment meanwhile, the default for removing an existing one is No.
        $env:CONDA_ALWAYS_YES = 'false'
        $ErrorActionPreference = 'Continue'
        '' | & $conda create -n $envName -c conda-forge --override-channels python=3.11 pip 2>&1 |
            Out-File -LiteralPath $log -Append -Encoding utf8
        $createCode = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($createCode -ne 0) {
            throw 'Could not create the environment.'
        }
        $python = Find-EnvironmentPython
        if (-not $python) { throw 'Could not locate Python in the new environment.' }
    }
    Write-Host "Installing the packages in $python (about 1 GB on the first run)..."
    $requirements = Join-Path $pipeline 'requirements.txt'
    if ((Invoke-Logged $python @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $requirements,
                                 '--extra-index-url', 'https://download.pytorch.org/whl/cpu')) -ne 0) {
        throw 'Installing the packages failed.'
    }
    Write-Host 'Running the DH-Tracker tests...'
    Push-Location -LiteralPath $pipeline
    try {
        if ((Invoke-Logged $python @('-W', 'ignore', '-m', 'unittest', 'test_pipeline', 'test_track_analysis',
                                     'test_result_migration', 'explorer.test_explorer')) -ne 0) {
            throw 'Some tests failed.'
        }
    } finally { Pop-Location }
    Write-Host 'Choose your movies and results folders when prompted.'
    & $python (Join-Path $pipeline 'user_settings.py') --choose
    if ($LASTEXITCODE -ne 0) { throw 'Could not finish choosing the folders.' }
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot '.dhtracker-python'), $python, $utf8)
    Add-Content -LiteralPath $log -Encoding UTF8 -Value 'Setup finished OK'
    Write-Host 'Ready. Double-click "Start DH-Tracker.bat" to use the program.'
    exit 0
} catch {
    Write-Host "$($_.Exception.Message) See $log" -ForegroundColor Red
    exit 1
}
