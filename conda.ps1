# Find Conda for both a standalone setup and a fresh installation.
if ($env:CONDA_EXE -and [IO.File]::Exists($env:CONDA_EXE)) { return $env:CONDA_EXE }
foreach ($parent in $env:USERPROFILE, $env:LOCALAPPDATA, $env:ProgramData, 'C:\') {
    if (-not $parent) { continue }
    foreach ($name in 'miniconda3', 'anaconda3') {
        $exe = Join-Path $parent "$name\Scripts\conda.exe"
        if ([IO.File]::Exists($exe)) { return $exe }
    }
}
$cmd = Get-Command conda.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cmd) { return $cmd.Source }
$list = Join-Path $env:USERPROFILE '.conda\environments.txt'
if ([IO.File]::Exists($list)) {
    foreach ($dir in [IO.File]::ReadAllLines($list)) {
        if ($dir -and $dir -notmatch '\\envs\\') {
            $exe = Join-Path $dir 'Scripts\conda.exe'
            if ([IO.File]::Exists($exe)) { return $exe }
        }
    }
}
