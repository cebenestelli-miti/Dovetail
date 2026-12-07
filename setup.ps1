# Sets up Dovetail. Install.bat runs this in Lite mode; the local AI models can be
# added later from Settings. Power users: .\setup.ps1 -Mode full (or auto).
param([ValidateSet("auto","lite","full")][string]$Mode = "lite")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }
function HasWinget { [bool](Get-Command winget -ErrorAction SilentlyContinue) }
function AddPath($p) { if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) { $env:PATH = "$p;$env:PATH" } }

# Python 3.12
Step "Python"
AddPath "$env:LOCALAPPDATA\Programs\Python\Launcher"
$hasPy = $false
if (Get-Command py -ErrorAction SilentlyContinue) { & py -3.12 --version *> $null; $hasPy = ($LASTEXITCODE -eq 0) }
if (-not $hasPy) {
    if (-not (HasWinget)) { Write-Host "Install Python 3.12 from python.org, then run Install.bat again."; exit 1 }
    Write-Host "Installing Python 3.12..."
    & winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
    AddPath "$env:LOCALAPPDATA\Programs\Python\Launcher"
    & py -3.12 --version *> $null
    if ($LASTEXITCODE) { Write-Host "Python installed. Close this window and run Install.bat again."; exit 1 }
}
& py -3.12 --version

# FFmpeg
Step "FFmpeg"
AddPath "$env:LOCALAPPDATA\Microsoft\WinGet\Links"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    if (-not (HasWinget)) { Write-Host "Install FFmpeg (gyan.dev), add it to PATH, then run Install.bat again."; exit 1 }
    Write-Host "Installing FFmpeg..."
    & winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
    AddPath "$env:LOCALAPPDATA\Microsoft\WinGet\Links"
}
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { Write-Host "FFmpeg found." }
else { Write-Host "FFmpeg installed; it will be found once you reopen Dovetail." }

# Dovetail itself
if ($Mode -eq "auto") {
    $Mode = "lite"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi -L *> $null
        if ($LASTEXITCODE -eq 0) { $Mode = "full" }
    }
}
Step "Dovetail ($Mode)"
$envDir = if ($Mode -eq "lite") { ".venv-lite" } else { ".venv" }
if (!(Test-Path "$envDir/Scripts/python.exe")) { & py -3.12 -m venv $envDir; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
$vpy = Join-Path $PSScriptRoot "$envDir/Scripts/python.exe"
& $vpy -m pip install --upgrade pip --progress-bar off -q
if ($Mode -eq "full") {
    & $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $vpy -m pip install -r "requirements-$Mode.txt" --progress-bar off
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ($Mode -eq "full") { & $vpy -m footage_tool models --fetch }
New-Item -ItemType Directory -Force -Path footage,projects | Out-Null

# Desktop shortcut
try {
    $ws = New-Object -ComObject WScript.Shell
    $lnk = $ws.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "Dovetail.lnk"))
    $lnk.TargetPath = Join-Path $PSScriptRoot "Dovetail.bat"
    $lnk.WorkingDirectory = $PSScriptRoot
    $lnk.IconLocation = (Join-Path $PSScriptRoot "footage_tool\assets\dovetail.ico") + ",0"
    $lnk.Description = "Dovetail - AI-assisted footage editing"
    $lnk.Save()
    Write-Host "Added a Dovetail shortcut to your desktop."
} catch { }

Step "Check"
$env:FOOTAGE_TOOL_ENGINE = $Mode
& $vpy -m footage_tool check
Write-Host ""
Write-Host "Installed. Open Dovetail from the desktop shortcut, then paste your Gemini key in Settings." -ForegroundColor Green
if ($Mode -eq "lite") { Write-Host "Have an NVIDIA card? Settings > Local AI models adds the optional on-computer models." }
