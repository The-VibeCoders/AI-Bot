# Doremon one-line installer (Windows PowerShell)
# Usage:
#   irm https://raw.githubusercontent.com/The-VibeCoders/AI-Bot/main/install.ps1 | iex
param(
  [string]$Dir = "$env:USERPROFILE\.doremon",
  [string]$Preset = "",
  [string]$Modules = "",
  [switch]$Yes
)

$ErrorActionPreference = "Stop"
$RepoUrl = if ($env:DOREMON_REPO_URL) { $env:DOREMON_REPO_URL } else { "https://github.com/The-VibeCoders/AI-Bot.git" }

Write-Host "==> Installing Doremon into $Dir"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  throw "git is required. Install Git for Windows and re-run."
}

if (Test-Path "$Dir\.git") {
  Write-Host "==> Existing installation found, updating..."
  git -C $Dir pull --ff-only
} else {
  git clone --depth 1 $RepoUrl $Dir
}

$VenvPy = Join-Path $Dir ".venv\Scripts\python.exe"
$VenvCli = Join-Path $Dir ".venv\Scripts\doremon.exe"

if (Get-Command uv -ErrorAction SilentlyContinue) {
  Write-Host "==> Using uv"
  if (-not (Test-Path $VenvPy)) {
    uv venv --python 3.13 "$Dir\.venv"
  }
  uv pip install --python $VenvPy -e $Dir
} else {
  Write-Host "==> Using Python venv"
  if (-not (Test-Path $VenvPy)) {
    py -3.13 -m venv "$Dir\.venv" 2>$null
    if (-not (Test-Path $VenvPy)) { python -m venv "$Dir\.venv" }
  }
  & $VenvPy -m pip install --upgrade pip
  & $VenvPy -m pip install -e $Dir
}

$SetupArgs = @("setup", "--dir", $Dir, "--install-deps")
if ($Preset) { $SetupArgs += @("--preset", $Preset) }
if ($Modules) { $SetupArgs += @("--modules", $Modules) }
if ($Yes) { $SetupArgs += "--non-interactive" }

& $VenvCli @SetupArgs

Write-Host ""
Write-Host "Tip: add '$Dir\.venv\Scripts' to your PATH to run 'doremon' from any terminal."
