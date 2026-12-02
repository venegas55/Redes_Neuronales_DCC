$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

Write-Host "=== Red_Neur Environment Setup (Windows) ==="

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    Write-Host "Found 'uv'. Syncing Python 3.12 virtual environment into .venv..."
    uv venv --python 3.12 --clear .venv
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
} else {
    $pythonCmd = $null

    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            & py -3.12 -c "import sys; sys.exit(0)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $pythonCmd = @("py", "-3.12")
            }
        } catch {}
    }

    if (-not $pythonCmd) {
        foreach ($candidate in @("python3.12", "python")) {
            if (Get-Command $candidate -ErrorAction SilentlyContinue) {
                & $candidate -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)" 2>$null
                if ($LASTEXITCODE -eq 0) {
                    $pythonCmd = @($candidate)
                    break
                }
            }
        }
    }

    if (-not $pythonCmd) {
        Write-Error "Python 3.12 was not found. Install Python 3.12 from python.org (check 'Add Python to PATH') or install 'uv' (https://docs.astral.sh/uv/)."
        exit 1
    }

    $exe = $pythonCmd[0]
    $argsPrefix = if ($pythonCmd.Length -gt 1) { $pythonCmd[1..($pythonCmd.Length - 1)] } else { @() }

    Write-Host "Creating .venv with Python 3.12..."
    & $exe @argsPrefix -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}

Write-Host "Registering Jupyter kernel 'Red_Neur (Python 3.12)'..."
& .\.venv\Scripts\python.exe -m ipykernel install --user --name red-neur --display-name "Red_Neur (Python 3.12)"

& .\.venv\Scripts\python.exe -c "import tkinter" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Tkinter is missing (needed only for A3 GUI app.py). Re-run the Python 3.12 installer with 'tcl/tk and IDLE' enabled."
}

Write-Host ""
Write-Host "Done! Next steps:"
Write-Host "  - Open this folder in VS Code and select the '.venv' interpreter/kernel."
Write-Host "  - Or activate manually: .\.venv\Scripts\Activate.ps1"
