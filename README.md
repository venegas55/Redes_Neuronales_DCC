# Red_Neur — PhD Neural Networks Coursework

Repository containing three Neural Networks assignments, configured to run from a single shared **Python 3.12** virtual environment on **Windows, Linux, and macOS**.

## Repository Structure

- `A1_AnalisisReglasDeAprendizaje/` — Hebbian & Delta learning rules on character bitmap datasets (`TRAIN.dat`, `TEST.dat`), plus LaTeX report (`reporte_latex/Venegas_Juan-T1.pdf`).
- `A2_LabDataMining/` — MLP regression and classification notebooks (`Caso1_PrediccionEnergia_MLP.ipynb`, `Caso2_PrediccionFallos_MLP.ipynb`).
- `A3_AplicacionCNNVisionPorComputadora/` — Local FaceNet + Haar/KCF webcam face recognition GUI (`app.py`), exploratory notebook (`testing.ipynb`), and Springer report (`docs/springer_report/main.pdf`).

---

## Quick Setup (Any OS)

### Option 1: Using the Setup Script (Recommended)

**Linux / macOS:**
```bash
chmod +x setup.sh
./setup.sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Both scripts automatically use [`uv`](https://docs.astral.sh/uv/) if installed (which downloads Python 3.12 automatically if missing), or fall back to your system's Python 3.12 + `venv`.

### Option 2: Manual `uv` or `venv` Setup

With [`uv`](https://docs.astral.sh/uv/):
```bash
uv sync
```

Or with standard Python 3.12:
```bash
# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note for Linux (`A3` Tkinter GUI):** If `python -c "import tkinter"` fails on Linux, install the OS package:
> - Ubuntu/Debian: `sudo apt install python3-tk`
> - Fedora: `sudo dnf install python3-tkinter`

---

## Running in VS Code

1. Open the **root repository folder** (`Red_Neur`) in VS Code.
2. When opening any `.py` file or `.ipynb` notebook, select the **`.venv`** Python interpreter / Jupyter kernel (`Red_Neur (Python 3.12)`).

---

## Running Each Assignment

### A1 — Hebb & Delta Rules (Pure Python stdlib)
```bash
python A1_AnalisisReglasDeAprendizaje/red_hebb_delta.py
python A1_AnalisisReglasDeAprendizaje/red_neur_jc.py
```

### A2 — MLP Data Mining Notebooks
Open and run all cells in:
- `A2_LabDataMining/Caso1_PrediccionEnergia_MLP.ipynb`
- `A2_LabDataMining/Caso2_PrediccionFallos_MLP.ipynb`

> **Note:** Both notebooks download their CSV datasets directly from GitHub (`raw.githubusercontent.com`), so an internet connection is required when running them.

### A3 — CNN Face Recognition App & Notebook
Run the live webcam GUI from inside `A3_AplicacionCNNVisionPorComputadora`:
```bash
cd A3_AplicacionCNNVisionPorComputadora
python app.py
```
- **First run:** `keras-facenet` downloads pretrained weights automatically (internet required on first launch).
- **Testing notebook (`testing.ipynb`):** Expects enrolled embeddings in `A3_AplicacionCNNVisionPorComputadora/data/embeddings_rgb_v2.npz` (created after enrolling at least 2 people in `app.py`) and an optional test image in `data/`.
