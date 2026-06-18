# CFD Engine

Finite-difference CFD playground for 1D and 2D equations with a PyQt GUI, analysis utilities, and optional acceleration paths.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .[dev]
```

For CPU acceleration:

```powershell
python -m pip install -e .[dev,accel]
```

For CUDA experiments, install the GPU extra only on a compatible CUDA 12 environment:

```powershell
python -m pip install -e .[dev,gpu]
```

## Run

```powershell
python -m gui.app
```

## Test

```powershell
python -m pytest
```
