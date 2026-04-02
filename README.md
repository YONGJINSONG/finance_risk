# Finance Risk EWS MVP

This repository packages the existing SRR, PMC, and realtime EWS prototype into a local MVP with:

- artifact paths under `artifacts/`
- a FastAPI backend
- a React frontend that polls backend APIs
- reproducible quick-training flows for smoke tests and demos

## Project layout

- `pmc_crisis_training.py`: PMC training entrypoint
- `srr_gnn_training.py`: SRR GNN training entrypoint
- `realtime_pipeline.py`: standalone realtime pipeline demo
- `backend/app/main.py`: FastAPI service
- `frontend/`: Vite + React dashboard
- `artifacts/models`: saved model checkpoints
- `artifacts/logs`: runtime CSV logs
- `artifacts/plots`: generated evaluation plots

The original `ews_dashboard.jsx` and `systemic_risk_ews.jsx` remain in the repo as design/prototype references.

## Install

### Python

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Frontend

```powershell
cd frontend
npm install
cd ..
```

## Environment

Copy `.env.example` to `.env` and update any overrides you need.

- `EWS_DEFAULT_MODE=synthetic|live`
- `FRED_API_KEY=` for live macro data
- `PIPELINE_INTERVAL_SEC=4`
- `FRONTEND_POLL_INTERVAL_MS=4000`

If the live dependencies or FRED key are missing, the backend safely falls back to synthetic mode.

## Quick demo flow

### 1. Train PMC

```powershell
python pmc_crisis_training.py --quick
```

Artifacts:

- `artifacts/models/pmc_model.joblib`
- `artifacts/plots/pmc_evaluation.png`
- `artifacts/plots/pmc_backtest.png`

### 2. Train SRR

```powershell
python srr_gnn_training.py --quick
```

Artifacts:

- `artifacts/models/srr_model_final.pt`
- `artifacts/models/srr_best.pt`
- `artifacts/plots/srr_results.png`

### 3. Run backend

```powershell
python -m uvicorn backend.app.main:app --reload
```

or

```powershell
.\start_backend.ps1
```

### 4. Run frontend

```powershell
cd frontend
npm run dev
```

or

```powershell
.\start_frontend.ps1
```

### 5. One-command local start

```powershell
.\start_mvp.ps1
```

This opens separate PowerShell windows for backend and frontend.

## Backend API

- `GET /api/health`
- `GET /api/pipeline/status`
- `POST /api/pipeline/start`
- `POST /api/pipeline/stop`
- `GET /api/ews/latest`
- `GET /api/ews/history?limit=60`
- `POST /api/train/pmc`
- `POST /api/train/srr`

`RiskSnapshot` payload fields:

- `tick`
- `timestamp`
- `mode`
- `combined`
- `srr_prob`
- `pmc_prob`
- `fragility`
- `level`
- `macro`
- `top_features`
- `top_nodes`

## Standalone realtime pipeline

```powershell
python realtime_pipeline.py --ticks 10 --interval 1
```

or

```powershell
python realtime_pipeline.py --live --fred_key YOUR_FRED_API_KEY --ticks 10 --interval 5
```

Artifacts:

- `artifacts/logs/ews_log.csv`
- `artifacts/plots/realtime_history.png`

## Acceptance checklist

- Python scripts compile with `python -m py_compile`
- quick PMC training produces a model and evaluation plots
- quick SRR training produces checkpoints and plots
- backend serves polling APIs and reuses saved artifacts after restart
- frontend shows latest risk, history, feature signals, top nodes, and alerts
