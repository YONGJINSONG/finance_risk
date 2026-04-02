from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from finance_risk_config import API_HOST, API_PORT, log_path, model_path, plot_path

from .schemas import (
    HealthResponse,
    PipelineControlResponse,
    PipelineStartRequest,
    RiskSnapshot,
    TrainingJobResponse,
    TrainingRequest,
)
from .services.runtime import PipelineRuntimeService
from .services.training import TrainingService


runtime_service = PipelineRuntimeService()
training_service = TrainingService()

app = FastAPI(title="Finance Risk MVP", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        pipeline=runtime_service.status(),
        training_jobs=training_service.list_jobs(),
        artifact_paths={
            "pmc_model": str(model_path("pmc_model.joblib")),
            "srr_model": str(model_path("srr_model_final.pt")),
            "ews_log": str(log_path("ews_log.csv")),
            "plots_dir": str(plot_path("")),
        },
    )


@app.get("/api/pipeline/status", response_model_exclude_none=True)
def pipeline_status():
    return runtime_service.status()


@app.post("/api/pipeline/start", response_model=PipelineControlResponse)
def pipeline_start(request: PipelineStartRequest) -> PipelineControlResponse:
    status = runtime_service.start(mode=request.mode, interval_sec=request.interval_sec)
    return PipelineControlResponse(ok=status.running and status.last_error is None, status=status)


@app.post("/api/pipeline/stop", response_model=PipelineControlResponse)
def pipeline_stop() -> PipelineControlResponse:
    status = runtime_service.stop()
    return PipelineControlResponse(ok=True, status=status)


@app.get("/api/ews/latest", response_model=RiskSnapshot | None)
def latest_snapshot():
    return runtime_service.latest()


@app.get("/api/ews/history", response_model=list[RiskSnapshot])
def history(limit: int = 60):
    return runtime_service.history(limit=limit)


@app.post("/api/train/pmc", response_model=TrainingJobResponse)
def train_pmc(request: TrainingRequest) -> TrainingJobResponse:
    return training_service.submit("pmc", request.quick)


@app.post("/api/train/srr", response_model=TrainingJobResponse)
def train_srr(request: TrainingRequest) -> TrainingJobResponse:
    return training_service.submit("srr", request.quick)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host=API_HOST, port=API_PORT, reload=True)


