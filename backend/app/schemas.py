from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


ModeLiteral = Literal["synthetic", "live"]


class MacroSnapshot(BaseModel):
    vix: float = 0.0
    yield_curve: float = 0.0
    hy_spread: float = 0.0
    stress_idx: float = 0.0


class FeatureSignal(BaseModel):
    feature: str
    score: float


class NodeRisk(BaseModel):
    ticker: str
    sector: str
    score: float


class RiskSnapshot(BaseModel):
    tick: int
    timestamp: str
    mode: ModeLiteral
    combined: float
    srr_prob: float
    pmc_prob: float
    fragility: float
    level: str
    macro: MacroSnapshot
    top_features: list[FeatureSignal] = Field(default_factory=list)
    top_nodes: list[NodeRisk] = Field(default_factory=list)


class AlertItem(BaseModel):
    timestamp: str
    level: str
    message: str


class PipelineStatus(BaseModel):
    running: bool
    requested_mode: ModeLiteral
    effective_mode: ModeLiteral
    interval_sec: float
    tick_count: int
    latest_timestamp: str | None = None
    last_error: str | None = None
    alerts: list[AlertItem] = Field(default_factory=list)


class PipelineStartRequest(BaseModel):
    mode: ModeLiteral = "synthetic"
    interval_sec: float = Field(default=4.0, ge=1.0, le=3600.0)


class PipelineControlResponse(BaseModel):
    ok: bool
    status: PipelineStatus


class TrainingRequest(BaseModel):
    quick: bool = False


class TrainingJobResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    quick: bool
    detail: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    ok: bool = True
    pipeline: PipelineStatus
    training_jobs: list[TrainingJobResponse] = Field(default_factory=list)
    artifact_paths: dict[str, str]
