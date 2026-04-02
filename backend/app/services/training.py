from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

from ..schemas import TrainingJobResponse


class TrainingService:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="training")
        self._lock = threading.Lock()
        self._jobs: dict[str, TrainingJobResponse] = {}

    def _set_job(self, job: TrainingJobResponse) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def list_jobs(self) -> list[TrainingJobResponse]:
        with self._lock:
            return list(self._jobs.values())

    def _run_job(self, job_id: str, job_type: str, quick: bool) -> None:
        self._set_job(
            TrainingJobResponse(
                job_id=job_id,
                job_type=job_type,
                status="running",
                quick=quick,
                detail=f"{job_type.upper()} training is running.",
            )
        )
        try:
            if job_type == "pmc":
                import pmc_crisis_training as training_module
            else:
                import srr_gnn_training as training_module

            result = training_module.run_training(quick=quick)
            artifacts = {key: str(value) for key, value in result.get("artifacts", {}).items()}
            self._set_job(
                TrainingJobResponse(
                    job_id=job_id,
                    job_type=job_type,
                    status="completed",
                    quick=quick,
                    detail=result.get("message"),
                    artifacts=artifacts,
                )
            )
        except Exception as exc:
            self._set_job(
                TrainingJobResponse(
                    job_id=job_id,
                    job_type=job_type,
                    status="failed",
                    quick=quick,
                    detail=str(exc),
                )
            )

    def submit(self, job_type: str, quick: bool) -> TrainingJobResponse:
        job_id = uuid.uuid4().hex[:12]
        pending = TrainingJobResponse(
            job_id=job_id,
            job_type=job_type,
            status="queued",
            quick=quick,
            detail=f"{job_type.upper()} training queued.",
        )
        self._set_job(pending)
        self._executor.submit(self._run_job, job_id, job_type, quick)
        return pending
