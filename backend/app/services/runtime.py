from __future__ import annotations

import json
import threading
from datetime import datetime
from typing import Any

import pandas as pd

from finance_risk_config import (
    DEFAULT_MODE,
    FRED_API_KEY,
    PIPELINE_INTERVAL_SEC,
    log_path,
    model_path,
)

from ..schemas import AlertItem, PipelineStatus, RiskSnapshot


LEVELS = ("NORMAL", "CAUTION", "WARNING", "CRISIS")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _normalize_level(value: str) -> str:
    text = (value or "").upper()
    for level in LEVELS:
        if level in text:
            return level
    return "NORMAL"


def _load_realtime_components():
    from realtime_pipeline import DataFetcher, RealtimeEWS, TICKERS, load_pmc, load_srr

    return DataFetcher, RealtimeEWS, TICKERS, load_pmc, load_srr


def _row_to_snapshot(row: dict[str, Any]) -> RiskSnapshot:
    macro = json.loads(row.get("macro_json", "{}") or "{}")
    top_features = json.loads(row.get("top_features_json", "[]") or "[]")
    top_nodes = json.loads(row.get("top_nodes_json", "[]") or "[]")
    return RiskSnapshot(
        tick=int(row.get("tick", 0)),
        timestamp=str(row.get("timestamp", "")),
        mode=str(row.get("mode", DEFAULT_MODE)),
        combined=float(row.get("combined", 0.0)),
        srr_prob=float(row.get("srr_prob", 0.0)),
        pmc_prob=float(row.get("pmc_prob", 0.0)),
        fragility=float(row.get("fragility", 0.0)),
        level=str(row.get("level", "NORMAL")),
        macro=macro,
        top_features=top_features,
        top_nodes=top_nodes,
    )


class PipelineRuntimeService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._history: list[RiskSnapshot] = []
        self._alerts: list[AlertItem] = []
        self._requested_mode = DEFAULT_MODE
        self._effective_mode = DEFAULT_MODE
        self._interval_sec = PIPELINE_INTERVAL_SEC
        self._last_error: str | None = None
        self._ews: Any | None = None
        self._load_history()

    def _load_history(self) -> None:
        path = log_path("ews_log.csv")
        if not path.exists():
            return
        try:
            rows = pd.read_csv(path).fillna("")
        except Exception:
            return
        self._history = [_row_to_snapshot(row) for row in rows.to_dict(orient="records")]

    def _append_alert(self, level: str, message: str) -> None:
        alert = AlertItem(timestamp=_now(), level=level, message=message)
        self._alerts = [alert, *self._alerts[:24]]

    def _serialize_history(self) -> list[dict[str, Any]]:
        return [
            {
                "tick": snapshot.tick,
                "timestamp": snapshot.timestamp,
                "mode": snapshot.mode,
                "combined": snapshot.combined,
                "srr_prob": snapshot.srr_prob,
                "pmc_prob": snapshot.pmc_prob,
                "fragility": snapshot.fragility,
                "level": snapshot.level,
                "macro_json": json.dumps(snapshot.macro.model_dump()),
                "top_features_json": json.dumps(
                    [item.model_dump() for item in snapshot.top_features]
                ),
                "top_nodes_json": json.dumps([item.model_dump() for item in snapshot.top_nodes]),
            }
            for snapshot in self._history
        ]

    def _persist_history(self) -> None:
        pd.DataFrame(self._serialize_history()).to_csv(log_path("ews_log.csv"), index=False)

    def _build_snapshot(self, result: dict[str, Any], mode: str) -> RiskSnapshot:
        _, _, tickers, _, _ = _load_realtime_components()
        top_features = [
            {"feature": name, "score": float(score)}
            for name, score in result.get("top3_signals", [])
        ]
        top_nodes = [
            {"ticker": ticker, "sector": tickers.get(ticker, "UNKNOWN"), "score": float(score)}
            for ticker, score in result.get("top3_nodes", [])
        ]
        return RiskSnapshot(
            tick=int(result.get("tick", 0)),
            timestamp=str(result.get("timestamp", _now())),
            mode=mode,
            combined=float(result.get("combined", 0.0)),
            srr_prob=float(result.get("srr_prob", 0.0)),
            pmc_prob=float(result.get("pmc_prob", 0.0)),
            fragility=float(result.get("fragility", 0.0)),
            level=_normalize_level(result.get("level", "")),
            macro=result.get("macro", {}),
            top_features=top_features,
            top_nodes=top_nodes,
        )

    def _run_loop(self, mode: str) -> None:
        assert self._ews is not None
        tick = len(self._history)
        while not self._stop_event.is_set():
            try:
                tick += 1
                snapshot = self._build_snapshot(self._ews.tick(tick_id=tick), mode=mode)
                with self._lock:
                    self._history.append(snapshot)
                    self._persist_history()
                if snapshot.level in {"WARNING", "CRISIS"}:
                    self._append_alert(
                        snapshot.level,
                        f"Combined risk moved to {snapshot.level} ({snapshot.combined:.3f}).",
                    )
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                self._append_alert("ERROR", f"Pipeline loop failed: {exc}")
                break
            if self._stop_event.wait(self._interval_sec):
                break
        with self._lock:
            self._thread = None
            self._ews = None

    def _create_runtime(self, requested_mode: str) -> tuple[Any, str]:
        DataFetcher, RealtimeEWS, _, load_pmc, load_srr = _load_realtime_components()
        srr = load_srr(str(model_path("srr_model_final.pt")))
        pmc = load_pmc(str(model_path("pmc_model.joblib")))
        fetcher = DataFetcher(live=requested_mode == "live", fred_key=FRED_API_KEY)
        effective_mode = "live" if fetcher.live else "synthetic"
        ews = RealtimeEWS(
            srr_model=srr,
            pmc_model=pmc,
            fetcher=fetcher,
            srr_weight=0.5,
            pmc_weight=0.5,
        )
        return ews, effective_mode

    def start(self, mode: str, interval_sec: float) -> PipelineStatus:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self.status()
            self._requested_mode = mode
            self._interval_sec = interval_sec
            self._last_error = None
            self._stop_event = threading.Event()
            try:
                self._ews, self._effective_mode = self._create_runtime(mode)
            except Exception as exc:
                self._last_error = str(exc)
                self._append_alert("ERROR", f"Pipeline start failed: {exc}")
                return self.status()
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(self._effective_mode,),
                daemon=True,
                name="finance-risk-pipeline",
            )
            self._thread.start()
        self._append_alert("INFO", f"Pipeline started in {self._effective_mode} mode.")
        return self.status()

    def stop(self) -> PipelineStatus:
        with self._lock:
            thread = self._thread
            self._stop_event.set()
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        self._append_alert("INFO", "Pipeline stopped.")
        return self.status()

    def latest(self) -> RiskSnapshot | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def history(self, limit: int = 60) -> list[RiskSnapshot]:
        with self._lock:
            return self._history[-limit:]

    def status(self) -> PipelineStatus:
        with self._lock:
            running = bool(self._thread and self._thread.is_alive())
            latest = self._history[-1] if self._history else None
            return PipelineStatus(
                running=running,
                requested_mode=self._requested_mode,
                effective_mode=self._effective_mode,
                interval_sec=self._interval_sec,
                tick_count=len(self._history),
                latest_timestamp=latest.timestamp if latest else None,
                last_error=self._last_error,
                alerts=self._alerts,
            )
