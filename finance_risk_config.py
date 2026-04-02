from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"


def _load_env_file() -> None:
    if not ENV_FILE.exists():
        return

    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def normalize_mode(value: str | None, default: str = "synthetic") -> str:
    mode = (value or default).strip().lower()
    if mode not in {"synthetic", "live"}:
        return default
    return mode


_load_env_file()

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
LOGS_DIR = ARTIFACTS_DIR / "logs"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

for directory in (ARTIFACTS_DIR, MODELS_DIR, LOGS_DIR, PLOTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


FRED_API_KEY = env_str("FRED_API_KEY")
DEFAULT_MODE = normalize_mode(env_str("EWS_DEFAULT_MODE", "synthetic"))
API_HOST = env_str("API_HOST", "127.0.0.1")
API_PORT = env_int("API_PORT", 8000)
FRONTEND_POLL_INTERVAL_MS = env_int("FRONTEND_POLL_INTERVAL_MS", 4000)
PIPELINE_INTERVAL_SEC = env_float("PIPELINE_INTERVAL_SEC", 4.0)


def model_path(name: str) -> Path:
    return MODELS_DIR / name


def plot_path(name: str) -> Path:
    return PLOTS_DIR / name


def log_path(name: str) -> Path:
    return LOGS_DIR / name
