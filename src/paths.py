# -*- coding: utf-8 -*-
"""
Portable path management for RealTimeTranslator.
Ensures all models, cache, configs, transcripts, and logs reside inside the
application root folder (e.g., D:\\RealTimeTranslator) rather than C: drive.
"""
import os
import sys
from pathlib import Path


def get_app_root() -> Path:
    """Return the root directory where the executable or project resides."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_ROOT: Path = get_app_root()

# When packaged with PyInstaller --onedir, bundled read-only data may live in _internal,
# while user-writable models/config/logs live directly under APP_ROOT.
INTERNAL_DIR: Path = Path(getattr(sys, "_MEIPASS", APP_ROOT))

MODELS_DIR: Path = APP_ROOT / "models"
if not MODELS_DIR.exists() and (INTERNAL_DIR / "models").exists():
    MODELS_DIR = INTERNAL_DIR / "models"

WRITABLE_MODELS_DIR: Path = APP_ROOT / "models"
CONFIG_DIR: Path = APP_ROOT / "config"
LOGS_DIR: Path = APP_ROOT / "logs"
EXPORTS_DIR: Path = APP_ROOT / "exports"
ASSETS_DIR: Path = APP_ROOT / "assets" if (APP_ROOT / "assets").exists() else (INTERNAL_DIR / "assets")


def ensure_runtime_dirs() -> None:
    """Create runtime directories under APP_ROOT and redirect ML caches off C: drive."""
    for folder in (WRITABLE_MODELS_DIR, CONFIG_DIR, LOGS_DIR, EXPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    cache_dir = WRITABLE_MODELS_DIR / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault("MODELSCOPE_CACHE", str(cache_dir / "modelscope"))
    os.environ.setdefault("TORCH_HOME", str(cache_dir / "torch"))


def resolve_model_subdir(name: str) -> Path:
    """Find a model subdirectory in writable APP_ROOT/models first, then bundled _internal/models."""
    candidate_writable = WRITABLE_MODELS_DIR / name
    if candidate_writable.exists():
        return candidate_writable
    candidate_internal = INTERNAL_DIR / "models" / name
    if candidate_internal.exists():
        return candidate_internal
    return candidate_writable
