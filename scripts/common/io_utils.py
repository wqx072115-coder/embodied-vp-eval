"""Shared path, configuration, JSON/JSONL I/O, and seeding utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


def get_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_env() -> None:
    """Load .env from repo root if python-dotenv is installed."""
    if load_dotenv is not None:
        env_path = get_repo_root() / ".env"
        if env_path.exists():
            load_dotenv(env_path, override=False)


def get_data_dir() -> Path:
    """Resolve PROJ_DATA_DIR (relative paths are resolved against repo root)."""
    load_env()
    raw = os.environ.get("PROJ_DATA_DIR", "./data")
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (get_repo_root() / p).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_data_path(rel_path: str) -> Path:
    """Resolve a path relative to PROJ_DATA_DIR."""
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return get_data_dir() / p


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML evaluation config."""
    path = Path(config_path) if config_path else get_repo_root() / "configs" / "eval_config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across stdlib, numpy, and torch (if installed)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path | str, data: Any, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path | str, record: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_samples(manifest_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load the frozen sample manifest from configs/samples.json."""
    path = Path(manifest_path) if manifest_path else get_repo_root() / "configs" / "samples.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Sample manifest not found at {path}. "
            "Run `python scripts/data/download_erqa.py` first."
        )
    return read_json(path)


def save_jsonl(path: Path | str, records: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
