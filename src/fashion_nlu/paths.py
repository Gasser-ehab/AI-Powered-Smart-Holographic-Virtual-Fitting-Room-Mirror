"""Canonical project paths, so scripts work regardless of the current working directory."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_ONTOLOGY_PATH: Path = CONFIG_DIR / "ontology.yaml"
