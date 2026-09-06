import os
from pathlib import Path


def ensure_ultralytics_config_dir():
    repo_root = Path(__file__).resolve().parents[2]
    config_dir = repo_root / ".ultralytics_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    return config_dir
