"""Experiment tracker for logging training runs, scalar metrics, and configurations."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cmad.tracker")


class ExperimentTracker:
    """Lightweight, standalone JSON/CSV metric tracker without heavy third-party lock-in."""

    def __init__(self, log_dir: str | Path, experiment_name: str = "cmad_run"):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.log_dir / "metrics.jsonl"
        self.summary_file = self.log_dir / "summary.json"
        self.history: List[Dict[str, Any]] = []
        self.start_time = time.time()
        logger.info("Initialized ExperimentTracker at %s", self.log_dir)

    def log_config(self, config: Dict[str, Any]) -> None:
        """Save run configuration for complete reproducibility."""
        cfg_path = self.log_dir / "config.json"
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    def log_metrics(self, epoch: int, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log a set of scalars for an epoch or step."""
        record = {
            "epoch": epoch,
            "step": step,
            "timestamp": time.time(),
            "elapsed_sec": round(time.time() - self.start_time, 2),
            **metrics,
        }
        self.history.append(record)
        with open(self.metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def save_summary(self, summary: Dict[str, Any]) -> None:
        """Save final evaluation summary."""
        with open(self.summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info("Summary recorded at %s", self.summary_file)

