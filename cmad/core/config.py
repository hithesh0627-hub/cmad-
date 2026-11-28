"""Configuration dataclasses and loader for CMAD."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


def _safe_init(cls, data: Dict[str, Any]):
    """Instantiate a dataclass, silently dropping keys it does not declare."""
    allowed = {f.name for f in dataclasses.fields(cls)}
    filtered = {k: v for k, v in data.items() if k in allowed}
    return cls(**filtered)


@dataclass
class DatasetConfig:
    data_root: str = "data"
    full_shape_train_path: str = "data/full-shape/full_shape_train_data.pkl"
    full_shape_val_path: str = "data/full-shape/full_shape_val_data.pkl"
    partial_train_path: str = "data/partial/partial_train_data.pkl"
    partial_val_path: str = "data/partial/partial_val_data.pkl"
    rotate_val_path: str = "data/rotate_val_data.pkl"
    num_points: int = 2048
    image_height: int = 224
    image_width: int = 224
    num_views: int = 4
    num_classes: int = 18
    num_semantic_categories: int = 23


@dataclass
class HardwareConfig:
    device: str = "auto"  # 'auto', 'mps', 'cpu', 'cuda'
    num_workers: int = 2
    pin_memory: bool = False
    use_mixed_precision: bool = False  # Keep false on MPS: float16 → NaN on distance matrices
    max_memory_gb: float = 12.0


@dataclass
class ModelConfig:
    teacher_name: str = "pointnet2_ssg"
    in_channels: int = 3
    num_classes: int = 18
    feature_dim: int = 128
    dropout: float = 0.5
    # Student fields (optional, used by student configs)
    student_name: str = "cmad_student"
    num_affordances: int = 18
    num_semantic_classes: int = 23
    image_size: int = 224
    base_channels: int = 32
    query_dim: int = 128
    global_dim: int = 1024


@dataclass
class LossConfig:
    # Teacher loss
    loss_type: str = "mse"
    affordance_weight: float = 1.0
    # Student distillation loss weights
    lambda_affordance: float = 1.0
    lambda_spatial: float = 0.5
    lambda_global: float = 0.5
    temperature: float = 2.0


@dataclass
class TrainingConfig:
    batch_size: int = 16
    eval_batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine"
    min_lr: float = 1e-5
    warmup_epochs: int = 5
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    save_interval_epochs: int = 5
    early_stopping_patience: int = 10
    resume_checkpoint: Optional[str] = None


@dataclass
class CMADConfig:
    experiment_name: str = "cmad_baseline"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CMADConfig":
        return cls(
            experiment_name=data.get("experiment_name", "cmad_baseline"),
            dataset=_safe_init(DatasetConfig, data.get("dataset", {})),
            hardware=_safe_init(HardwareConfig, data.get("hardware", {})),
            model=_safe_init(ModelConfig, data.get("model", {})),
            loss=_safe_init(LossConfig, data.get("loss", {})),
            training=_safe_init(TrainingConfig, data.get("training", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CMADConfig":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "dataset": self.dataset.__dict__,
            "hardware": self.hardware.__dict__,
            "model": self.model.__dict__,
            "loss": self.loss.__dict__,
            "training": self.training.__dict__,
        }

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)


# ── Free-function alias used by training scripts ──────────────────────────────
def load_config(path: str | Path) -> "CMADConfig":
    """Load a YAML config file and return a CMADConfig instance."""
    return CMADConfig.from_yaml(path)

