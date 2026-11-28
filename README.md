# Cross-Modal Affordance Distillation (CMAD)

> **Transferring 3D Spatial Knowledge to Lightweight Vision-Language Agents**

This repository implements the research infrastructure and cross-modal distillation framework for transferring 3D geometric affordance priors from 3D shape teachers to lightweight multimodal vision-language agents.

---

## 1. System Requirements & Environment

- **OS**: macOS Apple Silicon (M-series, e.g., M1/M2/M3/M4/M5) or Linux/x86_64
- **RAM**: 16 GB unified memory
- **Python**: 3.11+
- **PyTorch**: 2.1+ with Apple Silicon MPS (Metal Performance Shaders) or CUDA

---

## 2. Quickstart & Installation

### A. Create Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

### B. Verify Environment & MPS Hardware
Run the environment verification suite:
```bash
python scripts/verify_environment.py
```
Expected output:
```text
============================================================
CMAD ENVIRONMENT AND HARDWARE VERIFICATION
============================================================
[1/6] Python Version: 3.11.x [OK]
[2/6] PyTorch Version: 2.15.x (MPS: True)
[3/6] Auto-selected Device: mps
[4/6] Device Memory Info: {'device': 'mps', 'allocated_mb': ...}
[5/6] Verifying Dataset Files... [OK]
[6/6] Verifying Deterministic Seeding... [OK]
============================================================
ALL ENVIRONMENT AND INFRASTRUCTURE CHECKS PASSED!
============================================================
```

---

## 3. Project Architecture

```text
cmad/
├── configs/                   # Centralized YAML configuration files
│   ├── default.yaml           # Full production configuration (MPS auto-detect)
│   └── smoke_test.yaml        # Lightweight test configuration (CPU fallback)
├── cmad/                      # Core package source code
│   ├── common/                # Dataset constants and class mappings
│   │   └── constants.py       # 18 affordance classes, 23 categories
│   ├── core/                  # Reproducible configuration dataclasses
│   │   └── config.py          # CMADConfig, DatasetConfig, ModelConfig, etc.
│   └── utils/                 # ML infrastructure utilities
│       ├── checkpoint.py      # Top-k model checkpointing & best metric tracking
│       ├── device.py          # Device auto-detection (MPS/CUDA/CPU) & seeding
│       ├── logging.py         # Unified structured logging
│       └── tracker.py         # Metrics logging & experiment tracking (JSONL)
├── data/                      # 3D-AffordanceNet dataset (15 GB)
│   ├── full-shape/            # Canonical 3D point clouds (2048 points)
│   ├── partial/               # Multi-view partial point clouds (4 views)
│   └── rotate_val_data.pkl    # SO(3) and Azimuth rotation matrices
├── scripts/                   # Verification and workflow utilities
│   └── verify_environment.py  # Host environment validation
├── tests/                     # Unit test suite
│   ├── test_checkpoint_and_tracker.py
│   ├── test_config.py
│   └── test_device.py
├── pyproject.toml             # Modern package build specification
├── requirements.txt           # Frozen package dependencies
└── README.md
```

---

## 4. Running Infrastructure Unit Tests

Execute the full unit test suite using `pytest`:
```bash
pytest tests/
```
All 12 infrastructure test cases verify:
1. Top-k checkpoint saving, loading, metric tracking, and pruning.
2. Lightweight JSONL experiment tracking and configuration recording.
3. YAML configuration parsing, default values, serialization, and error handling.
4. MPS device auto-detection, explicit CPU fallback, memory reporting, and deterministic seeding.

---

## 5. Apple Silicon Memory Optimization Guidelines

- **Device Handling**: Set `hardware.device: auto` in configs to enable MPS automatically on Apple Silicon.
- **Unified Memory Constraints**: Mixed precision (`use_mixed_precision`) is kept `false` by default on MPS for numerical stability and avoiding gradient issues.
- **Worker Configuration**: Recommended `num_workers: 2` to avoid duplicate shared-memory overhead on 16 GB systems.

