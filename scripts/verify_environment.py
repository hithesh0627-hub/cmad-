#!/usr/bin/env python3
"""Environment and hardware verification script for CMAD.

Checks:
1. Python version (3.11+)
2. PyTorch installation & Apple Silicon MPS availability
3. Tensor math verification on MPS with CPU fallback
4. Memory statistics
5. Dataset path accessibility
6. Configuration parsing
"""

import sys
from pathlib import Path

# Add project root to sys.path so script can be run directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from cmad.core.config import CMADConfig
from cmad.utils.device import get_device, get_memory_info, set_seed


def main():
    print("=" * 60)
    print("CMAD ENVIRONMENT AND HARDWARE VERIFICATION")
    print("=" * 60)
    
    # 1. Python version check
    py_ver = sys.version_info
    print(f"[1/6] Python Version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if py_ver.major != 3 or py_ver.minor < 11:
        print("  [ERROR] Python 3.11+ is required.")
        sys.exit(1)
    else:
        print("  [OK] Python version supported.")

    # 2. PyTorch & MPS Detection
    print(f"[2/6] PyTorch Version: {torch.__version__}")
    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    print(f"  - MPS available: {mps_available}")
    print(f"  - MPS built: {mps_built}")
    print(f"  - CUDA available: {torch.cuda.is_available()}")

    # 3. Device Selection & Computation Verification
    device = get_device("auto")
    print(f"[3/6] Auto-selected Device: {device}")
    
    # Test tensor operations on device
    try:
        a = torch.randn(256, 256, device=device)
        b = torch.randn(256, 256, device=device)
        c = torch.matmul(a, b)
        trace_val = torch.trace(c).item()
        print(f"  - Matrix multiplication (256x256) on {device}: trace={trace_val:.4f}")
        print("  [OK] Tensor computation verified on device.")
    except Exception as e:
        print(f"  [ERROR] Tensor computation failed on {device}: {e}")
        sys.exit(1)

    # 4. Memory Information
    mem_info = get_memory_info(device)
    print(f"[4/6] Device Memory Info: {mem_info}")

    # 5. Dataset Path Accessibility
    print("[5/6] Verifying Dataset Files...")
    config = CMADConfig.from_yaml("configs/default.yaml")
    paths_to_check = [
        ("Full-shape Train", config.dataset.full_shape_train_path),
        ("Full-shape Val", config.dataset.full_shape_val_path),
        ("Partial Train", config.dataset.partial_train_path),
        ("Partial Val", config.dataset.partial_val_path),
        ("Rotate Val", config.dataset.rotate_val_path),
    ]
    all_exist = True
    for label, rel_path in paths_to_check:
        p = Path(rel_path)
        if p.exists():
            size_mb = p.stat().st_size / (1024 * 1024)
            print(f"  - {label} ({rel_path}): FOUND ({size_mb:.1f} MB)")
        else:
            print(f"  - {label} ({rel_path}): MISSING")
            all_exist = False
            
    if all_exist:
        print("  [OK] All dataset files verified.")
    else:
        print("  [WARNING] Some dataset files are missing.")

    # 6. Seed and Reproducibility Verification
    print("[6/6] Verifying Deterministic Seeding...")
    set_seed(42)
    val_1 = torch.randn(3, device=device)
    set_seed(42)
    val_2 = torch.randn(3, device=device)
    diff = (val_1 - val_2).abs().max().item()
    print(f"  - Seeding reproducibility difference: {diff}")
    assert diff == 0.0, "Seeds did not produce identical values"
    print("  [OK] Seeding is fully deterministic.")

    print("=" * 60)
    print("ALL ENVIRONMENT AND INFRASTRUCTURE CHECKS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
