"""Dataset manifests, split generators, and validation statistics."""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Set
from collections import defaultdict
import numpy as np

from cmad.common.constants import AFFORDANCE_CLASSES, SEMANTIC_CLASSES
from cmad.data.parser import AffordanceSampleValidator

logger = logging.getLogger("cmad.manifest")


def build_manifests(
    data_root: str | Path = "data",
    manifest_dir: str | Path = "manifests",
) -> Dict[str, Path]:
    """Generate verified, zero-leakage dataset manifests for train, validation, and test.
    
    Splits:
    - Train split: 16,082 shapes from data/full-shape/full_shape_train_data.pkl
    - Validation split: 1,828 shapes (80% of data/full-shape/full_shape_val_data.pkl, stratified by category)
    - Test split: 457 shapes (20% of data/full-shape/full_shape_val_data.pkl, held-out test benchmark)
    
    Returns:
        Dictionary mapping split names to JSON manifest file paths.
    """
    data_root = Path(data_root)
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    train_pkl = data_root / "full-shape" / "full_shape_train_data.pkl"
    val_pkl = data_root / "full-shape" / "full_shape_val_data.pkl"

    logger.info("Loading training data: %s", train_pkl)
    with open(train_pkl, "rb") as f:
        train_data = pickle.load(f)

    logger.info("Loading validation data: %s", val_pkl)
    with open(val_pkl, "rb") as f:
        val_data = pickle.load(f)

    # 1. Build Train Records
    train_records = []
    train_ids = set()
    for s in train_data:
        s_id = s["shape_id"]
        train_ids.add(s_id)
        active_affs = [aff for aff, arr in s["full_shape"]["label"].items() if (arr > 0).any()]
        train_records.append({
            "shape_id": s_id,
            "semantic_class": s["semantic class"],
            "active_affordances": active_affs,
        })

    # 2. Stratified Split of val_data into Validation (80%) and Test (20%)
    class_to_val_samples = defaultdict(list)
    for s in val_data:
        class_to_val_samples[s["semantic class"]].append(s)

    val_records = []
    test_records = []
    val_ids = set()
    test_ids = set()

    rng = np.random.RandomState(42)  # Deterministic seed for stratified split
    for sem_class, samples in class_to_val_samples.items():
        n = len(samples)
        perm = rng.permutation(n)
        n_test = max(1, int(round(n * 0.20)))  # At least 1 test sample per class
        test_indices = set(perm[:n_test])

        for idx, s in enumerate(samples):
            s_id = s["shape_id"]
            active_affs = [aff for aff, arr in s["full_shape"]["label"].items() if (arr > 0).any()]
            rec = {
                "shape_id": s_id,
                "semantic_class": s["semantic class"],
                "active_affordances": active_affs,
            }
            if idx in test_indices:
                test_records.append(rec)
                test_ids.add(s_id)
            else:
                val_records.append(rec)
                val_ids.add(s_id)

    # Strict Zero-Leakage Asserts
    assert len(train_ids.intersection(val_ids)) == 0, "Leakage detected between Train and Val!"
    assert len(train_ids.intersection(test_ids)) == 0, "Leakage detected between Train and Test!"
    assert len(val_ids.intersection(test_ids)) == 0, "Leakage detected between Val and Test!"

    train_path = manifest_dir / "train_manifest.json"
    val_path = manifest_dir / "val_manifest.json"
    test_path = manifest_dir / "test_manifest.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump({"total_samples": len(train_records), "samples": train_records}, f, indent=2)

    with open(val_path, "w", encoding="utf-8") as f:
        json.dump({"total_samples": len(val_records), "samples": val_records}, f, indent=2)

    with open(test_path, "w", encoding="utf-8") as f:
        json.dump({"total_samples": len(test_records), "samples": test_records}, f, indent=2)

    logger.info("Manifests created: Train=%d, Val=%d, Test=%d (Zero leakage verified)",
                len(train_records), len(val_records), len(test_records))

    return {
        "train": train_path,
        "val": val_path,
        "test": test_path,
    }

