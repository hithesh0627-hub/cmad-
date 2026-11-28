"""Tests for hardware device management, MPS detection, and deterministic seeding."""

import torch
import pytest

from cmad.utils.device import get_device, get_memory_info, set_seed


def test_device_auto_selection():
    device = get_device("auto")
    assert isinstance(device, torch.device)
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        assert device.type == "mps"
    else:
        assert device.type in ("cpu", "cuda")


def test_device_cpu_explicit():
    device = get_device("cpu")
    assert device.type == "cpu"


def test_device_unknown_fallback():
    device = get_device("tpu_custom_cluster")
    assert device.type == "cpu"


def test_mps_computation():
    if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
        pytest.skip("MPS not available on this host")
    
    device = torch.device("mps")
    x = torch.ones(64, 64, device=device)
    y = x * 3.0
    assert torch.isclose(y.sum(), torch.tensor(64.0 * 64.0 * 3.0, device=device))


def test_memory_info():
    device = get_device("auto")
    info = get_memory_info(device)
    assert "device" in info
    assert info["device"] == str(device)


def test_deterministic_seeding():
    set_seed(1234)
    t1 = torch.randn(10, 10)
    set_seed(1234)
    t2 = torch.randn(10, 10)
    assert torch.all(t1 == t2)

