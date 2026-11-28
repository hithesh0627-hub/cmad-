"""Hardware device manager supporting Apple Silicon MPS, CUDA, and CPU fallback."""

import logging
import os
import random
from typing import Tuple
import numpy as np
import torch

logger = logging.getLogger("cmad.device")


def get_device(requested_device: str = "auto") -> torch.device:
    """Select appropriate PyTorch device with graceful fallback.
    
    Args:
        requested_device: 'auto', 'mps', 'cuda', or 'cpu'.
        
    Returns:
        torch.device instance.
    """
    req = requested_device.lower().strip()
    
    if req == "auto":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            try:
                # Test minimal MPS allocation
                t = torch.zeros(1, device="mps")
                del t
                logger.info("Device selected: Apple Silicon MPS (Metal Performance Shaders)")
                return torch.device("mps")
            except Exception as e:
                logger.warning("MPS reported available but initialization failed: %s. Falling back to CPU.", e)
                return torch.device("cpu")
        elif torch.cuda.is_available():
            logger.info("Device selected: CUDA (%s)", torch.cuda.get_device_name(0))
            return torch.device("cuda")
        else:
            logger.info("Device selected: CPU")
            return torch.device("cpu")
            
    elif req == "mps":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            try:
                t = torch.zeros(1, device="mps")
                del t
                return torch.device("mps")
            except Exception as e:
                logger.error("MPS explicitly requested but allocation failed: %s. Falling back to CPU.", e)
                return torch.device("cpu")
        else:
            logger.warning("MPS explicitly requested but not available/built. Falling back to CPU.")
            return torch.device("cpu")
            
    elif req == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("CUDA explicitly requested but not available. Falling back to CPU.")
        return torch.device("cpu")
        
    elif req == "cpu":
        return torch.device("cpu")
        
    else:
        logger.warning("Unknown device '%s' requested. Defaulting to CPU.", requested_device)
        return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Set random seed across all libraries for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # On MPS, set manual seed also applies via torch.manual_seed
    logger.info("Deterministic seed set to %d", seed)


def get_memory_info(device: torch.device) -> dict:
    """Return device memory metrics if supported."""
    info = {"device": str(device)}
    if device.type == "mps":
        # PyTorch 2.0+ supports torch.mps.current_allocated_memory()
        if hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            try:
                allocated = torch.mps.current_allocated_memory() / (1024 ** 2)
                driver_allocated = torch.mps.driver_allocated_memory() / (1024 ** 2) if hasattr(torch.mps, "driver_allocated_memory") else 0
                info["allocated_mb"] = round(allocated, 2)
                info["driver_allocated_mb"] = round(driver_allocated, 2)
            except Exception:
                info["allocated_mb"] = "unavailable"
    elif device.type == "cuda":
        info["allocated_mb"] = round(torch.cuda.memory_allocated() / (1024 ** 2), 2)
        info["reserved_mb"] = round(torch.cuda.memory_reserved() / (1024 ** 2), 2)
    return info

