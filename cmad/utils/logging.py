"""Unified logging and console formatting for CMAD."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger for CMAD.

    Convenience wrapper used by all training/evaluation scripts.

    Args:
        level: Logging level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').
    """
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def setup_logger(
    name: str = "cmad",
    log_dir: Optional[str | Path] = None,
    level: int = logging.INFO,
    log_to_stdout: bool = True,
) -> logging.Logger:
    """Set up and configure a structured logger.
    
    Args:
        name: Logger name.
        log_dir: Directory where log file will be saved.
        level: Logging verbosity level.
        log_to_stdout: Whether to stream logs to sys.stdout.
        
    Returns:
        Configured logging.Logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    if log_to_stdout:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
    if log_dir is not None:
        log_dir_path = Path(log_dir)
        log_dir_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir_path / f"{name}.log", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    logger.propagate = False
    return logger

