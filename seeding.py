"""
Reproducibility helpers.

The original code set no seeds anywhere, so no run could be reproduced and the
ablation arms were not comparable to each other -- an arm could appear better
purely through initialisation luck. Every entry point now seeds through
:func:`set_seed`, and the seed is recorded alongside the results.
"""

import os
import random

import numpy as np
import torch

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """
    Seed Python, NumPy and PyTorch.

    Args:
        seed: The seed to apply.
        deterministic: Also select deterministic cuDNN kernels. This costs some
            throughput but keeps repeated runs bit-identical, which is what
            makes the backbone ablation interpretable.
    Returns:
        The seed applied.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Required for deterministic reductions on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return seed


def seed_worker(worker_id: int) -> None:
    """
    Seed a DataLoader worker.

    Without this each worker inherits a process-dependent seed, so augmentation
    order changes between runs even when the main process is seeded.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seeded_generator(seed: int = DEFAULT_SEED) -> torch.Generator:
    """Generator for DataLoader shuffling, so epoch order is reproducible."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
