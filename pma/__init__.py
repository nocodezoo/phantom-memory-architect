"""
Phantom Memory Architecture (PMA)
A novel technique for running large diffusion models on constrained unified RAM.

Three Pillars:
1. Temporal Weight Forecasting (TWF) — predictive shard streaming from NVMe
2. Activation Recycling with Lossy Temporal Compression (ARC-LTC) — temporal activation reuse
3. Dual-Phase Quantization Cycling (DPQC) — precision adapts to generation phase

Author: Jack Tripper 🐾
"""

from .scheduler.phantom_memory_scheduler import PhantomMemoryScheduler
from .compression.arc_ltc import ARCTemporalRecycler
from .quantization.dpqc import DualPhaseQuantizer

__all__ = ["PhantomMemoryScheduler", "ARCTemporalRecycler", "DualPhaseQuantizer"]
__version__ = "0.1.0"