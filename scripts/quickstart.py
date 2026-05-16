#!/usr/bin/env python3
"""
PMA Quickstart — Run Phantom Memory Architecture demo in 30 seconds.

Usage:
    python3 scripts/quickstart.py              # Full 30s live demo
    python3 scripts/quickstart.py --static      # Single-frame static demo
    python3 scripts/quickstart.py --benchmark  # Quick benchmark
"""

import sys
import time
import numpy as np

sys.path.insert(0, '.')

from pma.core import PhantomMemoryArchitect, GenerationConfig


def static_demo():
    """Run a single static demo showing all three pillars."""
    print("=" * 60)
    print("PHANTOM MEMORY ARCHITECTURE — Static Demo")
    print("=" * 60)

    config = GenerationConfig(
        model_size_b=25,
        num_layers=100,
        resolution=(720, 1280),
        clip_duration_sec=5,
        num_steps=20,
        max_active_shards=8
    )

    pma = PhantomMemoryArchitect(config)

    print("\nInitial configuration:")
    stats = pma.get_full_stats()
    print(f"  Model: {stats['model_size_b']}B params, {stats['total_shards']} shards")
    print(f"  Shard size: 512MB")
    print(f"  Max active shards in RAM: 8")
    print(f"  ARC compression ratio: 15%")
    print(f"  Super weight fraction: 2%")
    print()

    print("Running 20 diffusion steps (simulated)...")
    for step in range(20):
        latent = np.random.randn(4, 64, 64).astype(np.float32)
        result = pma.step(step, latent)

        if step in [0, 11, 19]:
            mb = result['memory_budget']
            print(f"  Step {step:2d}: phase={result['phase']:12s} shards={result['active_shards']:2d} "
                  f"bits={result['effective_bits']:.2f} RAM={mb['total_gb']:.2f}GB")

    print()
    print("Final memory budget:")
    mb = stats['memory_budget']
    for k, v in mb.items():
        print(f"  {k}: {v:.2f} GB")
    print(f"  TOTAL: {mb['total_gb']:.2f} GB / 16 GB")
    print()

    hit_rate = stats['arc']['recycle_hits'] / max(stats['arc']['frames_processed'], 1) * 100
    print(f"ARC-LTC recycle hit rate: {hit_rate:.0f}%")
    print(f"DPQC phase transitions: {stats['phase_transitions']}")

    pma.shutdown()


def live_demo():
    """Run interactive live demo with dashboard visualization."""
    from pma.visualization.dashboard import run_live_demo
    run_live_demo(duration_sec=30, interval=0.5)


def benchmark():
    """Quick benchmark of all three pillars."""
    print("=" * 60)
    print("PMA Benchmark")
    print("=" * 60)

    config = GenerationConfig(model_size_b=25, num_layers=100, num_steps=20)
    pma = PhantomMemoryArchitect(config)

    # Time 100 steps
    start = time.time()
    for i in range(100):
        latent = np.random.randn(4, 64, 64).astype(np.float32)
        pma.step(i % 20, latent)
    elapsed = time.time() - start

    stats = pma.get_full_stats()
    print(f"\n100 steps completed in {elapsed:.2f}s ({elapsed*10:.0f}ms per step)")
    print(f"Active shards peak: {stats['scheduler']['active_shards']}")
    print(f"Phase transitions: {stats['phase_transitions']}")
    print(f"Final memory: {stats['memory_budget']['total_gb']:.2f} GB")

    pma.shutdown()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='PMA Quickstart')
    parser.add_argument('--static', action='store_true', help='Static demo (default)')
    parser.add_argument('--live', action='store_true', help='Live dashboard demo')
    parser.add_argument('--benchmark', action='store_true', help='Quick benchmark')
    args = parser.parse_args()

    if args.live:
        live_demo()
    elif args.benchmark:
        benchmark()
    else:
        static_demo()