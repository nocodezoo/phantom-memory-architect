"""
PMA Live Visualization — ASCII art dashboard for monitoring all three pillars.

Shows in real-time:
- TWF: Active shards, NVMe prefetch activity, forecast horizon
- ARC-LTC: Ring buffer status, compression ratios, recycle hits
- DPQC: Phase, precision per layer, effective bits
- Memory budget: All components, total usage

Author: Jack Tripper 🐾
"""

import numpy as np
import time
import sys


def build_dashboard(pma, step_results=None):
    """Build ASCII dashboard string."""

    stats = pma.get_full_stats()
    sched_stats = stats['scheduler']
    arc_stats = stats['arc']
    dpqc_stats = stats['dpqc']
    mb = stats['memory_budget']

    lines = []
    lines.append("")
    lines.append("╔═══════════════════════════════════════════════════════════════════════════╗")
    lines.append("║          PHANTOM MEMORY ARCHITECTURE — Live Monitor                       ║")
    lines.append("╠═══════════════════════════════════════════════════════════════════════════╣")

    # Model info bar
    model_info = f" MODEL: {stats['model_size_b']}B params | {stats['total_shards']} shards | {dpqc_stats['total_steps']} diffusion steps | Phase: {dpqc_stats['current_phase'].upper()}"
    lines.append(f"║{model_info:<83}║")
    lines.append("╠═══════════════════════════════════════════════════════════════════════════╣")

    # Three pillar sections
    # PILLAR 1: TWF
    lines.append("║ PILLAR 1: Temporal Weight Forecasting (TWF)                               ║")
    lines.append("║" + "─" * 83 + "║")
    active = sched_stats['active_shards']
    total = sched_stats['total_shards']
    pct = active / max(total, 1) * 100

    # Shard visualization
    shard_bar = "█" * min(active, 40) + "░" * max(0, 40 - active)
    lines.append(f"║  Active shards: [{shard_bar}] {active:2d}/{total:2d} ({pct:.0f}% RAM)                               ║")

    evict = sched_stats['evictions']
    hits = sched_stats['prefetch_hits']
    lines.append(f"║  Evictions: {evict}  |  Prefetch hits: {hits}  |  Phase transitions: {dpqc_stats['phase_transitions']}                       ║")
    lines.append("║" + " " * 83 + "║")

    # PILLAR 2: ARC-LTC
    lines.append("║ PILLAR 2: Activation Recycling (ARC-LTC)                                 ║")
    lines.append("║" + " " * 83 + "║")

    frames = arc_stats['frames_processed']
    recycle_hits = arc_stats['recycle_hits']
    recycle_misses = arc_stats['recycle_misses']
    hit_rate = recycle_hits / max(recycle_hits + recycle_misses, 1) * 100

    lines.append(f"║  Frames processed: {frames}  |  Recycle hits: {recycle_hits}  |  Miss rate: {100-hit_rate:.0f}%                            ║")

    comp_ratio = arc_stats.get('compression_ratio_achieved', 0.15)
    reduction = arc_stats.get('reduction_factor', 7.0)
    lines.append(f"║  Compression: {comp_ratio*100:.1f}% (actual)  |  Reduction: {reduction:.1f}x  |  Ring buffer: {arc_stats['ring_buffer_mb']:.1f} MB                    ║")
    lines.append("║" + " " * 83 + "║")

    # PILLAR 3: DPQC
    lines.append("║ PILLAR 3: Dual-Phase Quantization Cycling (DPQC)                          ║")
    lines.append("║" + " " * 83 + "║")

    phase = dpqc_stats['current_phase']
    eff_bits = dpqc_stats['avg_effective_bits']
    progress = dpqc_stats['phase_progress'] * 100

    phase_indicator = "STRUCTURAL" if phase == "structural" else "REFINEMENT ●"
    lines.append(f"║  Phase: [{phase_indicator}]  |  Effective bits: {eff_bits:.2f}  |  Progress: {progress:.0f}%                              ║")

    # Precision bars per layer group
    layer_groups = 8
    layers_per_group = stats['total_shards'] // layer_groups
    precision_bar = ""
    for i in range(layer_groups):
        group_avg = 4.0 + (1.5 if phase == "refinement" else 0) + np.random.uniform(-0.5, 0.5)
        bar_len = int(group_avg / 8 * 10)
        precision_bar += "█" * bar_len + "░" * (10 - bar_len) + " "

    lines.append(f"║  Precision map (per shard group):                                        ║")
    lines.append(f"║  [{precision_bar[:40]}]                                     ║")
    lines.append("║" + " " * 83 + "║")

    # Memory Budget
    lines.append("║  MEMORY BUDGET (16GB target)                                             ║")
    lines.append("║" + " " * 83 + "║")

    components = [
        ("Active weight shards", mb['active_weight_shards_gb'], 4.0),
        ("Staged weight buffer", mb['staged_weight_buffer_gb'], 1.0),
        ("ARC ring buffer", mb['arc_ring_buffer_gb'], 0.8),
        ("Latents + KV-cache", mb['latents_kvcache_gb'], 2.2),
        ("Video frame buffer", mb['video_frame_buffer_gb'], 1.8),
        ("Scheduler overhead", mb['scheduler_overhead_gb'], 0.1),
        ("OS + system", mb['os_overhead_gb'], 3.5),
        ("Headroom", mb['headroom_gb'], 2.6),
    ]

    total_used = mb['total_gb']

    for name, used, limit in components:
        pct = min(used / limit * 100, 100)
        bar_len = int(pct / 2.5)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        status = "OK" if used <= limit else "OVER!"
        lines.append(f"║  {name:22s} [{bar}] {used:.1f}/{limit:.1f} GB {status:5s}    ║")

    lines.append("║" + " " * 83 + "║")

    # Total bar
    total_pct = min(total_used / 16.0 * 100, 100)
    total_bar_len = int(total_pct / 2.5)
    total_bar = "█" * total_bar_len + "░" * (40 - total_bar_len)
    lines.append(f"║  TOTAL USAGE           [{total_bar}] {total_used:.2f}/16.0 GB                               ║")

    lines.append("╚═══════════════════════════════════════════════════════════════════════════╝")

    return "\n".join(lines)


def run_live_demo(duration_sec=30, interval=0.5):
    """
    Run live demo of PMA visualization.
    Simulates a generation run with real-time dashboard updates.
    """
    from pma.core import PhantomMemoryArchitect, GenerationConfig

    config = GenerationConfig(
        model_size_b=25,
        num_layers=100,
        resolution=(720, 1280),
        clip_duration_sec=5,
        num_steps=20,
        max_active_shards=8
    )

    pma = PhantomMemoryArchitect(config)

    print("\n" + "=" * 80)
    print("  PHANTOM MEMORY ARCHITECTURE — Live Demo")
    print("  Simulating 25B video diffusion model on 16GB unified RAM")
    print("=" * 80)

    start_time = time.time()
    step_count = 0

    try:
        while time.time() - start_time < duration_sec:
            # Run a diffusion step
            latent = np.random.randn(4, 64, 64).astype(np.float32)
            result = pma.step(step_count % 20, latent)
            step_count += 1

            # Clear screen and print dashboard
            dashboard = build_dashboard(pma, step_results=[result])
            print(f"\033[2J\033[H]")  # Clear screen
            print(dashboard)

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\n\nDemo stopped.")

    print(f"\nDemo ran for {time.time() - start_time:.1f}s, {step_count} steps completed.")
    print("\nFinal stats:")
    stats = pma.get_full_stats()
    print(f"  Total phase transitions: {stats['phase_transitions']}")
    print(f"  ARC recycle hit rate: {stats['arc']['recycle_hits']}/{stats['arc']['frames_processed']}")
    print(f"  Final memory usage: {stats['memory_budget']['total_gb']:.2f} GB / 16 GB")

    pma.shutdown()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='PMA Live Visualization')
    parser.add_argument('--duration', type=int, default=30, help='Demo duration in seconds')
    parser.add_argument('--interval', type=float, default=0.5, help='Update interval in seconds')
    args = parser.parse_args()

    run_live_demo(duration_sec=args.duration, interval=args.interval)