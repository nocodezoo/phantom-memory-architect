"""
Pillar 3: Dual-Phase Quantization Cycling (DPQC)

Instead of static quantization (all layers always at 4-bit or 8-bit),
DPQC cycles precision dynamically based on what phase of generation you're in.

Phase A — Structural Pass (early timesteps, t=T to t=0.6T):
    Run the entire model at 3-bit weights + 4-bit activations (W3A4)
    Memory: ~9GB for a 25B model
    Speed: Fast (less data movement)

Phase B — Refinement Pass (late timesteps, t=0.6T to t=0):
    Dynamically upcast critical layers to 6-bit or 8-bit (Super Weights principle)
    Only top ~2% most impactful weight channels get promoted
    Non-critical layers stay at 4-bit
    Effective precision: ~4.5 bits average
    Memory: ~11.5GB for a 25B model

The cycling: As Phase B demands more RAM, TWF evicts Phase-A-only shards.
The system breathes — expanding precision as structural shards leave.

Author: Jack Tripper 🐾
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import time


class PrecisionPhase(Enum):
    STRUCTURAL = "structural"   # Early diffusion steps (high noise tolerance)
    REFINEMENT = "refinement"   # Late diffusion steps (need more precision)


@dataclass
class LayerPrecisionConfig:
    """Precision configuration for a single layer."""
    layer_id: int
    weight_bits: int           # e.g., 3, 4, 6, 8
    activation_bits: int       # e.g., 4, 6, 8
    is_super_weight: bool = False  # Top ~2% impactful channels promoted
    super_weight_bits: int = 8     # Promoted precision for super weights


@dataclass
class PhaseConfig:
    """Configuration for a precision phase."""
    phase: PrecisionPhase
    weight_bits: int
    activation_bits: int
    super_weight_threshold: float  # fraction of weights to promote (0.02 = 2%)
    memory_multiplier: float        # relative to baseline 4-bit


class SuperWeightSelector:
    """
    Identifies the top ~2% most impactful weight channels (Apple's 'Super Weights').
    Uses a simplesaliency-based approach: magnitude of weight gradients,
    or in absence of training, weight magnitude as proxy.

    In production: gradient-based saliency analysis during training,
    or attention-score-based selection at inference time.
    """

    def __init__(self, super_weight_fraction: float = 0.02):
        self.super_weight_fraction = super_weight_fraction  # 2% by default
        self.layer_super_masks: Dict[int, np.ndarray] = {}

    def analyze_weights(self, layer_id: int, weights: np.ndarray) -> np.ndarray:
        """
        Analyze weight matrix and identify super weight indices.

        Args:
            layer_id: Layer identifier
            weights: Weight matrix [out_features, in_features] or similar

        Returns:
            Boolean mask (same shape as weights): True = super weight
        """
        # Use weight magnitude as proxy for importance
        # In production: gradient magnitudes, activation patterns, attention scores
        magnitude = np.abs(weights.flatten())

        # Find threshold: top `super_weight_fraction` by magnitude
        num_super = int(len(magnitude) * self.super_weight_fraction)
        threshold = np.partition(magnitude, -num_super)[-num_super]

        super_mask = magnitude >= threshold
        self.layer_super_masks[layer_id] = super_mask.reshape(weights.shape)

        return self.layer_super_masks[layer_id]

    def get_super_weight_count(self, layer_id: int) -> int:
        """Return number of super weights in this layer."""
        if layer_id not in self.layer_super_masks:
            return 0
        return np.sum(self.layer_super_masks[layer_id])

    def get_precision_map(
        self,
        layer_id: int,
        weights: np.ndarray,
        target_bits: int,
        super_bits: int
    ) -> Tuple[np.ndarray, int]:
        """
        Get per-weight precision map for a layer.
        Returns (precision_mask, effective_bits).

        precision_mask: array where each element is the bits for that weight
        effective_bits: average bits across all weights in layer
        """
        if layer_id not in self.layer_super_masks:
            self.analyze_weights(layer_id, weights)

        super_mask = self.layer_super_masks[layer_id]

        # Create precision map
        precision_map = np.full(weights.shape, target_bits, dtype=np.uint8)
        precision_map[super_mask] = super_bits

        effective_bits = (
            np.sum(super_mask) * super_bits +
            np.sum(~super_mask) * target_bits
        ) / weights.size

        return precision_map, effective_bits


class DualPhaseQuantizer:
    """
    Orchestrates precision cycling between structural and refinement phases.

    Memory budget progression for 25B model:
    - Structural (W3A4): ~9GB
    - Refinement (W4A6 avg): ~11.5GB
    - Peak (all shards promoted): ~13GB

    The breathing mechanism: as Phase B begins, TWF evicts structural-phase-only
    shards. The system never exceeds ~14.5GB total.
    """

    # Phase transition threshold (t / T = 0.6 means 60% through diffusion)
    TRANSITION_THRESHOLD = 0.6

    # Default phase configurations
    PHASE_A_CONFIG = PhaseConfig(
        phase=PrecisionPhase.STRUCTURAL,
        weight_bits=3,
        activation_bits=4,
        super_weight_threshold=0.0,  # No super weights in phase A
        memory_multiplier=0.72  # 3-bit vs 4-bit baseline
    )

    PHASE_B_CONFIG = PhaseConfig(
        phase=PrecisionPhase.REFINEMENT,
        weight_bits=4,
        activation_bits=6,
        super_weight_threshold=0.02,  # 2% super weights
        memory_multiplier=0.92  # ~4.5 effective bits vs 4
    )

    def __init__(
        self,
        num_layers: int,
        model_size_gb: float = 12.5,  # 25B model at 4-bit
        super_weight_fraction: float = 0.02
    ):
        self.num_layers = num_layers
        self.model_size_gb = model_size_gb
        self.super_weight_fraction = super_weight_fraction

        self.current_phase = PrecisionPhase.STRUCTURAL
        self.current_step = 0
        self.total_steps = 20  # typical diffusion steps

        self.super_weight_selector = SuperWeightSelector(super_weight_fraction)

        # Per-layer precision configs (updated each step)
        self.layer_configs: Dict[int, LayerPrecisionConfig] = {}

        # Stats
        self.stats = {
            'phase_transitions': 0,
            'phase_a_steps': 0,
            'phase_b_steps': 0,
            'super_weight_promotions': 0,
            'effective_bits_history': []
        }

        self._init_layer_configs()

    def _init_layer_configs(self):
        """Initialize layer configs for Phase A (structural)."""
        for layer_id in range(self.num_layers):
            self.layer_configs[layer_id] = LayerPrecisionConfig(
                layer_id=layer_id,
                weight_bits=self.PHASE_A_CONFIG.weight_bits,
                activation_bits=self.PHASE_A_CONFIG.activation_bits,
                is_super_weight=False
            )

    def update(self, timestep: int, total_steps: int):
        """
        Update quantizer state based on current diffusion timestep.
        Handles phase transitions.

        Args:
            timestep: Current diffusion timestep
            total_steps: Total steps in diffusion schedule
        """
        self.current_step = timestep
        self.total_steps = total_steps

        phase_ratio = timestep / max(total_steps, 1)

        # Check for phase transition
        if phase_ratio > self.TRANSITION_THRESHOLD and self.current_phase == PrecisionPhase.STRUCTURAL:
            self._transition_to_refinement()

        # Update effective bits history
        avg_bits = self._compute_average_bits()
        self.stats['effective_bits_history'].append(avg_bits)

    def _transition_to_refinement(self):
        """Transition from structural to refinement phase."""
        self.current_phase = PrecisionPhase.REFINEMENT
        self.stats['phase_transitions'] += 1

        # Update all layer configs to Phase B
        for layer_id, config in self.layer_configs.items():
            config.weight_bits = self.PHASE_B_CONFIG.weight_bits
            config.activation_bits = self.PHASE_B_CONFIG.activation_bits
            config.is_super_weight = True  # Apply super weights in phase B

    def _compute_average_bits(self) -> float:
        """Compute average effective bits across all layers."""
        total_bits = 0
        total_weights = 0

        for layer_id, config in self.layer_configs.items():
            if config.is_super_weight:
                # Super weights at higher precision
                super_count = int(self.super_weight_fraction * 100)  # placeholder
                regular_bits = config.weight_bits * (1 - self.super_weight_fraction)
                super_bits = 8 * self.super_weight_fraction  # 8-bit for super weights
                layer_bits = regular_bits + super_bits
            else:
                layer_bits = config.weight_bits

            total_bits += layer_bits * 100  # normalize per layer
            total_weights += 100

        return total_bits / max(total_weights, 1)

    def get_memory_budget(self) -> float:
        """
        Get current memory budget for weights in GB.
        """
        phase_config = (
            self.PHASE_B_CONFIG if self.current_phase == PrecisionPhase.REFINEMENT
            else self.PHASE_A_CONFIG
        )
        return self.model_size_gb * phase_config.memory_multiplier

    def get_precision_info(self, layer_id: int) -> Dict:
        """
        Get detailed precision info for a specific layer.

        Returns:
            Dict with weight_bits, activation_bits, is_super_weight, effective_bits
        """
        config = self.layer_configs.get(layer_id, None)
        if config is None:
            return {}

        info = {
            'layer_id': layer_id,
            'phase': self.current_phase.value,
            'weight_bits': config.weight_bits,
            'activation_bits': config.activation_bits,
            'is_super_weight': config.is_super_weight,
        }

        if config.is_super_weight:
            info['effective_bits'] = (
                config.weight_bits * (1 - self.super_weight_fraction) +
                8 * self.super_weight_fraction
            )
            info['super_weight_fraction'] = self.super_weight_fraction
        else:
            info['effective_bits'] = config.weight_bits

        return info

    def get_all_precision_maps(self) -> Dict[int, np.ndarray]:
        """
        Get precision maps for all layers.
        Used by the scheduler to know which shards to keep in RAM.

        Returns:
            Dict mapping layer_id -> precision_map (per-weight bits array)
        """
        maps = {}
        for layer_id in self.layer_configs:
            config = self.layer_configs[layer_id]
            if config.is_super_weight:
                # Map: regular weights at config.weight_bits, super weights at 8
                precision_map = np.full(
                    (100, 100),  # placeholder shape — real impl uses actual weight shapes
                    config.weight_bits,
                    dtype=np.uint8
                )
                # In production: apply super mask to set super weights to 8
                maps[layer_id] = precision_map
            else:
                maps[layer_id] = np.full(
                    (100, 100),
                    config.weight_bits,
                    dtype=np.uint8
                )
        return maps

    def get_stats(self) -> Dict:
        """Get quantizer statistics."""
        avg_bits = self._compute_average_bits()
        return {
            'current_phase': self.current_phase.value,
            'current_step': self.current_step,
            'total_steps': self.total_steps,
            'phase_progress': self.current_step / max(self.total_steps, 1),
            'avg_effective_bits': avg_bits,
            'phase_transitions': self.stats['phase_transitions'],
            'phase_a_steps': self.stats.get('phase_a_steps', 0),
            'phase_b_steps': self.stats.get('phase_b_steps', 0),
            'memory_budget_gb': self.get_memory_budget(),
            'super_weight_fraction': self.super_weight_fraction
        }


# Demo / test
if __name__ == '__main__':
    print("DPQC Demo")
    print("=" * 50)

    quantizer = DualPhaseQuantizer(
        num_layers=100,
        model_size_gb=12.5,
        super_weight_fraction=0.02
    )

    print("Initial state:")
    stats = quantizer.get_stats()
    print(f"  Phase: {stats['current_phase']}")
    print(f"  Avg effective bits: {stats['avg_effective_bits']:.2f}")
    print(f"  Memory budget: {stats['memory_budget_gb']:.2f} GB")
    print()

    # Simulate diffusion steps
    print("Running 20 diffusion steps...")
    for step in range(20):
        quantizer.update(step, total_steps=20)
        if step == 11:  # Step 12 (0-indexed), should trigger transition
            stats = quantizer.get_stats()
            print(f"\nStep {step}: Phase transition!")
            print(f"  Phase: {stats['current_phase']}")
            print(f"  Avg effective bits: {stats['avg_effective_bits']:.2f}")
            print(f"  Memory budget: {stats['memory_budget_gb']:.2f} GB")

    print("\nFinal stats:")
    stats = quantizer.get_stats()
    print(f"  Total phase transitions: {stats['phase_transitions']}")

    # Show per-layer precision info for a few layers
    print("\nSample layer precision info:")
    for lid in [0, 50, 99]:
        info = quantizer.get_precision_info(lid)
        print(f"  Layer {lid}: bits={info['weight_bits']}, super={info['is_super_weight']}, effective={info.get('effective_bits', info['weight_bits']):.2f}")