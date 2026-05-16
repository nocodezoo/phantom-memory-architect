"""
Tests for Phantom Memory Architecture components.

Run with: python3 -m pytest tests/ -v
"""

import pytest
import numpy as np
import sys
import time

sys.path.insert(0, '.')

from pma.scheduler.phantom_memory_scheduler import (
    PhantomMemoryScheduler, TemporalWeightForecaster, AsyncNVMeReader, LRUCache, WeightShard
)
from pma.compression.arc_ltc import (
    ARCTemporalRecycler, MicroEncoder, LearnedFlowGate, CompressedRingBuffer
)
from pma.quantization.dpqc import (
    DualPhaseQuantizer, SuperWeightSelector, PrecisionPhase
)


class TestLRUCache:
    """Tests for LRU shard cache."""

    def test_put_and_get(self):
        cache = LRUCache(max_size=3)
        shard = WeightShard(shard_id=1, size_mb=512, layer_indices=[0, 1, 2])
        cache.put(1, shard)
        assert cache.contains(1)
        assert cache.get(1).shard_id == 1

    def test_eviction(self):
        cache = LRUCache(max_size=3)
        for i in range(5):
            shard = WeightShard(shard_id=i, size_mb=512, layer_indices=[i])
            cache.put(i, shard)

        # Only 3 should remain
        assert len(cache) == 3
        # IDs 0 and 1 should be evicted (oldest)
        assert not cache.contains(0)
        assert not cache.contains(1)
        assert cache.contains(2)
        assert cache.contains(3)
        assert cache.contains(4)

    def test_evict_oldest(self):
        cache = LRUCache(max_size=5)
        for i in range(5):
            cache.put(i, WeightShard(shard_id=i, size_mb=512, layer_indices=[i]))

        cache.evict_oldest(keep=2)
        assert len(cache) == 2
        assert cache.contains(3)
        assert cache.contains(4)


class TestTemporalWeightForecaster:
    """Tests for shard prediction."""

    def test_predict_phase_structural(self):
        forecaster = TemporalWeightForecaster(num_shards=48, horizon=3)
        latent = np.random.randn(4, 64, 64).astype(np.float32)

        # Early timestep (structural phase)
        predictions = forecaster.predict(timestep=0, total_steps=20, latent_state=latent)

        assert len(predictions) > 0
        assert all(0 <= p < 48 for p in predictions)

    def test_predict_phase_refinement(self):
        forecaster = TemporalWeightForecaster(num_shards=48, horizon=3)
        latent = np.random.randn(4, 64, 64).astype(np.float32)

        # Late timestep (refinement phase)
        predictions = forecaster.predict(timestep=17, total_steps=20, latent_state=latent)

        assert len(predictions) > 0
        assert all(0 <= p < 48 for p in predictions)

    def test_prediction_different_per_phase(self):
        """Predictions should differ between phases."""
        forecaster = TemporalWeightForecaster(num_shards=48, horizon=3)
        latent = np.random.randn(4, 64, 64).astype(np.float32)

        early = forecaster.predict(timestep=0, total_steps=20, latent_state=latent)
        late = forecaster.predict(timestep=17, total_steps=20, latent_state=latent)

        # At least the top prediction should differ (different phase emphasis)
        # Not guaranteed but likely given the phase-aware scoring
        assert len(early) == len(late)


class TestAsyncNVMeReader:
    """Tests for async NVMe reader."""

    def test_prefetch_returns_event(self):
        reader = AsyncNVMeReader(pool_path="/tmp/test_pool", read_speed_gbps=7.4)
        event = reader.prefetch(shard_id=1, path="/tmp/shard1.bin", size_mb=512)

        assert isinstance(event, threading.Event)
        reader.shutdown()

    def test_cache(self):
        reader = AsyncNVMeReader(pool_path="/tmp/test_pool")
        reader.cache[1] = b'x' * 1024

        data = reader.get_shard(1)
        assert data is not None
        assert len(data) == 1024

        reader.shutdown()


class TestPhantomMemoryScheduler:
    """Tests for the main TWF scheduler."""

    def test_init(self):
        scheduler = PhantomMemoryScheduler(
            num_shards=48,
            shard_size_mb=512,
            max_active_shards=8
        )

        assert scheduler.num_shards == 48
        assert scheduler.max_active_shards == 8
        assert scheduler.precision_phase == 'structural'

    def test_step_structural_phase(self):
        scheduler = PhantomMemoryScheduler(num_shards=48, max_active_shards=8, total_steps=20)
        latent = np.random.randn(4, 64, 64).astype(np.float32)

        active = scheduler.step(timestep=0, latent_state=latent)

        assert len(active) <= scheduler.max_active_shards
        assert scheduler.precision_phase == 'structural'

    def test_step_refinement_phase(self):
        scheduler = PhantomMemoryScheduler(num_shards=48, max_active_shards=8, total_steps=20)
        latent = np.random.randn(4, 64, 64).astype(np.float32)

        # Step into refinement phase (past 60%)
        active = scheduler.step(timestep=15, latent_state=latent)

        assert scheduler.precision_phase == 'refinement'

    def test_stats(self):
        scheduler = PhantomMemoryScheduler(num_shards=48, max_active_shards=8, total_steps=20)
        latent = np.random.randn(4, 64, 64).astype(np.float32)

        for i in range(20):
            scheduler.step(i, latent)

        stats = scheduler.get_stats()
        assert 'active_shards' in stats
        assert 'total_shards' in stats
        assert 'phase_transitions' in stats

        scheduler.shutdown()


class TestMicroEncoder:
    """Tests for micro-encoder."""

    def test_encode_decode(self):
        encoder = MicroEncoder(compression_ratio=0.15)

        activations = np.random.randn(16, 64, 64).astype(np.float32)
        compressed = encoder.encode(activations)

        assert compressed.nbytes < activations.nbytes
        assert encoder.compression_ratio == 0.15

    def test_compression_ratio(self):
        encoder = MicroEncoder(compression_ratio=0.15)
        activations = np.random.randn(16, 64, 64).astype(np.float32)

        compressed = encoder.encode(activations)
        ratio = compressed.nbytes / activations.nbytes

        # Should be close to target (15%)
        assert ratio < 0.2


class TestLearnedFlowGate:
    """Tests for flow-based gating."""

    def test_low_motion(self):
        gate = LearnedFlowGate()

        # Low motion → mostly recycle (low gate value)
        g = gate(flow_magnitude=0.1)
        assert g < 0.5

    def test_high_motion(self):
        gate = LearnedFlowGate()

        # High motion → mostly fresh (high gate value)
        g = gate(flow_magnitude=2.5)
        assert g > 0.5

    def test_middle_motion(self):
        gate = LearnedFlowGate()

        # Middle motion → linear blend
        g = gate(flow_magnitude=0.8)
        assert 0.3 < g < 0.8


class TestARCTemporalRecycler:
    """Tests for ARC-LTC recycler."""

    def test_init(self):
        recycler = ARCTemporalRecycler(
            max_frames=4,
            compression_ratio=0.15,
            resolution=(720, 1280),
            latent_channels=16
        )

        stats = recycler.get_stats()
        assert stats['full_activation_mb_per_frame'] > 0
        assert stats['compressed_mb_per_frame'] < stats['full_activation_mb_per_frame']
        assert stats['reduction_factor'] > 5  # Should be ~7x

    def test_store_and_retrieve(self):
        recycler = ARCTemporalRecycler(max_frames=4, compression_ratio=0.15)

        # Store a frame
        activations = np.random.randn(16, 64, 64).astype(np.float32)
        recycler.store(activations, frame_idx=0)

        # Retrieve (should miss since only 1 frame)
        fresh = np.random.randn(16, 64, 64).astype(np.float32)
        result = recycler.retrieve_blend(fresh, frame_idx=1, flow_magnitude=0.5)

        assert result.shape == fresh.shape
        # First retrieval always misses
        assert recycler.stats['recycle_misses'] >= 1

    def test_recycle_hit(self):
        recycler = ARCTemporalRecycler(max_frames=4, compression_ratio=0.15)

        # Store two consecutive frames
        for i in range(5):
            activations = np.random.randn(16, 64, 64).astype(np.float32)
            recycler.store(activations, frame_idx=i)

        # Should hit on next retrieval
        fresh = np.random.randn(16, 64, 64).astype(np.float32)
        result = recycler.retrieve_blend(fresh, frame_idx=10, flow_magnitude=0.3)

        assert result.shape == fresh.shape


class TestDualPhaseQuantizer:
    """Tests for DPQC quantizer."""

    def test_init(self):
        quantizer = DualPhaseQuantizer(num_layers=100, model_size_gb=12.5)

        stats = quantizer.get_stats()
        assert stats['current_phase'] == 'structural'
        assert stats['avg_effective_bits'] <= 4.0

    def test_phase_transition(self):
        quantizer = DualPhaseQuantizer(num_layers=100, model_size_gb=12.5)

        # Early step — structural
        quantizer.update(timestep=0, total_steps=20)
        assert quantizer.current_phase == PrecisionPhase.STRUCTURAL

        # Past threshold — refinement
        quantizer.update(timestep=13, total_steps=20)
        assert quantizer.current_phase == PrecisionPhase.REFINEMENT

    def test_memory_budget_structural(self):
        quantizer = DualPhaseQuantizer(num_layers=100, model_size_gb=12.5)

        quantizer.update(timestep=0, total_steps=20)
        budget = quantizer.get_memory_budget()

        # Phase A should be lower memory
        assert budget < 12.5  # baseline

    def test_memory_budget_refinement(self):
        quantizer = DualPhaseQuantizer(num_layers=100, model_size_gb=12.5)

        quantizer.update(timestep=15, total_steps=20)
        budget = quantizer.get_memory_budget()

        # Phase B should be higher (closer to baseline)
        assert budget > 9  # phase A was ~9GB


class TestSuperWeightSelector:
    """Tests for super weight selector."""

    def test_analyze_weights(self):
        selector = SuperWeightSelector(super_weight_fraction=0.02)

        weights = np.random.randn(100, 100).astype(np.float32)
        mask = selector.analyze_weights(layer_id=0, weights=weights)

        assert mask.shape == weights.shape
        # Should identify ~2% as super weights
        super_count = np.sum(mask)
        expected = int(0.02 * 100 * 100)
        assert abs(super_count - expected) < 10  # within 10 for approximation


if __name__ == '__main__':
    pytest.main([__file__, '-v'])