"""Verification tests for lossless parity, QInt8 compression, chunk invariance, and multi-stream isolation."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pytest

from fast_dpdfnet import FastDPDFNet, export_batched_baseline, optimize_t1_onnx, resolve_upstream_onnx
from fast_dpdfnet.cli import _synthetic_noisy_speech_16k


def _snr_db(est: np.ndarray, ref: np.ndarray) -> float:
    return float(10.0 * np.log10(np.sum(ref * ref) / (np.sum((est - ref) ** 2) + 1e-12)))


@pytest.fixture(scope="session")
def baseline_onnx_path() -> Path:
    local_override = os.environ.get("FAST_DPDFNET_TEST_BASELINE_ONNX")
    if local_override and Path(local_override).is_file():
        return Path(local_override)
    return resolve_upstream_onnx("baseline")


def test_t1_fp32_and_qint8_parity(baseline_onnx_path: Path, tmp_path: Path) -> None:
    p_fp32 = optimize_t1_onnx(baseline_onnx_path, tmp_path / "t1_fp32.onnx", quantize_qint8=False)
    p_qint8 = optimize_t1_onnx(baseline_onnx_path, tmp_path / "t1_qint8.onnx", quantize_qint8=True)

    # Selective per-channel QInt8 must shrink model size by > 60% (8.4 MB -> ~2.8 MB)
    assert p_qint8.stat().st_size < p_fp32.stat().st_size * 0.40

    pcm16k = _synthetic_noisy_speech_16k(duration_s=2.0)
    from fast_dpdfnet.cli import _run_reference_t1_16k

    _, ref = _run_reference_t1_16k(baseline_onnx_path, pcm16k)
    _, got_fp32 = _run_reference_t1_16k(p_fp32, pcm16k)
    _, got_qint8 = _run_reference_t1_16k(p_qint8, pcm16k)

    assert np.max(np.abs(got_fp32 - ref)) < 5e-5
    assert _snr_db(got_fp32, ref) > 105.0
    assert _snr_db(got_qint8, ref) > 25.0


def test_seq_bt_chunk_invariance_and_multistream_isolation(baseline_onnx_path: Path, tmp_path: Path) -> None:
    bt_path = export_batched_baseline(baseline_onnx_path, tmp_path / "bt_fp32.onnx", pad8_simd=True)
    engine = FastDPDFNet(bt_path, intra_op_threads=1)

    base_speech = _synthetic_noisy_speech_16k(duration_s=1.6)[: 160 * 160]
    tracks = [
        np.roll(base_speech * (0.4 + 0.15 * i), shift=i * 1200).astype(np.float32)
        for i in range(4)
    ]

    # 1. Chunk-size invariance: T=1 (10ms) vs T=4 (40ms) vs T=10 (100ms) must match to float32 precision
    def run_single(track: np.ndarray, chunk_t: int) -> np.ndarray:
        st = engine.create_stream()
        parts = []
        step = chunk_t * 160
        for pos in range(0, len(track), step):
            parts.append(engine.process_chunk(track[pos : pos + step], st, sample_rate=16000))
        return np.concatenate(parts)

    out_t1 = run_single(tracks[0], chunk_t=1)
    out_t4 = run_single(tracks[0], chunk_t=4)
    out_t10 = run_single(tracks[0], chunk_t=10)

    from fast_dpdfnet.cli import _run_reference_t1_16k

    _, upstream = _run_reference_t1_16k(baseline_onnx_path, tracks[0])
    assert np.max(np.abs(out_t10 - upstream)) < 5e-5
    assert _snr_db(out_t10, upstream) > 105.0

    assert np.max(np.abs(out_t4 - out_t1)) < 1e-5
    assert np.max(np.abs(out_t10 - out_t1)) < 1e-5
    assert _snr_db(out_t4, out_t1) > 105.0
    assert _snr_db(out_t10, out_t1) > 105.0

    # 2. Dynamic multi-stream batching isolation: running 4 streams together (and changing batch membership mid-stream)
    # must match each stream's isolated B=1 output with zero cross-talk
    isolated_refs = [run_single(tr, chunk_t=4) for tr in tracks]
    states = [engine.create_stream() for _ in range(4)]
    batched_parts = [[] for _ in range(4)]
    step = 4 * 160

    for idx, pos in enumerate(range(0, len(tracks[0]), step)):
        if idx % 2 == 0:
            batch_in = np.stack([tr[pos : pos + step] for tr in tracks], axis=0)
            batch_out = engine.process_batch(batch_in, states, sample_rate=16000)
            for b in range(4):
                batched_parts[b].append(batch_out[b])
        else:
            for subset in ([0, 2], [1, 3]):
                sub_in = np.stack([tracks[b][pos : pos + step] for b in subset], axis=0)
                sub_states = [states[b] for b in subset]
                sub_out = engine.process_batch(sub_in, sub_states, sample_rate=16000)
                for local_i, b in enumerate(subset):
                    batched_parts[b].append(sub_out[local_i])

    for b in range(4):
        got_b = np.concatenate(batched_parts[b])
        assert np.max(np.abs(got_b - isolated_refs[b])) < 1e-5
        assert _snr_db(got_b, isolated_refs[b]) > 105.0


def test_8khz_audio_enhance_and_qint8_bt(baseline_onnx_path: Path, tmp_path: Path) -> None:
    bt_q = export_batched_baseline(baseline_onnx_path, tmp_path / "bt_t4_qint8.onnx", pad8_simd=True, fixed_t_qint8=4)
    bt_f = export_batched_baseline(baseline_onnx_path, tmp_path / "bt_fp32.onnx", pad8_simd=True)

    eng_f = FastDPDFNet(bt_f)
    eng_q = FastDPDFNet(bt_q)

    # Downsample synthetic speech to 8 kHz
    speech16k = _synthetic_noisy_speech_16k(duration_s=2.0)
    sig8k = speech16k[::2].copy()

    out8k_f = eng_f.enhance(sig8k, sample_rate=8000, output_sample_rate=8000)
    out8k_q = eng_q.enhance(sig8k, sample_rate=8000, output_sample_rate=8000)

    assert out8k_f.shape == sig8k.shape
    assert out8k_q.shape == sig8k.shape
    assert _snr_db(out8k_q, out8k_f) > 25.0


def test_dprnn_family_t1_optimizer(tmp_path: Path) -> None:
    dpdf4_env = os.environ.get("FAST_DPDFNET_TEST_DPDFNET4_ONNX", "")
    if not dpdf4_env or not Path(dpdf4_env).is_file():
        pytest.skip("Optional dpdfnet4 local checkpoint not provided")

    src = Path(dpdf4_env)
    opt = optimize_t1_onnx(src, tmp_path / "dpdfnet4_t1_fp32.onnx", quantize_qint8=False)

    s_ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    s_opt = ort.InferenceSession(str(opt), providers=["CPUExecutionProvider"])
    meta = s_ref.get_modelmeta().custom_metadata_map
    st_size = int(meta["state_size"])

    rng = np.random.default_rng(9)
    specs = rng.standard_normal((25, 1, 1, 161, 2), dtype=np.float32) * 2.0
    st1 = np.zeros((st_size,), dtype=np.float32)
    st2 = np.zeros((st_size,), dtype=np.float32)
    for sp in specs:
        y1, st1 = s_ref.run(None, {"spec": sp, "state_in": st1})
        y2, st2 = s_opt.run(None, {"spec": sp, "state_in": st2})
    assert np.max(np.abs(y2 - y1)) < 5e-5
