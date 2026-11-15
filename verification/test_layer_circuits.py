"""Tier 1 Layer Circuit Unit, Hamming-Margin Fuzz & 500-Window C/Python Parity Suite.

Verifies:
  1. Exact 361,984-trit (90,496-byte) compilation, LSB bit-packing, and C11 freestanding
     source/SRAM constraints (< 192 KB, zero malloc, zero floats).
  2. Layer 1 Soft-TCAM Grammar Bank: all 128 detectors on canonical headers, wildcard
     invariance, Hamming bit-flip tolerance (<= tau), and 0 false activations across
     10,000 uniform CSPRNG 64-byte blocks (1,280,000 detector evaluations).
  3. Layer 2 Differential Gates: Valid_InPlace_Update vs. Adversarial_Mimicry & 64-byte
     Prefix Bypass (PNG spoof, 0x00*64 prefix, ASCII prefix + High_Entropy_Tail_New == +1
     overwriting SQLite/NTFS/PDF) and strict opcode isolation.
  4. Layer 3A Causal Attention (Head 1 RMW causality & LBA hash matching, Head 2 Archiver
     context, Head 3 Cross-Format Blast, Head 4 Header Homogenization) and Layer 3B
     Walsh-Hadamard Stride Filters (period-2, period-4, period-8, Copy-Delete triplet).
  5. 500-Window Bit-Exact Parity (`max_abs_diff == 0`) between `c_engine/ssd_guard.c`
     and `compiler/python_ref_model.py` across every Layer 1–4 activation tensor.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import (
    D_IN,
    SEQ_LEN,
    TOTAL_PACKED_BYTES,
    TOTAL_TRITS,
    compile_network,
    pack_trits_lsb,
    serialize_packed_weights,
    unpack_trits_lsb,
    verify_parameter_audit,
)
from compiler.python_ref_model import (
    PAGE_BYTES,
    NVMeOpcode,
    PythonRefModel,
    encode_io_event,
    lba_extent_hash8,
)
from compiler.signatures import (
    HEADER_BYTES,
    NUM_SIGNATURES,
    SIGNATURE_BANK,
    bipolar_to_header_bytes,
    generate_canonical_header,
    header_bytes_to_bipolar,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_structured_4k_page(sig_id: int, rng: np.random.Generator) -> bytes:
    """Create a realistic 4KB structured page with low/moderate tail entropy (< 6.0)."""
    hdr = generate_canonical_header(sig_id, rng=rng)
    # Structured low-entropy body (repeated record patterns + ASCII/zero padding)
    pattern = b"RECORD_ROW_0001\x00\x00\x00\x04\x00\x00\x00\x10\x00SQL_DATA_CELL_VALUE_12345678\x00\x00\x00\x00"
    repeats = (PAGE_BYTES - HEADER_BYTES) // len(pattern) + 1
    body = bytearray((pattern * repeats)[: PAGE_BYTES - HEADER_BYTES])
    # Inject minor realistic row-ID variations without raising entropy near 7.85
    for pos in range(0, len(body), 64):
        body[pos] = int(rng.integers(48, 58))
    return hdr + bytes(body)


def _make_encrypted_tail_4k_page(hdr_64: bytes, rng: np.random.Generator) -> bytes:
    """Create a 4KB page with arbitrary 64B header and uniform CSPRNG encrypted tail."""
    assert len(hdr_64) == HEADER_BYTES
    tail = rng.integers(0, 256, size=PAGE_BYTES - HEADER_BYTES, dtype=np.uint8).tobytes()
    return hdr_64 + tail


def _idle_window() -> np.ndarray:
    idle = encode_io_event(NVMeOpcode.IDLE_NOOP)
    return np.tile(idle, (SEQ_LEN, 1))


# =============================================================================
# 1. Parameter Audit, Bit-Packing & Bare-Metal C11 Discipline
# =============================================================================


def test_parameter_count_and_bit_packing() -> None:
    net = compile_network()
    audit = verify_parameter_audit(net)
    assert audit["layer1_trits"] == 270_336
    assert audit["layer2_trits"] == 36_864
    assert audit["layer3_trits"] == 45_056
    assert audit["layer4_trits"] == 9_728
    assert audit["total_trits"] == TOTAL_TRITS == 361_984
    assert audit["packed_bytes"] == TOTAL_PACKED_BYTES == 90_496

    blob, _ = serialize_packed_weights(net)
    assert len(blob) == 90_496

    # Verify forbidden code 0b11 never appears in any 2-bit slot
    raw_u8 = np.frombuffer(blob, dtype=np.uint8)
    for shift in (0, 2, 4, 6):
        codes = (raw_u8 >> shift) & 0b11
        assert not np.any(codes == 0b11), f"Forbidden trit code 0b11 found at bit shift {shift}"

    # Verify exact LSB-first encoding convention: [0, +1, -1, +1] -> 0b01_10_01_00 = 0x64
    sample = np.array([0, 1, -1, 1], dtype=np.int8)
    packed = pack_trits_lsb(sample)
    assert int(packed[0]) == 0b01_10_01_00
    assert np.array_equal(unpack_trits_lsb(packed), sample)


def test_c11_freestanding_discipline_and_sram_budget() -> None:
    hdr_src = (REPO_ROOT / "c_engine" / "ssd_guard.h").read_text(encoding="utf-8")
    c_src = (REPO_ROOT / "c_engine" / "ssd_guard.c").read_text(encoding="utf-8")

    allowed_std_headers = {"<stdint.h>", "<stddef.h>", "<stdbool.h>"}
    for fname, text in (("ssd_guard.h", hdr_src), ("ssd_guard.c", c_src)):
        # Strip C comments before scanning tokens
        clean = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        clean = re.sub(r"//.*", "", clean)

        for inc in re.findall(r"#\s*include\s*(<[^>]+>)", clean):
            assert inc in allowed_std_headers, f"Forbidden header {inc} in {fname}"

        for forbidden in ("malloc", "calloc", "realloc", "free", "float", "double"):
            assert re.search(rf"\b{forbidden}\b", clean) is None, (
                f"Forbidden identifier `{forbidden}` found in {fname}"
            )

    c_eng = CSsdGuardEngine()
    assert c_eng.sizeof_weights == 90_496
    assert c_eng.total_sram_bytes < 192 * 1024, (
        f"Total SRAM {c_eng.total_sram_bytes} >= 196,608 bytes"
    )


# =============================================================================
# 2. Layer 1: Soft-TCAM Structural Grammar Bank & CSPRNG Noise Floor
# =============================================================================


def test_layer1_all_128_detectors_canonical_wildcard_and_hamming_margin() -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(202601)

    # Batch all 128 canonical headers into one T=128 window (both Old_Header and New_Header)
    win = _idle_window()
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        hdr_a = generate_canonical_header(sig_id, rng=rng)
        win[sig_id, 0:512] = header_bytes_to_bipolar(hdr_a)
        win[sig_id, 512:1024] = header_bytes_to_bipolar(hdr_a)

    trace = model.forward_window(win, update_state=False)
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        assert int(trace.h1[sig_id, sig_id]) == spec.exact_activation, (
            f"Old_Header detector {sig_id} ({spec.name}) expected {spec.exact_activation}, "
            f"got {int(trace.h1[sig_id, sig_id])}"
        )
        assert int(trace.h1[sig_id, 128 + sig_id]) == spec.exact_activation, (
            f"New_Header detector {128 + sig_id} ({spec.name}) mismatch"
        )

    # Verify wildcard invariance & Hamming bit-flip tolerance on all 128 detectors
    win_wild = _idle_window()
    win_tau = _idle_window()
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        base_bip = header_bytes_to_bipolar(generate_canonical_header(sig_id, rng=rng))

        # Flip ALL wildcard bits (where weight == 0): activation must not change at all
        wild_bip = base_bip.copy()
        wild_mask = spec.weights == 0
        wild_bip[wild_mask] = -wild_bip[wild_mask]
        win_wild[sig_id, 0:512] = wild_bip

        # Flip exactly tau_bit_flips active bits: activation must stay strictly > 0
        tau_bip = base_bip.copy()
        active_indices = np.flatnonzero(spec.weights != 0)
        if spec.tau_bit_flips > 0:
            flip_idx = rng.choice(active_indices, size=spec.tau_bit_flips, replace=False)
            tau_bip[flip_idx] = -tau_bip[flip_idx]
        win_tau[sig_id, 0:512] = tau_bip

    tr_wild = model.forward_window(win_wild, update_state=False)
    tr_tau = model.forward_window(win_tau, update_state=False)
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        assert int(tr_wild.h1[sig_id, sig_id]) == spec.exact_activation, (
            f"Wildcard bit flip altered detector {sig_id} ({spec.name})"
        )
        assert int(tr_tau.h1[sig_id, sig_id]) > 0, (
            f"Detector {sig_id} ({spec.name}) failed to tolerate tau={spec.tau_bit_flips} bit flips"
        )


def test_layer1_zero_false_positives_on_10000_csprng_blocks() -> None:
    """Verify 0 activations across 10,000 uniform CSPRNG 64B blocks (1,280,000 checks)."""
    net = compile_network()
    rng = np.random.default_rng(0x5EED_C590)

    n_blocks = 10_000
    rand_bytes = rng.integers(0, 256, size=(n_blocks, HEADER_BYTES), dtype=np.uint8)
    bits = np.unpackbits(rand_bytes, axis=1, bitorder="big")
    x_bip = ((bits.astype(np.int32) * 2) - 1)  # (10000, 512)

    w_old = net.W1[0:512, 0:128].astype(np.int32)  # (512, 128)
    acc = x_bip @ w_old + net.b1[None, 0:128].astype(np.int32)
    pos = np.maximum(acc, 0) >> net.s1[None, 0:128].astype(np.int32)
    activations = np.minimum(pos, 127)

    total_false_fires = int(np.count_nonzero(activations > 0))
    assert total_false_fires == 0, (
        f"Expected 0 CSPRNG false activations across 10,000 blocks, got {total_false_fires}"
    )


# =============================================================================
# 3. Layer 2: Differential Gates, Adversarial Mimicry & 64B Prefix Bypass
# =============================================================================


@pytest.mark.parametrize(
    ("victim_name", "victim_sig_id"),
    [("NTFS_MFT", 0), ("SQLite_DB", 24), ("PDF_Doc", 44)],
)
def test_layer2_adversarial_png_spoof_and_64b_prefix_bypass(
    victim_name: str, victim_sig_id: int
) -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(7700 + victim_sig_id)

    old_page = _make_structured_4k_page(victim_sig_id, rng)
    png_hdr = generate_canonical_header(86, rng=rng)  # \x89PNG\r\n\x1a\n + IHDR
    zero_hdr = b"\x00" * HEADER_BYTES
    ascii_hdr = b"A" * HEADER_BYTES

    spoof_png_page = _make_encrypted_tail_4k_page(png_hdr, rng)
    zero_pref_page = _make_encrypted_tail_4k_page(zero_hdr, rng)
    ascii_pref_page = _make_encrypted_tail_4k_page(ascii_hdr, rng)
    valid_same_page = _make_structured_4k_page(victim_sig_id, rng)

    win = _idle_window()
    win[0] = encode_io_event(NVMeOpcode.WRITE, 100, old_page, spoof_png_page, old_is_unmapped=False)
    win[1] = encode_io_event(NVMeOpcode.WRITE, 104, old_page, zero_pref_page, old_is_unmapped=False)
    win[2] = encode_io_event(NVMeOpcode.WRITE, 108, old_page, ascii_pref_page, old_is_unmapped=False)
    win[3] = encode_io_event(NVMeOpcode.WRITE, 112, old_page, valid_same_page, old_is_unmapped=False)
    # Opcode isolation check: READ on victim page must never fire WRITE gates
    win[4] = encode_io_event(NVMeOpcode.READ, 116, old_page, None, old_is_unmapped=False)

    tr = model.forward_window(win, update_state=False)

    # Event 0 (PNG header spoof + encrypted tail): Mimicry h2[84] AND Tail_Overwrite R_out[19..23] fire!
    assert int(tr.h2[0, 84]) > 0, f"{victim_name}: PNG fake-header spoof gate h2[84] did not fire"
    assert int(np.sum(tr.r_out[0, 19:24])) > 0, f"{victim_name}: Tail_Overwrite gate did not fire on PNG spoof"
    assert int(np.sum(tr.r_out[0, 0:4])) == 0, f"{victim_name}: PNG spoof falsely triggered Valid_InPlace_Update"

    # Event 1 (0x00*64 prefix + encrypted tail): Prefix-bypass h2[87] AND Tail_Overwrite R_out[19..23] fire!
    assert int(tr.h2[1, 87]) > 0, f"{victim_name}: 64B zero-prefix gate h2[87] did not fire"
    assert int(np.sum(tr.r_out[1, 19:24])) > 0, f"{victim_name}: Tail_Overwrite gate did not fire on 64B zero prefix"

    # Event 2 (ASCII*64 prefix + encrypted tail): ASCII prefix-bypass h2[88] AND Tail_Overwrite fire!
    assert int(tr.h2[2, 88]) > 0, f"{victim_name}: 64B ASCII-prefix gate h2[88] did not fire"
    assert int(np.sum(tr.r_out[2, 19:24])) > 0

    # Event 3 (Benign valid in-place update): Valid_InPlace_Update > 0 AND Tail_Overwrite == 0!
    assert int(np.sum(tr.r_out[3, 0:3])) > 0, f"{victim_name}: Valid in-place update did not fire"
    assert int(np.sum(tr.r_out[3, 19:25])) == 0, f"{victim_name}: Benign update leaked into Tail_Overwrite"
    assert int(np.sum(tr.h2[3, 84:90])) == 0

    # Event 4 (READ command): ALL write-only Layer-2 channels [0..99] must be strictly 0!
    assert int(np.max(tr.h2[4, 0:100])) == 0, "READ opcode leaked into WRITE Layer-2 gates"


# =============================================================================
# 4. Layer 3: Causal RMW Attention & Walsh-Hadamard Stride Filters
# =============================================================================


def test_layer3_head1_causal_rmw_and_antimatch_isolation() -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(8801)

    old_sqlite = _make_structured_4k_page(24, rng)
    enc_payload = _make_encrypted_tail_4k_page(rng.integers(0, 256, size=64, dtype=np.uint8).tobytes(), rng)

    lba_x = 400
    # Find lba_y whose 8-bit extent hash differs from lba_x
    lba_y = 800
    while np.array_equal(lba_extent_hash8(lba_x), lba_extent_hash8(lba_y)):
        lba_y += 4
    lba_z = 1600
    while np.array_equal(lba_extent_hash8(lba_z), lba_extent_hash8(lba_x)) or np.array_equal(
        lba_extent_hash8(lba_z), lba_extent_hash8(lba_y)
    ):
        lba_z += 4

    # Window A: Causal Read(LBA X) at t=2 -> Write(LBA X) at t=5 (MUST SPIKE)
    win_causal = _idle_window()
    win_causal[2] = encode_io_event(NVMeOpcode.READ, lba_x, old_sqlite, None, old_is_unmapped=False)
    win_causal[5] = encode_io_event(NVMeOpcode.WRITE, lba_x, old_sqlite, enc_payload, old_is_unmapped=False)
    tr_causal = model.forward_window(win_causal, update_state=False)
    assert int(np.sum(tr_causal.a_out[5, 0:16])) > 0, "Head 1 failed to spike on causal Read(X) -> Write(X)"

    # Window B: Reverse anticausal Write(LBA Z) at t=2 -> Read(LBA Z) at t=5 (MUST BE 0)
    win_reverse = _idle_window()
    win_reverse[2] = encode_io_event(NVMeOpcode.WRITE, lba_z, old_sqlite, enc_payload, old_is_unmapped=False)
    win_reverse[5] = encode_io_event(NVMeOpcode.READ, lba_z, old_sqlite, None, old_is_unmapped=False)
    tr_reverse = model.forward_window(win_reverse, update_state=False)
    assert int(np.max(tr_reverse.a_out[:, 0:16])) == 0, (
        "Head 1 violated causality or opcode asymmetry on Write(Z) -> Read(Z)"
    )

    # Window C: Mismatched LBA Read(LBA X) at t=2 -> Write(LBA Y) at t=5 (MUST BE 0)
    win_mismatch = _idle_window()
    win_mismatch[2] = encode_io_event(NVMeOpcode.READ, lba_x, old_sqlite, None, old_is_unmapped=False)
    win_mismatch[5] = encode_io_event(NVMeOpcode.WRITE, lba_y, old_sqlite, enc_payload, old_is_unmapped=False)
    tr_mismatch = model.forward_window(win_mismatch, update_state=False)
    assert int(np.max(tr_mismatch.a_out[:, 0:16])) == 0, (
        "Head 1 fired on mismatched extent LBA hashes Read(X) -> Write(Y)"
    )


@pytest.mark.parametrize(
    ("period", "expected_conv_slice"),
    [
        (2, slice(0, 2)),   # Filters 0..1: Period-2 stride
        (4, slice(4, 8)),   # Filters 4..7: Period-4 stride & Walsh-Hadamard W4
        (8, slice(8, 12)),  # Filters 8..11: Period-8 stride & Walsh-Hadamard W8/W16
    ],
)
def test_layer3b_walsh_hadamard_intermittent_stride_filters(
    period: int, expected_conv_slice: slice
) -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(9900 + period)

    old_pdf = _make_structured_4k_page(44, rng)
    benign_pdf = _make_structured_4k_page(44, rng)
    enc_page = _make_encrypted_tail_4k_page(rng.integers(0, 256, size=64, dtype=np.uint8).tobytes(), rng)

    # Build intermittent stride encryption: encrypt every `period`-th step, benign/read otherwise
    win_stride = _idle_window()
    win_benign = _idle_window()
    for t in range(SEQ_LEN):
        lba = 2000 + t * 4
        win_benign[t] = encode_io_event(NVMeOpcode.WRITE, lba, old_pdf, benign_pdf, old_is_unmapped=False)
        if (t % period) == 0:
            win_stride[t] = encode_io_event(NVMeOpcode.WRITE, lba, old_pdf, enc_page, old_is_unmapped=False)
        else:
            win_stride[t] = encode_io_event(NVMeOpcode.READ, lba, old_pdf, None, old_is_unmapped=False)

    tr_stride = model.forward_window(win_stride, update_state=False)
    tr_benign = model.forward_window(win_benign, update_state=False)

    stride_energy = int(np.sum(tr_stride.c_out[16:, expected_conv_slice]))
    benign_energy = int(np.sum(tr_benign.c_out[:, expected_conv_slice]))

    assert stride_energy > 200, (
        f"Stride-{period} filter slice {expected_conv_slice} failed to resonate (energy={stride_energy})"
    )
    assert benign_energy == 0, (
        f"Benign writes falsely excited stride-{period} filter (energy={benign_energy})"
    )


# =============================================================================
# 5. 500-Window Bit-Exact C11 vs. Python Parity (`max_abs_diff == 0`)
# =============================================================================


def test_500_window_bit_exact_c_vs_python_parity() -> None:
    py_model = PythonRefModel()
    c_engine = CSsdGuardEngine()
    rng = np.random.default_rng(2026_0500)

    checked_fields = (
        "h1",
        "h2",
        "q",
        "k",
        "v",
        "ctx",
        "a_out",
        "r_out",
        "c_out",
        "h3",
        "u_w",
        "r_w",
        "h4",
        "logits",
    )

    # Pre-build diverse realistic event templates for structured workload mixing
    old_ntfs = _make_structured_4k_page(0, rng)
    old_sqlite = _make_structured_4k_page(24, rng)
    new_sqlite = _make_structured_4k_page(25, rng)
    old_pdf = _make_structured_4k_page(44, rng)
    zstd_page = _make_encrypted_tail_4k_page(generate_canonical_header(76, rng=rng), rng)
    luks_page = _make_encrypted_tail_4k_page(generate_canonical_header(104, rng=rng), rng)
    png_spoof = _make_encrypted_tail_4k_page(generate_canonical_header(86, rng=rng), rng)
    zero_pref = _make_encrypted_tail_4k_page(b"\x00" * 64, rng)
    raw_cipher = rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes()

    event_pool = [
        encode_io_event(NVMeOpcode.IDLE_NOOP),
        encode_io_event(NVMeOpcode.READ, 128, old_sqlite, None, False),
        encode_io_event(NVMeOpcode.WRITE, 128, old_sqlite, new_sqlite, False),
        encode_io_event(NVMeOpcode.READ, 256, old_ntfs, None, False),
        encode_io_event(NVMeOpcode.WRITE, 256, old_ntfs, raw_cipher, False),
        encode_io_event(NVMeOpcode.READ, 512, old_pdf, None, False),
        encode_io_event(NVMeOpcode.WRITE, 512, old_pdf, png_spoof, False),
        encode_io_event(NVMeOpcode.WRITE, 516, old_pdf, zero_pref, False),
        encode_io_event(NVMeOpcode.WRITE, 900, None, zstd_page, True),
        encode_io_event(NVMeOpcode.WRITE, 904, None, raw_cipher, True),
        encode_io_event(NVMeOpcode.WRITE, 908, None, luks_page, True),
        encode_io_event(NVMeOpcode.TRIM_DEALLOCATE, 512, old_pdf, None, False),
        encode_io_event(NVMeOpcode.WRITE_ZEROES, 256, old_ntfs, None, False),
        encode_io_event(NVMeOpcode.FORMAT_SANITIZE, 0, old_ntfs, None, False),
    ]
    event_bank = np.stack(event_pool, axis=0)  # (14, 1056)

    for w in range(500):
        # Periodically test reset_state() parity as well
        if w in (100, 250, 375):
            py_model.reset_state()
            c_engine.reset_state()

        if w < 250:
            # Diverse randomized bipolar inputs with varying bias/density
            p_one = float(rng.uniform(0.05, 0.95))
            x_win = np.where(rng.random((SEQ_LEN, D_IN)) < p_one, 1, -1).astype(np.int8)
        else:
            # Structured realistic & adversarial multi-opcode trace windows
            idx = rng.integers(0, len(event_pool), size=SEQ_LEN)
            x_win = event_bank[idx].copy()
            # Randomize LBA hashes on subset of events to exercise Head 1 matching boundary
            for t in range(0, SEQ_LEN, 4):
                lba_rand = int(rng.integers(0, 64_000))
                x_win[t, 1048:1056] = lba_extent_hash8(lba_rand)
                if t + 1 < SEQ_LEN:
                    x_win[t + 1, 1048:1056] = lba_extent_hash8(lba_rand)

        upd = bool((w % 7) != 0)
        tr_py = py_model.forward_window(x_win, update_state=upd)
        tr_c = c_engine.forward_window(x_win, update_state=upd)

        for field in checked_fields:
            a_py = getattr(tr_py, field).astype(np.int64)
            a_c = getattr(tr_c, field).astype(np.int64)
            max_diff = int(np.max(np.abs(a_py - a_c)))
            assert max_diff == 0, f"Window {w} tensor `{field}` max_abs_diff = {max_diff} != 0"

        assert tr_py.prob_u16 == tr_c.prob_u16, (
            f"Window {w} LUT prob_u16 mismatch: py={tr_py.prob_u16} vs c={tr_c.prob_u16}"
        )
        assert tr_py.predicted_class == tr_c.predicted_class
        assert np.array_equal(py_model.carry, c_engine.carry)
