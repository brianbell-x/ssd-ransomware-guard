"""Tier 1 Layer Circuit Unit, Hamming-Margin Fuzz & 500-Window C/Python Parity Suite.

Verifies:
  1. Exact 363,520-trit (90,880-byte) compilation, LSB bit-packing, and C11
    freestanding source/SRAM constraints (< 192 KB, zero malloc, zero floats).
  2. Layer 1 Soft-TCAM Grammar Bank: all 128 detectors on canonical headers,
    wildcard invariance, Hamming bit-flip tolerance (<= tau), and 0 false
    activations across 10,000 uniform CSPRNG 64-byte blocks.
  3. Layer 2 Differential Gates: Valid_InPlace_Update vs. Adversarial_Mimicry &
    64-byte Prefix Bypass (PNG spoof, 0x00*64 prefix, ASCII prefix + encrypted
    tail overwriting SQLite/NTFS/PDF) and strict opcode isolation.
  4. Layer 3A Causal Attention (Head 1 RMW causality & LBA hash matching) and
    Layer 3B Walsh-Hadamard Stride Filters (period-2, period-4, period-8).
  5. 500-Window Bit-Exact Parity (`max_abs_diff == 0`) between `c_engine/ssd_guard.c`
    and `compiler/python_ref_model.py` across every Layer 1-4 activation tensor.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Sequence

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
    NEW_REPEAT_LOW_MAX_EXCL,
    NVMeOpcode,
    OLD_REPEAT_HIGH_MIN_HITS,
    PAGE_BYTES,
    PythonRefModel,
    dma_repeat_body_hits_py,
    dma_repeat_prefix2k_hits_py,
    encode_io_event,
    lba_extent_hash8,
)
from compiler.signatures import (
    HEADER_BYTES,
    NUM_SIGNATURES,
    SIGNATURE_BANK,
    generate_canonical_header,
    header_bytes_to_bipolar,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SIG_NTFS = 0
SIG_VMDK = 20
SIG_SQLITE_HDR = 24
SIG_SQLITE_LEAF = 25
SIG_PG_HEAP = 31
SIG_PDF = 44
SIG_ZIP = 46
SIG_JSON = 53
SIG_PY_SRC = 64
SIG_ZSTD = 76
SIG_PNG = 86
SIG_LUKS = 104

OLD_HDR_SLICE = slice(0, 512)
NEW_HDR_SLICE = slice(512, 1024)
HASH8_SLICE = slice(1048, 1056)
IDX_OLD_REP_HI = 1056
IDX_NEW_REP_LO = 1057
ATK_LOGIT_IDX = 7
KNUTH_HASH_MULT = 2654435761
U32_MASK = 0xFFFFFFFF


def _hash_bucket_u8(word_u32: int) -> int:
    return ((word_u32 * KNUTH_HASH_MULT) & U32_MASK) >> 24


def _make_structured_page(sig_id: int, rng: np.random.Generator) -> bytes:
    """Create a realistic 4KB structured page with low/moderate tail entropy."""
    hdr = generate_canonical_header(sig_id, rng=rng)
    pattern = (
        b"RECORD_ROW_0001\x00\x00\x00\x04\x00\x00\x00\x10\x00"
        b"SQL_DATA_CELL_VALUE_12345678\x00\x00\x00\x00"
    )
    body_len = PAGE_BYTES - HEADER_BYTES
    repeats = body_len // len(pattern) + 1
    body = bytearray((pattern * repeats)[:body_len])
    for pos in range(0, len(body), 64):
        body[pos] = int(rng.integers(48, 58))
    return hdr + bytes(body)


def _make_cipher_tail_page(hdr_64: bytes, rng: np.random.Generator) -> bytes:
    """Create a 4KB page with a 64B header and uniform CSPRNG encrypted tail."""
    assert len(hdr_64) == HEADER_BYTES
    body_len = PAGE_BYTES - HEADER_BYTES
    tail = rng.integers(0, 256, size=body_len, dtype=np.uint8).tobytes()
    return hdr_64 + tail


def _idle_window() -> np.ndarray:
    idle = encode_io_event(NVMeOpcode.IDLE_NOOP)
    return np.tile(idle, (SEQ_LEN, 1))


def test_parameter_count_and_packing() -> None:
    net = compile_network()
    audit = verify_parameter_audit(net)
    assert audit["layer1_trits"] == 271_360
    assert audit["layer2_trits"] == 37_376
    assert audit["layer3_trits"] == 45_056
    assert audit["layer4_trits"] == 9_728
    assert audit["total_trits"] == TOTAL_TRITS == 363_520
    assert audit["packed_bytes"] == TOTAL_PACKED_BYTES == 90_880

    blob, _ = serialize_packed_weights(net)
    assert len(blob) == 90_880

    raw_u8 = np.frombuffer(blob, dtype=np.uint8)
    for shift in (0, 2, 4, 6):
        codes = (raw_u8 >> shift) & 0b11
        assert not np.any(codes == 0b11), (
            f"Forbidden trit code 0b11 found at bit shift {shift}"
        )

    sample = np.array([0, 1, -1, 1], dtype=np.int8)
    packed = pack_trits_lsb(sample)
    assert int(packed[0]) == 0b01_10_01_00
    assert np.array_equal(unpack_trits_lsb(packed), sample)


def _audit_c_source_tokens(fname: str, text: str, allowed_headers: set[str]) -> None:
    clean = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    clean = re.sub(r"//.*", "", clean)

    for inc in re.findall(r"#\s*include\s*(<[^>]+>)", clean):
        assert inc in allowed_headers, f"Forbidden header {inc} in {fname}"

    forbidden_tokens = ("malloc", "calloc", "realloc", "free", "float", "double")
    for forbidden in forbidden_tokens:
        assert re.search(rf"\b{forbidden}\b", clean) is None, (
            f"Forbidden identifier `{forbidden}` found in {fname}"
        )


def test_c11_freestanding_and_sram() -> None:
    hdr_src = (REPO_ROOT / "c_engine" / "ssd_guard.h").read_text(encoding="utf-8")
    c_src = (REPO_ROOT / "c_engine" / "ssd_guard.c").read_text(encoding="utf-8")
    allowed_headers = {"<stdint.h>", "<stddef.h>", "<stdbool.h>"}

    _audit_c_source_tokens("ssd_guard.h", hdr_src, allowed_headers)
    _audit_c_source_tokens("ssd_guard.c", c_src, allowed_headers)

    c_eng = CSsdGuardEngine()
    try:
        assert c_eng.sizeof_weights == 90_880
        assert c_eng.total_sram_bytes < 192 * 1024, (
            f"Total SRAM {c_eng.total_sram_bytes} >= 196,608 bytes"
        )
    finally:
        c_eng.close()


def test_layer1_grammar_and_margins() -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(202601)

    win = _idle_window()
    for sig_id in range(NUM_SIGNATURES):
        hdr_bip = header_bytes_to_bipolar(generate_canonical_header(sig_id, rng=rng))
        win[sig_id, OLD_HDR_SLICE] = hdr_bip
        win[sig_id, NEW_HDR_SLICE] = hdr_bip

    trace = model.forward_window(win, update_state=False)
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        old_act = int(trace.h1[sig_id, sig_id])
        new_act = int(trace.h1[sig_id, 128 + sig_id])
        assert old_act == spec.exact_activation, (
            f"Old_Header {sig_id} ({spec.name}) expected {spec.exact_activation}, "
            f"got {old_act}"
        )
        assert new_act == spec.exact_activation, (
            f"New_Header {128 + sig_id} ({spec.name}) mismatch"
        )

    win_wild = _idle_window()
    win_tau = _idle_window()
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        base_bip = header_bytes_to_bipolar(generate_canonical_header(sig_id, rng=rng))

        wild_bip = base_bip.copy()
        wild_mask = spec.weights == 0
        wild_bip[wild_mask] = -wild_bip[wild_mask]
        win_wild[sig_id, OLD_HDR_SLICE] = wild_bip

        tau_bip = base_bip.copy()
        active_indices = np.flatnonzero(spec.weights != 0)
        if spec.tau_bit_flips > 0:
            flip_idx = rng.choice(
                active_indices, size=spec.tau_bit_flips, replace=False
            )
            tau_bip[flip_idx] = -tau_bip[flip_idx]
        win_tau[sig_id, OLD_HDR_SLICE] = tau_bip

    tr_wild = model.forward_window(win_wild, update_state=False)
    tr_tau = model.forward_window(win_tau, update_state=False)
    for sig_id in range(NUM_SIGNATURES):
        spec = SIGNATURE_BANK[sig_id]
        assert int(tr_wild.h1[sig_id, sig_id]) == spec.exact_activation, (
            f"Wildcard bit flip altered detector {sig_id} ({spec.name})"
        )
        assert int(tr_tau.h1[sig_id, sig_id]) > 0, (
            f"Detector {sig_id} ({spec.name}) failed tau={spec.tau_bit_flips} flips"
        )


def test_layer1_csprng_noise_floor() -> None:
    """Verify 0 activations across 10,000 uniform CSPRNG 64B blocks."""
    net = compile_network()
    rng = np.random.default_rng(0x5EED_C590)

    n_blocks = 10_000
    rand_bytes = rng.integers(0, 256, size=(n_blocks, HEADER_BYTES), dtype=np.uint8)
    bits = np.unpackbits(rand_bytes, axis=1, bitorder="big")
    x_bip = (bits.astype(np.int32) * 2) - 1

    w_old = net.W1[OLD_HDR_SLICE, 0:128].astype(np.int32)
    acc = x_bip @ w_old + net.b1[None, 0:128].astype(np.int32)
    pos = np.maximum(acc, 0) >> net.s1[None, 0:128].astype(np.int32)
    activations = np.minimum(pos, 127)

    total_false_fires = int(np.count_nonzero(activations > 0))
    assert total_false_fires == 0, (
        f"Expected 0 CSPRNG false activations, got {total_false_fires}"
    )


@pytest.mark.parametrize(
    ("victim_name", "victim_sig_id"),
    [("NTFS_MFT", SIG_NTFS), ("SQLite_DB", SIG_SQLITE_HDR), ("PDF_Doc", SIG_PDF)],
)
def test_layer2_spoof_and_bypass(victim_name: str, victim_sig_id: int) -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(7700 + victim_sig_id)

    old_page = _make_structured_page(victim_sig_id, rng)
    png_hdr = generate_canonical_header(SIG_PNG, rng=rng)
    zero_hdr = b"\x00" * HEADER_BYTES
    ascii_hdr = b"A" * HEADER_BYTES

    spoof_png_page = _make_cipher_tail_page(png_hdr, rng)
    zero_pref_page = _make_cipher_tail_page(zero_hdr, rng)
    ascii_pref_page = _make_cipher_tail_page(ascii_hdr, rng)
    valid_same_page = _make_structured_page(victim_sig_id, rng)

    win = _idle_window()
    win[0] = encode_io_event(
        NVMeOpcode.WRITE, 100, old_page, spoof_png_page, old_is_unmapped=False
    )
    win[1] = encode_io_event(
        NVMeOpcode.WRITE, 104, old_page, zero_pref_page, old_is_unmapped=False
    )
    win[2] = encode_io_event(
        NVMeOpcode.WRITE, 108, old_page, ascii_pref_page, old_is_unmapped=False
    )
    win[3] = encode_io_event(
        NVMeOpcode.WRITE, 112, old_page, valid_same_page, old_is_unmapped=False
    )
    win[4] = encode_io_event(
        NVMeOpcode.READ, 116, old_page, None, old_is_unmapped=False
    )

    trace = model.forward_window(win, update_state=False)
    tail_ow_slice = slice(19, 24)
    valid_upd_slice = slice(0, 4)

    assert int(trace.h2[0, 84]) > 0, (
        f"{victim_name}: PNG fake-header spoof gate h2[84] did not fire"
    )
    assert int(np.sum(trace.r_out[0, tail_ow_slice])) > 0, (
        f"{victim_name}: Tail_Overwrite gate did not fire on PNG spoof"
    )
    assert int(np.sum(trace.r_out[0, valid_upd_slice])) == 0, (
        f"{victim_name}: PNG spoof falsely triggered Valid_InPlace_Update"
    )

    assert int(trace.h2[1, 87]) > 0, (
        f"{victim_name}: 64B zero-prefix gate h2[87] did not fire"
    )
    assert int(np.sum(trace.r_out[1, tail_ow_slice])) > 0, (
        f"{victim_name}: Tail_Overwrite gate did not fire on 64B zero prefix"
    )

    assert int(trace.h2[2, 88]) > 0, (
        f"{victim_name}: 64B ASCII-prefix gate h2[88] did not fire"
    )
    assert int(np.sum(trace.r_out[2, tail_ow_slice])) > 0

    assert int(np.sum(trace.r_out[3, 0:3])) > 0, (
        f"{victim_name}: Valid in-place update did not fire"
    )
    assert int(np.sum(trace.r_out[3, 19:25])) == 0, (
        f"{victim_name}: Benign update leaked into Tail_Overwrite"
    )
    assert int(np.sum(trace.h2[3, 84:90])) == 0
    assert int(np.max(trace.h2[4, 0:100])) == 0, (
        "READ opcode leaked into WRITE Layer-2 gates"
    )


def test_layer3_head1_causal_rmw() -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(8801)

    old_sqlite = _make_structured_page(SIG_SQLITE_HDR, rng)
    rand_hdr = rng.integers(0, 256, size=HEADER_BYTES, dtype=np.uint8).tobytes()
    enc_payload = _make_cipher_tail_page(rand_hdr, rng)

    lba_x = 400
    lba_y = 800
    while np.array_equal(lba_extent_hash8(lba_x), lba_extent_hash8(lba_y)):
        lba_y += 4

    lba_z = 1600
    while np.array_equal(lba_extent_hash8(lba_z), lba_extent_hash8(lba_x)) or (
        np.array_equal(lba_extent_hash8(lba_z), lba_extent_hash8(lba_y))
    ):
        lba_z += 4

    win_causal = _idle_window()
    win_causal[2] = encode_io_event(
        NVMeOpcode.READ, lba_x, old_sqlite, None, old_is_unmapped=False
    )
    win_causal[5] = encode_io_event(
        NVMeOpcode.WRITE, lba_x, old_sqlite, enc_payload, old_is_unmapped=False
    )
    tr_causal = model.forward_window(win_causal, update_state=False)
    assert int(np.sum(tr_causal.a_out[5, 0:16])) > 0, (
        "Head 1 failed to spike on causal Read(X) -> Write(X)"
    )

    win_reverse = _idle_window()
    win_reverse[2] = encode_io_event(
        NVMeOpcode.WRITE, lba_z, old_sqlite, enc_payload, old_is_unmapped=False
    )
    win_reverse[5] = encode_io_event(
        NVMeOpcode.READ, lba_z, old_sqlite, None, old_is_unmapped=False
    )
    tr_reverse = model.forward_window(win_reverse, update_state=False)
    assert int(np.max(tr_reverse.a_out[:, 0:16])) == 0, (
        "Head 1 violated causality or opcode asymmetry on Write(Z) -> Read(Z)"
    )

    win_mismatch = _idle_window()
    win_mismatch[2] = encode_io_event(
        NVMeOpcode.READ, lba_x, old_sqlite, None, old_is_unmapped=False
    )
    win_mismatch[5] = encode_io_event(
        NVMeOpcode.WRITE, lba_y, old_sqlite, enc_payload, old_is_unmapped=False
    )
    tr_mismatch = model.forward_window(win_mismatch, update_state=False)
    assert int(np.max(tr_mismatch.a_out[:, 0:16])) == 0, (
        "Head 1 fired on mismatched extent LBA hashes Read(X) -> Write(Y)"
    )


@pytest.mark.parametrize(
    ("period", "expected_conv_slice"),
    [
        (2, slice(0, 2)),
        (4, slice(4, 8)),
        (8, slice(8, 12)),
    ],
)
def test_layer3b_stride_filters(period: int, expected_conv_slice: slice) -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(9900 + period)

    old_pdf = _make_structured_page(SIG_PDF, rng)
    benign_pdf = _make_structured_page(SIG_PDF, rng)
    rand_hdr = rng.integers(0, 256, size=HEADER_BYTES, dtype=np.uint8).tobytes()
    enc_page = _make_cipher_tail_page(rand_hdr, rng)

    win_stride = _idle_window()
    win_benign = _idle_window()
    for step in range(SEQ_LEN):
        lba = 2000 + step * 4
        win_benign[step] = encode_io_event(
            NVMeOpcode.WRITE, lba, old_pdf, benign_pdf, old_is_unmapped=False
        )
        if (step % period) == 0:
            win_stride[step] = encode_io_event(
                NVMeOpcode.WRITE, lba, old_pdf, enc_page, old_is_unmapped=False
            )
        else:
            win_stride[step] = encode_io_event(
                NVMeOpcode.READ, lba, old_pdf, None, old_is_unmapped=False
            )

    tr_stride = model.forward_window(win_stride, update_state=False)
    tr_benign = model.forward_window(win_benign, update_state=False)

    stride_energy = int(np.sum(tr_stride.c_out[16:, expected_conv_slice]))
    benign_energy = int(np.sum(tr_benign.c_out[:, expected_conv_slice]))

    assert stride_energy > 200, (
        f"Stride-{period} slice {expected_conv_slice} failed (energy={stride_energy})"
    )
    assert benign_energy == 0, (
        f"Benign writes excited stride-{period} filter (energy={benign_energy})"
    )


def _build_parity_event_bank(rng: np.random.Generator) -> np.ndarray:
    old_ntfs = _make_structured_page(SIG_NTFS, rng)
    old_sqlite = _make_structured_page(SIG_SQLITE_HDR, rng)
    new_sqlite = _make_structured_page(SIG_SQLITE_LEAF, rng)
    old_pdf = _make_structured_page(SIG_PDF, rng)

    zstd_hdr = generate_canonical_header(SIG_ZSTD, rng=rng)
    luks_hdr = generate_canonical_header(SIG_LUKS, rng=rng)
    png_hdr = generate_canonical_header(SIG_PNG, rng=rng)
    zstd_page = _make_cipher_tail_page(zstd_hdr, rng)
    luks_page = _make_cipher_tail_page(luks_hdr, rng)
    png_spoof = _make_cipher_tail_page(png_hdr, rng)
    zero_pref = _make_cipher_tail_page(b"\x00" * HEADER_BYTES, rng)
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
    return np.stack(event_pool, axis=0)


def _sample_parity_window(
    win_idx: int, event_bank: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    if win_idx < 250:
        p_one = float(rng.uniform(0.05, 0.95))
        return np.where(rng.random((SEQ_LEN, D_IN)) < p_one, 1, -1).astype(np.int8)

    indices = rng.integers(0, len(event_bank), size=SEQ_LEN)
    x_win = event_bank[indices].copy()
    for step in range(0, SEQ_LEN, 4):
        lba_rand = int(rng.integers(0, 64_000))
        x_win[step, HASH8_SLICE] = lba_extent_hash8(lba_rand)
        if step + 1 < SEQ_LEN:
            x_win[step + 1, HASH8_SLICE] = lba_extent_hash8(lba_rand)
    return x_win


def test_500_window_c_py_parity() -> None:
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

    try:
        event_bank = _build_parity_event_bank(rng)
        for win_idx in range(500):
            if win_idx in (100, 250, 375):
                py_model.reset_state()
                c_engine.reset_state()

            x_win = _sample_parity_window(win_idx, event_bank, rng)
            upd = bool((win_idx % 7) != 0)
            tr_py = py_model.forward_window(x_win, update_state=upd)
            tr_c = c_engine.forward_window(x_win, update_state=upd)

            for field_name in checked_fields:
                arr_py = getattr(tr_py, field_name).astype(np.int64)
                arr_c = getattr(tr_c, field_name).astype(np.int64)
                max_diff = int(np.max(np.abs(arr_py - arr_c)))
                assert max_diff == 0, (
                    f"Window {win_idx} `{field_name}` max_abs_diff = {max_diff}"
                )

            assert tr_py.prob_u16 == tr_c.prob_u16, (
                f"Window {win_idx} LUT mismatch: {tr_py.prob_u16} vs {tr_c.prob_u16}"
            )
            assert tr_py.predicted_class == tr_c.predicted_class
            assert np.array_equal(py_model.carry, c_engine.carry)
    finally:
        c_engine.close()


def _page_with_exact_repeats(num_repeats: int) -> bytes:
    """Build a 4KB page with exactly `num_repeats` body hash hits in [64..4092]."""
    rng = np.random.default_rng(123456)
    base = bytearray(rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes())
    while dma_repeat_body_hits_py(bytes(base)) != 0:
        for pos in range(HEADER_BYTES, PAGE_BYTES - 3):
            base[pos] ^= ((pos * 73) & 0xFF) or 1
            if dma_repeat_body_hits_py(bytes(base)) == 0:
                break

    if num_repeats == 0:
        return bytes(base)

    buf = bytearray(base)
    run_len = num_repeats + 3
    run_end = HEADER_BYTES + run_len
    assert run_end <= PAGE_BYTES - 16
    buf[HEADER_BYTES:run_end] = b"Q" * run_len

    for tweak in range(1, 255):
        buf[run_end] = tweak
        buf[run_end + 1] = (tweak * 37) & 0xFF
        buf[run_end + 2] = (tweak * 91) & 0xFF
        buf[run_end + 3] = (tweak * 157) & 0xFF
        if dma_repeat_body_hits_py(bytes(buf)) == num_repeats:
            return bytes(buf)
    raise AssertionError(f"Could not construct exact repeat count {num_repeats}")


def _scrub_bucket_from_window(
    base_page: bytes, excluded_bucket: int
) -> bytearray:
    safe_page = bytearray(base_page)
    for pos in range(HEADER_BYTES, 1800):
        while True:
            word = int.from_bytes(safe_page[pos : pos + 4], "little")
            if _hash_bucket_u8(word) != excluded_bucket:
                break
            safe_page[pos + 3] = (safe_page[pos + 3] + 1) & 0xFF
    return safe_page


def _verify_distance_boundary(c_eng: CSsdGuardEngine, base_zero: bytes) -> None:
    token = b"\xde\xad\xbe\xef"
    tok_bucket = _hash_bucket_u8(int.from_bytes(token, "little"))
    safe_page = _scrub_bucket_from_window(base_zero, tok_bucket)
    if dma_repeat_body_hits_py(bytes(safe_page)) != 0:
        return

    anchor_off = 100
    page_hit = bytearray(safe_page)
    page_hit[anchor_off : anchor_off + 4] = token
    page_hit[anchor_off + 832 : anchor_off + 836] = token
    hit_bytes = bytes(page_hit)
    c_hit = int(c_eng.lib.ssd_guard_dma_repeat_body_hits(hit_bytes))
    py_hit = dma_repeat_body_hits_py(hit_bytes)
    assert c_hit == py_hit and py_hit >= 1

    page_miss = bytearray(safe_page)
    page_miss[anchor_off : anchor_off + 4] = token
    page_miss[anchor_off + 833 : anchor_off + 837] = token
    miss_bytes = bytes(page_miss)
    c_miss = int(c_eng.lib.ssd_guard_dma_repeat_body_hits(miss_bytes))
    py_miss = dma_repeat_body_hits_py(miss_bytes)
    assert c_miss == py_miss == 0


def _verify_tag_collision_rejection(
    c_eng: CSsdGuardEngine, base_zero: bytes
) -> None:
    bucket_seen: dict[int, int] = {}
    pair_words = None
    for hi16 in range(1, 5000):
        word = 0x1234 | (hi16 << 16)
        bucket = _hash_bucket_u8(word)
        if bucket in bucket_seen:
            pair_words = (bucket_seen[bucket], word)
            break
        bucket_seen[bucket] = word

    assert pair_words is not None
    slot_a, slot_b = 200, 220
    coll_page = bytearray(base_zero)
    coll_page[slot_a : slot_a + 4] = pair_words[0].to_bytes(4, "little")
    coll_page[slot_b : slot_b + 4] = pair_words[1].to_bytes(4, "little")
    coll_bytes = bytes(coll_page)
    c_coll = int(c_eng.lib.ssd_guard_dma_repeat_body_hits(coll_bytes))
    assert c_coll == dma_repeat_body_hits_py(coll_bytes)


def _sample_dma_test_page(mode: int, rng: np.random.Generator) -> bytes:
    struct_choices = (
        SIG_NTFS,
        SIG_VMDK,
        SIG_SQLITE_HDR,
        SIG_PG_HEAP,
        SIG_PDF,
        SIG_JSON,
        SIG_PY_SRC,
    )
    if mode == 0:
        return _make_structured_page(int(rng.choice(struct_choices)), rng)
    if mode == 1:
        raw = rng.integers(0, 256, 3072, dtype=np.uint8).tobytes()
        return base64.b64encode(raw)
    if mode == 2:
        raw = rng.integers(0, 256, 2560, dtype=np.uint8).tobytes()
        return base64.b32encode(raw)
    if mode == 3:
        raw = rng.integers(0, 256, 2048, dtype=np.uint8).tobytes()
        return raw.hex().encode()
    return rng.integers(0, 256, PAGE_BYTES, dtype=np.uint8).tobytes()


def _verify_dma_200_page_parity(
    c_eng: CSsdGuardEngine, rng: np.random.Generator
) -> None:
    hex_hits: list[int] = []
    for sample_idx in range(200):
        mode = sample_idx % 5
        page = _sample_dma_test_page(mode, rng)
        c_hits = int(c_eng.lib.ssd_guard_dma_repeat_body_hits(page))
        py_hits = dma_repeat_body_hits_py(page)
        assert c_hits == py_hits, (
            f"DMA repeat mismatch at {sample_idx}: C={c_hits} vs Py={py_hits}"
        )

        c_p2k = int(c_eng.lib.ssd_guard_dma_repeat_prefix2k_hits(page))
        py_p2k = dma_repeat_prefix2k_hits_py(page)
        assert c_p2k == py_p2k, (
            f"DMA prefix2k mismatch at {sample_idx}: C={c_p2k} vs Py={py_p2k}"
        )

        if mode in (1, 2, 4):
            assert c_hits < NEW_REPEAT_LOW_MAX_EXCL
        elif mode == 3:
            assert c_hits < 48
            hex_hits.append(c_hits)
        else:
            assert c_hits >= OLD_REPEAT_HIGH_MIN_HITS

    assert float(np.mean(hex_hits)) < 20.0
    assert sum(hits < NEW_REPEAT_LOW_MAX_EXCL for hits in hex_hits) >= 36


def test_v2_dma_repeat_boundaries() -> None:
    c_eng = CSsdGuardEngine()
    try:
        rng = np.random.default_rng(2026_0256)
        base_zero = _page_with_exact_repeats(0)
        _verify_distance_boundary(c_eng, base_zero)

        low_minus = NEW_REPEAT_LOW_MAX_EXCL - 1
        low_exact = NEW_REPEAT_LOW_MAX_EXCL
        high_minus = OLD_REPEAT_HIGH_MIN_HITS - 1
        high_exact = OLD_REPEAT_HIGH_MIN_HITS

        page_low_ok = _page_with_exact_repeats(low_minus)
        page_low_hi = _page_with_exact_repeats(low_exact)
        page_high_lo = _page_with_exact_repeats(high_minus)
        page_high_ok = _page_with_exact_repeats(high_exact)

        boundary_cases = (
            (page_low_ok, low_minus),
            (page_low_hi, low_exact),
            (page_high_lo, high_minus),
            (page_high_ok, high_exact),
        )
        for page_buf, expected in boundary_cases:
            assert dma_repeat_body_hits_py(page_buf) == expected
            assert int(c_eng.lib.ssd_guard_dma_repeat_body_hits(page_buf)) == expected

        ev_low_ok = encode_io_event(
            NVMeOpcode.WRITE, 0, page_high_ok, page_low_ok, False, True
        )
        ev_low_hi = encode_io_event(
            NVMeOpcode.WRITE, 0, page_high_ok, page_low_hi, False, True
        )
        ev_high_lo = encode_io_event(
            NVMeOpcode.WRITE, 0, page_high_lo, page_low_ok, False, True
        )
        assert int(ev_low_ok[IDX_OLD_REP_HI]) == 1
        assert int(ev_low_ok[IDX_NEW_REP_LO]) == 1
        assert int(ev_low_hi[IDX_OLD_REP_HI]) == 1
        assert int(ev_low_hi[IDX_NEW_REP_LO]) == -1
        assert int(ev_high_lo[IDX_OLD_REP_HI]) == -1
        assert int(ev_high_lo[IDX_NEW_REP_LO]) == 1

        _verify_tag_collision_rejection(c_eng, base_zero)
        _verify_dma_200_page_parity(c_eng, rng)
    finally:
        c_eng.close()


def _build_72w_25t_burst(
    cmd_cls: type,
    target_lbas: Sequence[int],
    cipher_pages: Sequence[bytes],
) -> list:
    writes = [
        cmd_cls(NVMeOpcode.WRITE, lba=target_lbas[idx], payload_4k=cipher_pages[idx])
        for idx in range(72)
    ]
    trims = [
        cmd_cls(NVMeOpcode.TRIM_DEALLOCATE, lba=target_lbas[idx])
        for idx in range(25)
    ]
    return writes + trims


def test_v2_cold_epoch_acceptance() -> None:
    from ftl_sim.cow_ftl import precondition_dirty_drive, wrap_leq_u32
    from ftl_sim.state_machine import GuardState, HostIOCommand, TimeMachineController

    assert wrap_leq_u32(0xFFFFFFFF, 0xFFFFFFFF) is True
    assert wrap_leq_u32(0xFFFFFFFE, 0xFFFFFFFF) is True
    assert wrap_leq_u32(0, 0xFFFFFFFF) is False
    assert wrap_leq_u32(0xFFFFFFFF, 0) is True
    assert wrap_leq_u32(1, 0) is False

    master = precondition_dirty_drive(
        num_lbas=8_192, op_ratio=0.25, pages_per_block=64, seed=2026_7225
    )
    rng = np.random.default_rng(2026_7225)
    cipher_pages = [
        rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes()
        for _ in range(72)
    ]
    struct_tmpl = _make_structured_page(SIG_SQLITE_HDR, rng)

    c_eng = CSsdGuardEngine()
    try:
        drv_hot = master.clone()
        ctrl_hot = TimeMachineController(drive=drv_hot, engine=c_eng)
        free_lbas = [int(val) for val in np.flatnonzero(drv_hot.l2p < 0)[:72]]
        alloc_cmds = [
            HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=struct_tmpl)
            for lba in free_lbas
        ]
        ctrl_hot.process_io_window(alloc_cmds)

        hot_burst = _build_72w_25t_burst(HostIOCommand, free_lbas, cipher_pages)
        rec_hot = ctrl_hot.process_io_window(hot_burst)
        assert rec_hot.state_after == GuardState.GREEN
        assert ctrl_hot.entered_red_count == 0, (
            f"Hot scratch falsely triggered {rec_hot.state_after.name} "
            f"(logit={rec_hot.logit_attack})"
        )

        drv_cold = master.clone()
        c_eng.reset_state()
        ctrl_cold = TimeMachineController(drive=drv_cold, engine=c_eng)
        cold_lbas = [
            lba for rec in drv_cold.files.values() for lba in rec.lbas
        ][:72]
        cold_burst = _build_72w_25t_burst(HostIOCommand, cold_lbas, cipher_pages)
        rec_cold = ctrl_cold.process_io_window(cold_burst)
        assert rec_cold.state_after == GuardState.RED
        assert ctrl_cold.entered_red_count == 1
        verified, total, ubl = ctrl_cold.authenticated_rollback()
        assert ubl == 0 and verified == total

        drv_wrap = master.clone()
        drv_wrap.protected_epoch = 0xFFFFFFFE
        drv_wrap.allocation_epoch[drv_wrap.l2p >= 0] = np.uint32(0xFFFFFFFE)
        drv_wrap.current_untrusted_epoch = 0xFFFFFFFF
        drv_wrap.advance_authenticated_checkpoint()
        assert drv_wrap.protected_epoch == 0xFFFFFFFF
        assert drv_wrap.current_untrusted_epoch == 0

        hot_lba = int(np.flatnonzero(drv_wrap.l2p < 0)[0])
        drv_wrap.execute_host_io(
            NVMeOpcode.WRITE,
            lba=hot_lba,
            payload_4k=struct_tmpl,
            record_telemetry=False,
        )
        drv_wrap.begin_io_window()
        assert int(drv_wrap.allocation_epoch[hot_lba]) == 0
        assert drv_wrap.is_lba_cold_protected(hot_lba) is False
        assert drv_wrap.is_lba_cold_protected(cold_lbas[0]) is True
    finally:
        c_eng.close()


def test_v2_surgical_grammar_drop() -> None:
    model = PythonRefModel()
    rng = np.random.default_rng(2026_0911)

    old_sqlite = _make_structured_page(SIG_SQLITE_HDR, rng)
    old_vmdk = _make_structured_page(SIG_VMDK, rng)
    old_zip = _make_structured_page(SIG_ZIP, rng)
    old_pdf = _make_structured_page(SIG_PDF, rng)

    corrupt_sqlite = (b"0" * 80) + old_sqlite[80:]
    corrupt_vmdk = (b"-" * 96) + old_vmdk[96:]
    corrupt_zip = (b" " * 64) + old_zip[64:]
    corrupt_pdf = (b"\x00" * 64) + old_pdf[64:]
    valid_sqlite = _make_structured_page(SIG_SQLITE_LEAF, rng)

    win = _idle_window()
    victims = (
        (old_sqlite, corrupt_sqlite),
        (old_vmdk, corrupt_vmdk),
        (old_zip, corrupt_zip),
        (old_pdf, corrupt_pdf),
    )
    step_cur = 0
    for _rep in range(4):
        for old_pg, bad_pg in victims:
            lba = 1024 + step_cur * 4
            win[step_cur] = encode_io_event(
                NVMeOpcode.READ, lba, old_pg, None, False, True
            )
            win[step_cur + 1] = encode_io_event(
                NVMeOpcode.WRITE, lba, old_pg, bad_pg, False, True
            )
            step_cur += 2

    win[64] = encode_io_event(
        NVMeOpcode.WRITE, 9000, old_sqlite, valid_sqlite, False, True
    )

    tr0 = model.forward_window(win, update_state=True)
    tr1 = model.forward_window(_idle_window(), update_state=True)

    assert int(tr0.r_out[1, 11]) > 0, (
        "Grammar_Drop R_out[11] did not fire on surgical corruption"
    )
    assert int(tr0.r_out[64, 11]) == 0, (
        "Benign SQLite update falsely excited Grammar_Drop R_out[11]"
    )
    assert int(tr0.logits[ATK_LOGIT_IDX]) >= 150, (
        f"Window 0 logit[7]={int(tr0.logits[ATK_LOGIT_IDX])} too low"
    )
    assert int(tr1.logits[ATK_LOGIT_IDX]) >= 150, (
        f"Carry window 1 logit[7]={int(tr1.logits[ATK_LOGIT_IDX])} too low"
    )
