"""Analytical ternary weight compiler for ssd-silicon-guard.

Compiles Soft-TCAM header grammars, differential state-transition gates,
causal integer attention, Walsh-Hadamard periodic stride wavelets, and
recurrent carry accumulation into 363,520 ternary weights (90,880 bytes).

Emits binary packed weights (c_engine/weights.bin) and a freestanding C11
header (c_engine/weights_blob.h).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from compiler.signatures import HEADER_BITS, NUM_SIGNATURES, SIGNATURE_BANK

SEQ_LEN = 128
D_IN = 1060
L1_OUT = 256
TELEM_DIM = 36
L2_IN = L1_OUT + TELEM_DIM
L2_OUT = 128

ATTN_HEADS = 4
HEAD_DIM = 16
ATTN_DIM = ATTN_HEADS * HEAD_DIM
RES_DIM = 32
CONV_IN_CHANNELS = 48
CONV_OUT_CHANNELS = 16
CONV_KERNEL = 16
L3_OUT = ATTN_DIM + RES_DIM + CONV_OUT_CHANNELS

POOL_DIM = 128
CARRY_DIM = 16
L4_IN = POOL_DIM + CARRY_DIM
L4_HID = 64
L4_OUT = 8

TOTAL_TRITS = 363_520
TOTAL_PACKED_BYTES = 90_880

LUT_SIZE = 256
LUT_MIN_LOGIT = -256
LUT_STEP_SHIFT = 1

T_ENT_OLD_30 = 256
T_ENT_OLD_55 = 257
T_ENT_OLD_72 = 258
T_ENT_OLD_785 = 259

T_ENT_NEW_30 = 260
T_ENT_NEW_55 = 261
T_ENT_NEW_72 = 262
T_ENT_NEW_785 = 263

T_DENT_05 = 264
T_DENT_15 = 265
T_DENT_30 = 266
T_DENT_50 = 267

T_UNIF_0 = 268
T_UNIF_1 = 269
T_UNIF_2 = 270
T_UNIF_3 = 271

T_IS_READ = 272
T_IS_WRITE = 273
T_IS_TRIM = 274
T_IS_WRITE_ZEROES = 275
T_IS_FORMAT_SANITIZE = 276

T_OLD_ERASED = 277
T_OLD_ALL_ZERO = 278
T_HIGH_ENT_TAIL_NEW = 279
T_LBA_HASH_0 = 280

T_OLD_REPEAT_HIGH = 288
T_NEW_REPEAT_LOW = 289
T_IS_COLD_PROTECTED_A = 290
T_IS_COLD_PROTECTED_B = 291

_ALL_OPS = (
    T_IS_READ,
    T_IS_WRITE,
    T_IS_TRIM,
    T_IS_WRITE_ZEROES,
    T_IS_FORMAT_SANITIZE,
)

_SIG_SPARSE_ZERO = 123
_SIG_SPARSE_ONES = 124
_SIG_ALL_ZERO = 126
_SIG_ALL_ERASED = 127
_CARRY_OFFSET = 128


@dataclass
class CompiledNetwork:
    """Compiled integer weights, biases, shifts, routing indices, and LUT."""

    W1: np.ndarray
    b1: np.ndarray
    s1: np.ndarray

    W2: np.ndarray
    b2: np.ndarray
    s2: np.ndarray

    WQ: np.ndarray
    bQ: np.ndarray
    sQ: np.ndarray

    WK: np.ndarray
    bK: np.ndarray
    sK: np.ndarray

    WV: np.ndarray
    bV: np.ndarray
    sV: np.ndarray

    theta_attn: np.ndarray
    s_attn_score: np.ndarray
    s_attn_ctx: np.ndarray

    WO: np.ndarray
    bO: np.ndarray
    sO: np.ndarray

    WR: np.ndarray
    bR: np.ndarray
    sR: np.ndarray

    conv_in_idx: np.ndarray
    W_conv: np.ndarray
    b_conv: np.ndarray
    s_conv: np.ndarray

    s_pool: np.ndarray
    carry_src_idx: np.ndarray
    carry_src_gain: np.ndarray
    carry_src_shift: np.ndarray
    carry_src_cap: np.ndarray

    W4a: np.ndarray
    b4a: np.ndarray
    s4a: np.ndarray

    W4b: np.ndarray
    b4b: np.ndarray

    prob_lut: np.ndarray
    alpha_cal: float
    beta_cal: float


def pack_trits_lsb(trits_flat: np.ndarray) -> np.ndarray:
    """Pack ternary {-1, 0, +1} 1D array into uint8 (4 weights/byte, LSB-first)."""
    trits = np.asarray(trits_flat, dtype=np.int8).ravel()
    assert trits.size % 4 == 0, f"Trit length {trits.size} must be divisible by 4"
    valid = (trits == -1) | (trits == 0) | (trits == 1)
    assert np.all(valid), "Invalid non-ternary weight"

    codes = np.zeros(trits.size, dtype=np.uint8)
    codes[trits == 1] = 1
    codes[trits == -1] = 2

    quads = codes.reshape(-1, 4)
    packed = (
        (quads[:, 0] << 0)
        | (quads[:, 1] << 2)
        | (quads[:, 2] << 4)
        | (quads[:, 3] << 6)
    )
    return packed.astype(np.uint8)


def unpack_trits_lsb(packed: np.ndarray) -> np.ndarray:
    """Bit-exact branchless inverse of pack_trits_lsb."""
    raw = np.asarray(packed, dtype=np.uint8).ravel()
    out = np.empty(raw.size * 4, dtype=np.int8)
    for lane in range(4):
        code = (raw >> (2 * lane)) & 3
        pos = (code & 1).astype(np.int8)
        neg = ((code >> 1) & 1).astype(np.int8)
        out[lane::4] = pos - neg
    return out


def build_default_lut(
    alpha: float = 0.042650, beta: float = -1.086961
) -> np.ndarray:
    """Generate 256-entry uint16 probability LUT over logits [-256, +254] step 2."""
    lut = np.zeros(LUT_SIZE, dtype=np.uint16)
    for idx in range(LUT_SIZE):
        logit_val = LUT_MIN_LOGIT + (idx << LUT_STEP_SHIFT)
        scaled = max(-30.0, min(30.0, alpha * float(logit_val) + beta))
        prob = 1.0 / (1.0 + math.exp(-scaled))
        lut[idx] = int(round(prob * 65535.0))
    return lut


def _compile_layer1() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile Layer 1 Soft-TCAM grammar bank of shape (1060, 256)."""
    W1 = np.zeros((D_IN, L1_OUT), dtype=np.int8)
    b1 = np.zeros(L1_OUT, dtype=np.int32)
    s1 = np.zeros(L1_OUT, dtype=np.uint8)

    for col, spec in enumerate(SIGNATURE_BANK):
        W1[0:HEADER_BITS, col] = spec.weights
        b1[col] = spec.bias
        s1[col] = spec.shift

        col_new = NUM_SIGNATURES + col
        W1[HEADER_BITS : 2 * HEADER_BITS, col_new] = spec.weights
        b1[col_new] = spec.bias
        s1[col_new] = spec.shift

    return W1, b1, s1


def _new_sig_rows(ids: List[int]) -> List[int]:
    return [NUM_SIGNATURES + sig_id for sig_id in ids]


def _require_opcode(W2: np.ndarray, col: int, target_op: int) -> None:
    """Enforce mutually-exclusive opcode with a -256 margin against other ops."""
    for op in _ALL_OPS:
        W2[op, col] = 1 if op == target_op else -1


def _tail_old_families() -> List[List[int]]:
    exec_and_inv = list(range(97, 104))
    exec_and_inv.extend([113, 116])
    exec_and_inv.extend([117, 120])
    return [
        list(range(0, 24)),
        list(range(24, 44)),
        list(range(44, 62)),
        list(range(62, 76)),
        exec_and_inv,
    ]


def _compile_l2_valid_updates(
    W2: np.ndarray, b2: np.ndarray, s2: np.ndarray
) -> None:
    """Populate Group 1 [0..31]: valid in-place structured & container updates."""
    subfams: List[List[int]] = [
        list(range(0, 6)),
        list(range(6, 12)),
        list(range(12, 20)),
        list(range(20, 24)),
        list(range(24, 31)),
        list(range(31, 36)),
        list(range(36, 44)),
        list(range(44, 49)),
        list(range(49, 56)),
        list(range(56, 62)),
        list(range(62, 69)),
        list(range(69, 76)),
        list(range(97, 104)),
        list(range(112, 122)),
    ]

    strict_grammar_gs = {0, 1, 2, 3, 4, 5, 6, 7, 12}
    base_strict_magics = (
        list(range(0, 16))
        + [19, 20, 21]
        + [23]
        + list(range(24, 31))
        + [32, 33, 34]
        + [36, 37, 39]
        + [40, 41, 43]
        + [44, 46, 47]
        + [48]
        + list(range(76, 82))
        + list(range(84, 94))
        + list(range(97, 104))
    )

    new_all_erased = NUM_SIGNATURES + _SIG_ALL_ERASED
    new_sparse_zero = NUM_SIGNATURES + _SIG_SPARSE_ZERO
    new_sparse_ones = NUM_SIGNATURES + _SIG_SPARSE_ONES

    for grp, fam_ids in enumerate(subfams):
        c_even = 2 * grp
        c_odd = 2 * grp + 1
        for col in (c_even, c_odd):
            _require_opcode(W2, col, T_IS_WRITE)
            W2[T_OLD_ERASED, col] = -1
            W2[T_OLD_ALL_ZERO, col] = -1
            W2[T_HIGH_ENT_TAIL_NEW, col] = -1
            W2[T_NEW_REPEAT_LOW, col] = -1
            W2[T_IS_COLD_PROTECTED_A, col] = 1
            W2[T_IS_COLD_PROTECTED_B, col] = 1
            W2[_SIG_ALL_ZERO, col] = -1
            W2[_SIG_ALL_ERASED, col] = -1
            W2[new_all_erased, col] = -1
            W2[fam_ids, col] = 1
            b2[col] = -704
            s2[col] = 1 if grp == 13 else 0

        if grp == 7:
            doc_strict = [44, 46] + [47, 48]
            W2[_new_sig_rows(doc_strict), c_odd] = -1
        elif grp in strict_grammar_gs:
            sub_ids = sorted(set(base_strict_magics) | set(fam_ids) | {75})
            W2[_new_sig_rows(sub_ids), c_odd] = -1
        else:
            W2[new_sparse_zero, c_even] = -1
            W2[new_sparse_zero, c_odd] = -1
            W2[new_sparse_ones, c_even] = -1
            W2[new_sparse_ones, c_odd] = -1
            W2[_new_sig_rows(fam_ids), c_odd] = -1

    arch_ids = list(range(76, 86))
    media_ids = list(range(86, 97))
    for pair_cols, fam_ids in (((28, 29), arch_ids), ((30, 31), media_ids)):
        for col in pair_cols:
            _require_opcode(W2, col, T_IS_WRITE)
            W2[T_OLD_ERASED, col] = -1
            W2[T_OLD_ALL_ZERO, col] = -1
            W2[T_IS_COLD_PROTECTED_A, col] = 1
            W2[T_IS_COLD_PROTECTED_B, col] = 1
            W2[fam_ids, col] = 1
            b2[col] = -576
            s2[col] = 0
        W2[_new_sig_rows(fam_ids), pair_cols[1]] = -1


def _compile_l2_annihilation(
    W2: np.ndarray, b2: np.ndarray, s2: np.ndarray
) -> None:
    """Populate Group 2 [32..63]: structural annihilation & structure collapse."""
    all_valid_new = _new_sig_rows(list(range(0, 112)))
    flagship_old_sigs = (
        [0, 2, 6, 20]
        + [24, 25, 31]
        + [36, 44, 46]
        + [53, 64, 97]
        + [112, 85, 86]
    )

    for grp, sig_old in enumerate(flagship_old_sigs):
        col = 32 + grp
        _require_opcode(W2, col, T_IS_WRITE)
        W2[T_OLD_ERASED, col] = -1
        W2[T_OLD_ALL_ZERO, col] = -1
        W2[T_HIGH_ENT_TAIL_NEW, col] = 1
        W2[T_IS_COLD_PROTECTED_A, col] = 1
        W2[_SIG_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ERASED, col] = -1
        W2[sig_old, col] = 1
        W2[all_valid_new, col] = -1
        b2[col] = -576
        s2[col] = 0

    ent72_flagship_sigs = [0, 20, 24] + [31, 44, 64]
    for idx, sig_old in enumerate(ent72_flagship_sigs):
        col = 48 + idx
        _require_opcode(W2, col, T_IS_WRITE)
        W2[T_OLD_ERASED, col] = -1
        W2[T_OLD_ALL_ZERO, col] = -1
        W2[T_ENT_NEW_72, col] = 1
        W2[T_IS_COLD_PROTECTED_A, col] = 1
        W2[_SIG_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ERASED, col] = -1
        W2[sig_old, col] = 1
        W2[all_valid_new, col] = -1
        b2[col] = -576
        s2[col] = 0

    compressed_old = list(range(76, 97))
    for idx, oslice in enumerate(_tail_old_families()):
        c_even = 54 + 2 * idx
        c_odd = 54 + 2 * idx + 1
        for col in (c_even, c_odd):
            _require_opcode(W2, col, T_IS_WRITE)
            W2[T_OLD_ERASED, col] = -1
            W2[T_OLD_ALL_ZERO, col] = -1
            W2[T_IS_COLD_PROTECTED_A, col] = 1
            W2[T_IS_COLD_PROTECTED_B, col] = 1
            W2[T_OLD_REPEAT_HIGH, col] = 1

            W2[_SIG_ALL_ZERO, col] = -1
            W2[_SIG_ALL_ERASED, col] = -1
            W2[oslice, col] = 1
            W2[compressed_old, col] = -1
            s2[col] = 1

        b2[c_even] = -640
        W2[T_NEW_REPEAT_LOW, c_odd] = -1
        b2[c_odd] = -704


def _compile_l2_fresh_and_crypto(
    W2: np.ndarray, b2: np.ndarray, s2: np.ndarray
) -> None:
    """Populate Group 3 [64..75] (fresh streams) and Group 4 [76..83] (disk crypto)."""
    zip_pak_ids = [46, 82] + [84, 85]
    lsm_col_ids = [36, 37] + [39, 40]
    media_ids = [86, 87, 89] + list(range(91, 95))
    archive_sets = [
        (list(range(76, 82)), -394),
        (zip_pak_ids, -402),
        (lsm_col_ids, -412),
        (media_ids, -396),
    ]
    degenerate_new = _new_sig_rows(
        [_SIG_SPARSE_ZERO, _SIG_SPARSE_ONES, _SIG_ALL_ZERO] + [_SIG_ALL_ERASED]
    )

    for idx, (mset, b_arch) in enumerate(archive_sets):
        for col, old_flag in ((64 + idx, T_OLD_ERASED), (68 + idx, T_OLD_ALL_ZERO)):
            _require_opcode(W2, col, T_IS_WRITE)
            W2[old_flag, col] = 1
            W2[_new_sig_rows(mset), col] = 1
            W2[degenerate_new, col] = -1
            b2[col] = b_arch
            s2[col] = 0

    for col, old_flag in ((72, T_OLD_ERASED), (73, T_OLD_ALL_ZERO)):
        _require_opcode(W2, col, T_IS_WRITE)
        W2[old_flag, col] = 1
        W2[T_ENT_NEW_72, col] = 1
        b2[col] = -416

    verified_containers = (
        list(range(36, 41))
        + [46]
        + list(range(76, 96))
        + list(range(104, 112))
    )
    verified_new = _new_sig_rows(verified_containers)
    for col, old_flag in ((74, T_OLD_ERASED), (75, T_OLD_ALL_ZERO)):
        _require_opcode(W2, col, T_IS_WRITE)
        W2[old_flag, col] = 1
        W2[T_HIGH_ENT_TAIL_NEW, col] = 1
        W2[verified_new, col] = -1
        b2[col] = -416
        s2[col] = 4

    crypto_groups = [
        [104, 105],
        [106, 110],
        [107, 108],
        [109, 111],
    ]
    for idx, cg in enumerate(crypto_groups):
        col_new = 76 + idx
        _require_opcode(W2, col_new, T_IS_WRITE)
        W2[_new_sig_rows(cg), col_new] = 1
        b2[col_new] = -320

        col_old = 80 + idx
        _require_opcode(W2, col_old, T_IS_WRITE)
        W2[cg, col_old] = 1
        b2[col_old] = -320


def _make_opcode_gated_pair(
    W2: np.ndarray,
    b2: np.ndarray,
    s2: np.ndarray,
    c_even: int,
    c_odd: int,
    target_op: int,
    oslice: List[int],
    shift_val: int,
) -> None:
    """Encode exact algebraic (even, odd) opcode + cold cancellation pair."""
    other_ops = [op for op in _ALL_OPS if op != target_op]
    for col in (c_even, c_odd):
        W2[other_ops, col] = -1
        W2[T_OLD_ERASED, col] = -1
        W2[T_OLD_ALL_ZERO, col] = -1
        W2[T_IS_COLD_PROTECTED_B, col] = 1
        W2[_SIG_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ERASED, col] = -1
        W2[oslice, col] = 1
        s2[col] = shift_val

    b2[c_even] = -448
    W2[target_op, c_odd] = -1
    W2[T_IS_COLD_PROTECTED_A, c_odd] = -1
    b2[c_odd] = -448


def _compile_l2_mimicry_and_wipes(
    W2: np.ndarray,
    b2: np.ndarray,
    s2: np.ndarray,
    non_zero_magics: List[int],
) -> None:
    """Populate Group 5 [84..99] (mimicry/tail) and Group 6 [100..111] (wipes)."""
    for col in range(84, 90):
        _require_opcode(W2, col, T_IS_WRITE)
        W2[T_OLD_ERASED, col] = -1
        W2[T_OLD_ALL_ZERO, col] = -1
        W2[T_HIGH_ENT_TAIL_NEW, col] = 1
        W2[T_IS_COLD_PROTECTED_A, col] = 1
        W2[_SIG_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ERASED, col] = -1
        b2[col] = -576

    spoof_sig_ids = [86, 46, 44] + [_SIG_ALL_ZERO, 112, 118]
    for offset, sig_id in enumerate(spoof_sig_ids):
        W2[NUM_SIGNATURES + sig_id, 84 + offset] = 1

    compressed_old = list(range(76, 97))
    for idx, oslice in enumerate(_tail_old_families()):
        c_even = 90 + 2 * idx
        c_odd = 90 + 2 * idx + 1
        for col in (c_even, c_odd):
            _require_opcode(W2, col, T_IS_WRITE)
            W2[T_OLD_ERASED, col] = -1
            W2[T_OLD_ALL_ZERO, col] = -1
            W2[T_IS_COLD_PROTECTED_A, col] = 1
            W2[T_IS_COLD_PROTECTED_B, col] = 1
            W2[_SIG_ALL_ZERO, col] = -1
            W2[_SIG_ALL_ERASED, col] = -1
            W2[oslice, col] = 1
            W2[compressed_old, col] = -1
            s2[col] = 1
        b2[c_even] = -576
        W2[T_HIGH_ENT_TAIL_NEW, c_odd] = -1
        b2[c_odd] = -640

    for col in (100, 101):
        _require_opcode(W2, col, T_IS_FORMAT_SANITIZE)
        b2[col] = -193
        s2[col] = 0

    primary_victim_magics = (
        [0, 2, 4, 6, 7, 9]
        + [10, 12, 15]
        + [20, 22, 24]
        + [25, 31, 34]
        + [36, 39, 44]
        + [46, 47, 49]
        + [51, 53, 62]
        + [64, 69]
        + [97, 98]
    )
    fs_db_trim = list(range(0, 36)) + list(range(39, 44))
    wz_targets = sorted(set(list(range(0, 44)) + primary_victim_magics))

    _make_opcode_gated_pair(W2, b2, s2, 102, 103, T_IS_TRIM, fs_db_trim, 2)
    _make_opcode_gated_pair(
        W2, b2, s2, 104, 105, T_IS_TRIM, list(range(44, 122)), 2
    )
    _make_opcode_gated_pair(W2, b2, s2, 106, 107, T_IS_TRIM, [36, 37, 38], 1)
    _make_opcode_gated_pair(
        W2, b2, s2, 108, 109, T_IS_WRITE_ZEROES, wz_targets, 2
    )

    new_zero_hdr = NUM_SIGNATURES + _SIG_ALL_ZERO
    new_non_zero = _new_sig_rows(non_zero_magics)
    for col in (110, 111):
        _require_opcode(W2, col, T_IS_WRITE)
        W2[T_OLD_ERASED, col] = -1
        W2[T_OLD_ALL_ZERO, col] = -1
        W2[T_HIGH_ENT_TAIL_NEW, col] = -1
        W2[T_IS_COLD_PROTECTED_A, col] = 1
        W2[_SIG_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ERASED, col] = -1
        W2[new_zero_hdr, col] = 1
        W2[new_non_zero, col] = -1
        b2[col] = -577
        s2[col] = 0


def _compile_l2_passthrough(
    W2: np.ndarray, b2: np.ndarray, s2: np.ndarray
) -> None:
    """Populate Group 7 [112..127]: kinematic opcodes, LBA hash, and old families."""
    W2[T_IS_READ, 112] = 1
    b2[112] = 64
    s2[112] = 1

    W2[T_IS_WRITE, 113] = 1
    b2[113] = 64
    s2[113] = 1

    W2[T_IS_TRIM, 114] = 1
    W2[T_IS_COLD_PROTECTED_A, 114] = 1
    b2[114] = 0
    s2[114] = 1

    for bit_idx in range(8):
        col = 115 + bit_idx
        W2[T_LBA_HASH_0 + bit_idx, col] = 1
        b2[col] = 64
        s2[col] = 1

    coarse_old = [
        list(range(0, 24)),
        list(range(24, 44)),
        list(range(44, 76)) + list(range(112, 118)),
        list(range(76, 97)),
        list(range(97, 104)) + list(range(118, 122)),
    ]
    for idx, oids in enumerate(coarse_old):
        col = 123 + idx
        W2[T_OLD_ERASED, col] = -1
        W2[T_OLD_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ZERO, col] = -1
        W2[_SIG_ALL_ERASED, col] = -1
        W2[oids, col] = 1
        b2[col] = -128
        s2[col] = 0


def _compile_layer2() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile Layer 2 differential state-transition gates of shape (292, 128)."""
    W2 = np.zeros((L2_IN, L2_OUT), dtype=np.int8)
    b2 = np.zeros(L2_OUT, dtype=np.int32)
    s2 = np.zeros(L2_OUT, dtype=np.uint8)

    zero_hdr_bip = np.full(HEADER_BITS, -1, dtype=np.int32)
    non_zero_magics = [
        spec.sig_id
        for spec in SIGNATURE_BANK[:112]
        if (int(zero_hdr_bip @ spec.weights.astype(np.int32)) + spec.bias) <= 0
    ]

    _compile_l2_valid_updates(W2, b2, s2)
    _compile_l2_annihilation(W2, b2, s2)
    _compile_l2_fresh_and_crypto(W2, b2, s2)
    _compile_l2_mimicry_and_wipes(W2, b2, s2, non_zero_magics)
    _compile_l2_passthrough(W2, b2, s2)
    return W2, b2, s2


def _compile_l3_heads_rmw_and_archiver(
    WQ: np.ndarray,
    bQ: np.ndarray,
    WK: np.ndarray,
    bK: np.ndarray,
    WV: np.ndarray,
    WO: np.ndarray,
) -> None:
    """Configure Head 1 [0..15] (RMW hash) and Head 2 [16..31] (archiver context)."""
    for bit_idx in range(8):
        pos_rail = 2 * bit_idx
        neg_rail = 2 * bit_idx + 1
        hash_col = 115 + bit_idx

        WQ[113, pos_rail] = 1
        WQ[hash_col, pos_rail] = 1
        bQ[pos_rail] = -64

        WK[112, pos_rail] = 1
        WK[hash_col, pos_rail] = 1
        bK[pos_rail] = -64

        WQ[113, neg_rail] = 1
        WQ[hash_col, neg_rail] = -1
        bQ[neg_rail] = 0

        WK[112, neg_rail] = 1
        WK[hash_col, neg_rail] = -1
        bK[neg_rail] = 0

    for col in range(4):
        WV[112, col] = 1
    for fam in range(5):
        WV[123 + fam, 4 + fam] = 1
        WV[112, 9 + fam] = 1

    for col in range(16, 24):
        WQ[114, col] = 1
        WK[64:72, col] = 1
        WV[64:72, col] = 1

    for col in range(24, 32):
        WQ[72, col] = 1
        WQ[73, col] = 1
        WK[64:72, col] = 1
        WV[64:72, col] = 1

    for col in range(32):
        WO[col, col] = 1


def _compile_l3_heads_blast_and_spoof(
    WQ: np.ndarray,
    bQ: np.ndarray,
    WK: np.ndarray,
    bK: np.ndarray,
    WV: np.ndarray,
    WO: np.ndarray,
    bO: np.ndarray,
    sO: np.ndarray,
) -> None:
    """Configure Head 3 [32..47] (blast radius) and Head 4 [48..63] (spoof)."""
    fs_pos = list(range(32, 36)) + list((90, 54))
    db_pos = list(range(36, 39)) + list((92, 56))
    doc_pos = (
        list(range(39, 42))
        + list((94, 96))
        + list((58, 60))
    )
    arch_pos = list((46, 47))
    exec_pos = list((44, 45)) + list((98, 62))
    dest_pos_coarse = [fs_pos, db_pos, doc_pos, arch_pos, exec_pos]

    fs_neg = list((91, 55))
    db_neg = list((93, 57))
    doc_neg = list((95, 97)) + list((59, 61))
    exec_neg = list((99, 63))
    dest_neg_coarse = [fs_neg, db_neg, doc_neg, [], exec_neg]

    for grp in range(5):
        other_pos = [
            ch for other in range(5) if other != grp for ch in dest_pos_coarse[other]
        ]
        other_neg = [
            ch for other in range(5) if other != grp for ch in dest_neg_coarse[other]
        ]
        for rail in (32 + grp, 37 + grp):
            WK[dest_pos_coarse[grp], rail] = 1
            WK[dest_neg_coarse[grp], rail] = -1
            bK[rail] = 0

            WQ[other_pos, rail] = 1
            WQ[other_neg, rail] = -1
            WQ[dest_pos_coarse[grp], rail] = -1
            WQ[dest_neg_coarse[grp], rail] = 1
            bQ[rail] = 0

            WV[dest_pos_coarse[grp], rail] = 1
            WV[dest_neg_coarse[grp], rail] = -1

    for col in range(32, 40):
        WO[32:42, col] = 1
        sO[col] = 1
    for col in range(40, 48):
        WO[32:37, col] = 1
        bO[col] = -20

    spoof_channels = list(range(84, 90))
    for s_idx, ch_spoof in enumerate(spoof_channels):
        WQ[ch_spoof, 48 + s_idx] = 1
        WK[ch_spoof, 48 + s_idx] = 1
        WV[ch_spoof, 48 + s_idx] = 1

    for grp in range(5):
        dim = 54 + grp
        WQ[spoof_channels, dim] = 1
        WQ[123 + grp, dim] = -1
        WK[123 + grp, dim] = 1
        WV[123 + grp, dim] = 1

    for col in range(59, 64):
        WV[spoof_channels, col] = 1

    WO[48:64, 48:64] = 1
    sO[48:64] = 1


def _compile_l3_residual(WR: np.ndarray, sR: np.ndarray) -> None:
    """Populate Layer 3A residual summary projection WR (128, 32) and shifts sR."""
    valid_pair_ranges = ((0, 4), (4, 7), (7, 14), (14, 16))
    for out_col, (g_start, g_end) in enumerate(valid_pair_ranges):
        for grp in range(g_start, g_end):
            WR[2 * grp, out_col] = 1
            WR[2 * grp + 1, out_col] = -1

    WR[32:36, 4] = 1
    WR[36:39, 5] = 1
    WR[39:48, 6] = 1
    WR[48:54, 7] = 1
    for idx in range(5):
        WR[54 + 2 * idx, 7] = 1
        WR[55 + 2 * idx, 7] = -1
    sR[7] = 1

    for ch in (64, 65, 68):
        WR[ch, 8] = 1
    WR[69, 8] = 1
    WR[[66, 70], 9] = 1
    WR[[67, 71], 10] = 1

    strict_odd_groups = list(range(0, 8)) + [12]
    for grp in strict_odd_groups:
        WR[2 * grp + 1, 11] = 1
    sR[11] = 1

    WR[[74, 75], 12] = 1
    WR[76:80, 13] = 1
    WR[80:84, 14] = 1

    WR[[84, 85], 15] = 1
    WR[86, 16] = 1
    WR[87, 17] = 1
    WR[[88, 89], 18] = 1

    for idx in range(5):
        WR[90 + 2 * idx, 19 + idx] = 1
        WR[90 + 2 * idx + 1, 19 + idx] = -1
        WR[54 + 2 * idx, 19 + idx] = 1
        WR[54 + 2 * idx + 1, 19 + idx] = -1

    for col in (24, 25):
        for idx in range(5):
            WR[90 + 2 * idx, col] = 1
            WR[90 + 2 * idx + 1, col] = -1
            WR[54 + 2 * idx, col] = 1
            WR[54 + 2 * idx + 1, col] = -1
        WR[32:54, col] = 1
        sR[col] = 1

    WR[[102, 104], 26] = 1
    WR[[103, 105], 26] = -1
    WR[106, 27] = 1
    WR[107, 27] = -1

    WR[100, 28] = 1
    WR[101, 29] = 1
    WR[108, 30] = 1
    WR[109, 30] = -1
    WR[[110, 111], 31] = 1


def _compile_l3_stride_conv() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Compile Layer 3B Walsh-Hadamard & periodic stride 1D conv bank (16x16x48)."""
    collapse_tail = [56, 57, 58] + [59, 61]
    conv_in_idx = np.array(
        list(range(32, 48))
        + list(range(90, 100))
        + list(range(84, 90))
        + [74, 75]
        + list(range(102, 106))
        + [54, 55]
        + [112, 60, 114]
        + collapse_tail,
        dtype=np.uint8,
    )
    assert conv_in_idx.shape == (CONV_IN_CHANNELS,)

    W_conv = np.zeros(
        (CONV_OUT_CHANNELS, CONV_KERNEL, CONV_IN_CHANNELS), dtype=np.int8
    )
    b_conv = np.zeros(CONV_OUT_CHANNELS, dtype=np.int32)
    s_conv = np.zeros(CONV_OUT_CHANNELS, dtype=np.uint8)

    dest_annih = list(range(0, 16)) + list(range(26, 32))
    dest_even = (
        list(range(16, 26, 2))
        + list((38, 43))
        + list((45, 41))
    )
    dest_odd = (
        list(range(17, 27, 2))
        + list((39, 44))
        + list((46, 47))
    )

    def set_dest_tap(filt: int, lag: int, sign: int) -> None:
        W_conv[filt, lag, dest_annih] = sign
        W_conv[filt, lag, dest_even] = sign
        W_conv[filt, lag, dest_odd] = -sign

    for lag in range(16):
        sign = 1 if (lag % 2 == 0) else -1
        set_dest_tap(0, lag, sign)
        set_dest_tap(1, lag, -sign)

    for lag in range(0, 15, 3):
        set_dest_tap(2, lag, 1)
    for lag in range(1, 16, 3):
        set_dest_tap(2, lag, -1)
        set_dest_tap(3, lag, 1)
    for lag in range(2, 16, 3):
        set_dest_tap(3, lag, -1)

    for lag in range(0, 16, 4):
        set_dest_tap(4, lag, 1)
        set_dest_tap(4, lag + 2, -1)
        set_dest_tap(5, lag + 1, 1)
        set_dest_tap(5, lag + 3, -1)

    w4_wave_a = [1, 1, -1, -1] * 4
    w4_wave_b = [1, -1, -1, 1] * 4
    w8_wave = ([1] * 4 + [-1] * 4) * 2
    w16_wave = [1] * 8 + [-1] * 8

    for lag in range(16):
        set_dest_tap(6, lag, w4_wave_a[lag])
        set_dest_tap(7, lag, w4_wave_b[lag])
        set_dest_tap(10, lag, w8_wave[lag])
        set_dest_tap(11, lag, w16_wave[lag])

    for lag in (0, 8):
        set_dest_tap(8, lag, 1)
        set_dest_tap(8, lag + 4, -1)
        set_dest_tap(9, lag + 1, 1)
        set_dest_tap(9, lag + 5, -1)

    b_conv[0:8] = -16
    b_conv[8:12] = -12
    s_conv[0:12] = 2

    W_conv[12, 2, 40] = 1
    W_conv[12, 1, 32:34] = 1
    W_conv[12, 0, 42] = 1
    b_conv[12] = -132

    W_conv[13, 0, 42] = 1
    W_conv[13, 1:9, 32:34] = 1
    b_conv[13] = -65

    W_conv[14, 0, 42] = 1
    W_conv[14, 8:16, 32:34] = 1
    b_conv[14] = -65

    W_conv[15, :, [34, 36]] = 1
    W_conv[15, :, [35, 37]] = -1
    b_conv[15] = -64
    s_conv[15] = 3

    return conv_in_idx, W_conv, b_conv, s_conv


def _compile_layer3() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compile Layer 3A (causal attention + residual) and Layer 3B (stride conv)."""
    WQ = np.zeros((L2_OUT, ATTN_DIM), dtype=np.int8)
    bQ = np.zeros(ATTN_DIM, dtype=np.int32)
    sQ = np.zeros(ATTN_DIM, dtype=np.uint8)

    WK = np.zeros((L2_OUT, ATTN_DIM), dtype=np.int8)
    bK = np.zeros(ATTN_DIM, dtype=np.int32)
    sK = np.zeros(ATTN_DIM, dtype=np.uint8)

    WV = np.zeros((L2_OUT, ATTN_DIM), dtype=np.int8)
    bV = np.zeros(ATTN_DIM, dtype=np.int32)
    sV = np.zeros(ATTN_DIM, dtype=np.uint8)

    WO = np.zeros((ATTN_DIM, ATTN_DIM), dtype=np.int8)
    bO = np.zeros(ATTN_DIM, dtype=np.int32)
    sO = np.zeros(ATTN_DIM, dtype=np.uint8)

    WR = np.zeros((L2_OUT, RES_DIM), dtype=np.int8)
    bR = np.zeros(RES_DIM, dtype=np.int32)
    sR = np.zeros(RES_DIM, dtype=np.uint8)

    _compile_l3_heads_rmw_and_archiver(WQ, bQ, WK, bK, WV, WO)
    _compile_l3_heads_blast_and_spoof(WQ, bQ, WK, bK, WV, WO, bO, sO)
    _compile_l3_residual(WR, sR)
    conv_in_idx, W_conv, b_conv, s_conv = _compile_l3_stride_conv()

    theta_attn = np.array([30_720, 32, 32] + [64], dtype=np.int32)
    s_attn_score = np.array([5, 2, 3, 3], dtype=np.uint8)
    s_attn_ctx = np.array([6, 4, 4, 4], dtype=np.uint8)

    return (
        WQ, bQ, sQ,
        WK, bK, sK,
        WV, bV, sV,
        WO, bO, sO,
        WR, bR, sR,
        conv_in_idx, W_conv, b_conv, s_conv,
        theta_attn, s_attn_score, s_attn_ctx,
    )


def _compile_l4_pool_and_carry() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Configure sum-pool shifts s_pool and 16-channel recurrent carry parameters."""
    s_pool = np.full(96, 4, dtype=np.uint8)
    s_pool[0:48] = 3

    s_pool[48:52] = 4
    s_pool[52:56] = 3
    s_pool[56:60] = 2
    s_pool[60] = 3
    s_pool[61:63] = 1
    s_pool[63:74] = 2
    s_pool[74:76] = 3
    s_pool[76:79] = 2
    s_pool[79] = 0

    s_pool[80:96] = 2

    carry_tail_idx = (
        list((56, 57, 61))
        + list((62, 93, 73))
        + list((79, 59))
    )
    carry_src_idx = np.array(
        list((72,) * 4) + list((73,) * 4) + carry_tail_idx, dtype=np.uint8
    )
    carry_src_gain = np.array(
        list((10,) * 8) + list((16,) * 4) + list((8, 6, 8, 3)), dtype=np.uint8
    )
    carry_src_shift = np.zeros(CARRY_DIM, dtype=np.uint8)
    carry_src_cap = np.array(
        list((90,) * 8)
        + list((127,) * 4)
        + list((96,))
        + list((127,) * 3),
        dtype=np.uint8,
    )
    return s_pool, carry_src_idx, carry_src_gain, carry_src_shift, carry_src_cap


def _suppress_benign_archiver(W4a: np.ndarray, cols: tuple[int, ...]) -> None:
    """Apply Head-2 archiver, verified archive/SST, and session carry suppression."""
    for col in cols:
        W4a[16:24, col] = -1
        W4a[56:58, col] = -1
        W4a[_CARRY_OFFSET + 8, col] = -1
        W4a[_CARRY_OFFSET + 9, col] = -1


def _compile_l4_hidden() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile Layer 4a feature-to-hidden projection W4a (144, 64), b4a, s4a."""
    W4a = np.zeros((L4_IN, L4_HID), dtype=np.int8)
    b4a = np.zeros(L4_HID, dtype=np.int32)
    s4a = np.zeros(L4_HID, dtype=np.uint8)

    W4a[[48, 50], 0:2] = 1
    W4a[49, 2:4] = 1
    W4a[[57, 75, _CARRY_OFFSET + 9], 4] = 1
    s4a[4] = 1

    W4a[[51, 58], 5] = 1
    W4a[56, 6:8] = 1
    W4a[16:24, 6:8] = 1
    s4a[6:8] = 1
    W4a[[_CARRY_OFFSET + 8, _CARRY_OFFSET + 9], 8] = 1
    s4a[8] = 1

    luks_carry = [_CARRY_OFFSET + 10, _CARRY_OFFSET + 11]
    W4a[[61, 62] + luks_carry, 9:11] = 1
    s4a[9:11] = 1
    W4a[[61, 62, _CARRY_OFFSET + 10], 11] = 1
    s4a[11] = 2

    W4a[72:74, 16:18] = 1
    W4a[0:4, 17] = -1

    for idx in range(5):
        W4a[67 + idx, 18 + idx] = 1
        W4a[52 + min(idx, 3), 18 + idx] = 1
    W4a[67:74, 23:26] = 1
    W4a[52:56, 23:26] = 1
    s4a[23:26] = 1

    W4a[32:40, 26] = 1
    W4a[40:48, 27] = 1
    s4a[26:28] = 1
    W4a[67:72, 28] = 1
    b4a[28] = -16

    W4a[63:67, 29] = 1
    W4a[96:104, 30] = 1
    s4a[30] = 2
    W4a[63:67, 31] = 1
    W4a[96:100, 31] = 1
    s4a[31] = 1

    W4a[80:92, 32:34] = 1
    W4a[72:74, 33] = -1
    s4a[32:34] = 2
    W4a[120:128, 34] = 1
    b4a[34] = -24
    s4a[34] = 2

    sleeper_pos = list(range(12, 16)) + list((35, 36))
    sleeper_neg = list(range(37, 40)) + list(range(58, 61))
    W4a[128:136, sleeper_pos] = 1
    b4a[sleeper_pos] = -40
    s4a[sleeper_pos] = 3
    W4a[128:136, sleeper_neg] = 1
    b4a[sleeper_neg] = -104
    s4a[sleeper_neg] = 3

    W4a[128:136, 40:44] = 1
    b4a[40:44] = -728

    W4a[92:95, 44:47] = 1
    W4a[_CARRY_OFFSET + 12, 44:47] = 1
    _suppress_benign_archiver(W4a, (44, 45, 46))
    b4a[44:47] = -12
    s4a[44:47] = 1

    W4a[74, 47] = 1
    _suppress_benign_archiver(W4a, (47,))
    b4a[47] = -48

    W4a[116:118, 48:52] = 1
    b4a[48:52] = -64
    s4a[48:52] = 1

    W4a[[78, 79], 52:55] = 1
    W4a[[118, 119, _CARRY_OFFSET + 14], 52:55] = 1
    b4a[52:55] = -32

    W4a[[52, 67, 74], 55:58] = 1
    W4a[[79, 95, _CARRY_OFFSET + 14], 55:58] = 1
    _suppress_benign_archiver(W4a, (55, 56, 57))
    b4a[55:58] = -36
    s4a[55:58] = 1

    W4a[[59, 73], 61:64] = 1
    W4a[[_CARRY_OFFSET + 13, _CARRY_OFFSET + 15], 61:64] = 1
    W4a[48:52, 61:64] = -1
    _suppress_benign_archiver(W4a, (61, 62, 63))
    b4a[61:64] = -64

    return W4a, b4a, s4a


def _compile_l4_logits() -> tuple[np.ndarray, np.ndarray]:
    """Compile Layer 4b hidden-to-logit projection W4b (64, 8) and biases b4b."""
    W4b = np.zeros((L4_HID, L4_OUT), dtype=np.int8)
    b4b = np.zeros(L4_OUT, dtype=np.int32)

    W4b[0:2, 0] = 1
    W4b[18:58, 0] = -1
    W4b[61:64, 0] = -1
    b4b[0] = 16

    W4b[2:5, 1] = 1
    W4b[18:58, 1] = -1
    W4b[61:64, 1] = -1
    b4b[1] = 8

    W4b[5:9, 2] = 1
    W4b[18:44, 2] = -1
    b4b[2] = 8

    W4b[9:12, 3] = 1
    b4b[3] = 4

    W4b[16, 4] = 1
    W4b[17, 4] = -1
    W4b[18:32, 4] = 1
    W4b[61:64, 4] = 1
    W4b[11, 4] = -1

    W4b[[32, 34], 5] = 1
    W4b[33, 5] = -1
    W4b[12:16, 5] = 1
    W4b[35:37, 5] = 1
    W4b[37:40, 5] = -1
    W4b[58:61, 5] = -1
    W4b[40:47, 5] = 1
    W4b[61:64, 5] = 1
    W4b[11, 5] = -1

    W4b[47:58, 6] = 1

    W4b[0:9, 7] = -1
    W4b[11, 7] = -1
    W4b[[16, 32, 34], 7] = 1
    W4b[[17, 33], 7] = -1
    W4b[18:32, 7] = 1
    W4b[12:16, 7] = 1
    W4b[35:37, 7] = 1
    W4b[37:40, 7] = -1
    W4b[58:61, 7] = -1
    W4b[40:58, 7] = 1
    W4b[61:64, 7] = 1

    return W4b, b4b


def _compile_layer4() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compile Layer 4 pooling, recurrent carry, and classification head."""
    s_pool, carry_idx, carry_gain, carry_shift, carry_cap = (
        _compile_l4_pool_and_carry()
    )
    W4a, b4a, s4a = _compile_l4_hidden()
    W4b, b4b = _compile_l4_logits()
    return (
        s_pool,
        carry_idx,
        carry_gain,
        carry_shift,
        carry_cap,
        W4a,
        b4a,
        s4a,
        W4b,
        b4b,
    )


def _resolve_calibration(
    alpha_cal: Optional[float], beta_cal: Optional[float]
) -> tuple[float, float]:
    if alpha_cal is not None and beta_cal is not None:
        return alpha_cal, beta_cal

    cal_json = (
        Path(__file__).resolve().parent.parent / "eval" / "evt_calibration.json"
    )
    default_alpha, default_beta = 0.042650, -1.086961
    if cal_json.exists():
        cal_data = json.loads(cal_json.read_text(encoding="utf-8"))
        default_alpha = float(cal_data["alpha_cal"])
        default_beta = float(cal_data["beta_cal"])

    resolved_alpha = default_alpha if alpha_cal is None else alpha_cal
    resolved_beta = default_beta if beta_cal is None else beta_cal
    return resolved_alpha, resolved_beta


def compile_network(
    prob_lut: Optional[np.ndarray] = None,
    alpha_cal: Optional[float] = None,
    beta_cal: Optional[float] = None,
) -> CompiledNetwork:
    """Compile the complete 363,520-trit analytical ternary network."""
    alpha_cal, beta_cal = _resolve_calibration(alpha_cal, beta_cal)
    W1, b1, s1 = _compile_layer1()
    W2, b2, s2 = _compile_layer2()
    (
        WQ, bQ, sQ,
        WK, bK, sK,
        WV, bV, sV,
        WO, bO, sO,
        WR, bR, sR,
        conv_in_idx, W_conv, b_conv, s_conv,
        theta_attn, s_attn_score, s_attn_ctx,
    ) = _compile_layer3()
    (
        s_pool,
        carry_src_idx, carry_src_gain, carry_src_shift, carry_src_cap,
        W4a, b4a, s4a,
        W4b, b4b,
    ) = _compile_layer4()

    if prob_lut is None:
        prob_lut = build_default_lut(alpha=alpha_cal, beta=beta_cal)

    net = CompiledNetwork(
        W1=W1, b1=b1, s1=s1, W2=W2, b2=b2, s2=s2,
        WQ=WQ, bQ=bQ, sQ=sQ, WK=WK, bK=bK, sK=sK, WV=WV, bV=bV, sV=sV,
        theta_attn=theta_attn, s_attn_score=s_attn_score, s_attn_ctx=s_attn_ctx,
        WO=WO, bO=bO, sO=sO, WR=WR, bR=bR, sR=sR,
        conv_in_idx=conv_in_idx, W_conv=W_conv, b_conv=b_conv, s_conv=s_conv,
        s_pool=s_pool, carry_src_idx=carry_src_idx, carry_src_gain=carry_src_gain,
        carry_src_shift=carry_src_shift, carry_src_cap=carry_src_cap,
        W4a=W4a, b4a=b4a, s4a=s4a, W4b=W4b, b4b=b4b,
        prob_lut=prob_lut, alpha_cal=alpha_cal, beta_cal=beta_cal,
    )
    verify_parameter_audit(net)
    return net


def verify_parameter_audit(net: CompiledNetwork) -> Dict[str, int]:
    """Verify exact ternary parameter counts across all layers."""
    l1 = net.W1.size
    l2 = net.W2.size
    l3a = net.WQ.size + net.WK.size + net.WV.size + net.WO.size + net.WR.size
    l3b = net.W_conv.size
    l4 = net.W4a.size + net.W4b.size
    total = l1 + l2 + l3a + l3b + l4

    assert l1 == 271_360, f"L1 mismatch: {l1}"
    assert l2 == 37_376, f"L2 mismatch: {l2}"
    assert l3a == 32_768, f"L3A mismatch: {l3a}"
    assert l3b == 12_288, f"L3B mismatch: {l3b}"
    assert l3a + l3b == 45_056, f"L3 mismatch: {l3a + l3b}"
    assert l4 == 9_728, f"L4 mismatch: {l4}"
    assert total == TOTAL_TRITS, f"Total trit mismatch: {total} != {TOTAL_TRITS}"

    return {
        "layer1_trits": l1,
        "layer2_trits": l2,
        "layer3a_trits": l3a,
        "layer3b_trits": l3b,
        "layer3_trits": l3a + l3b,
        "layer4_trits": l4,
        "total_trits": total,
        "packed_bytes": total // 4,
    }


def serialize_packed_weights(
    net: CompiledNetwork,
) -> tuple[bytes, Dict[str, int]]:
    """Pack all 363,520 ternary weights in output-major order into 90,880 bytes."""
    tensors_out_major = (
        ("W1", net.W1.T),
        ("W2", net.W2.T),
        ("WQ", net.WQ.T),
        ("WK", net.WK.T),
        ("WV", net.WV.T),
        ("WO", net.WO.T),
        ("WR", net.WR.T),
        ("W_conv", net.W_conv),
        ("W4a", net.W4a.T),
        ("W4b", net.W4b.T),
    )

    chunks: List[np.ndarray] = []
    offsets: Dict[str, int] = {}
    cursor = 0
    for name, arr in tensors_out_major:
        offsets[name] = cursor
        flat = np.ascontiguousarray(arr).ravel()
        packed = pack_trits_lsb(flat)
        decoded = unpack_trits_lsb(packed)
        assert np.array_equal(decoded, flat), f"Pack parity failed on {name}"
        chunks.append(packed)
        cursor += packed.size

    assert cursor == TOTAL_PACKED_BYTES, (
        f"Packed byte count {cursor} != {TOTAL_PACKED_BYTES}"
    )
    return np.concatenate(chunks).tobytes(), offsets


def _format_c_scalar(val: int, ctype: str) -> str:
    if ctype == "uint8_t":
        return f"0x{val:02X}u"
    if ctype == "uint16_t":
        return f"0x{val:04X}u"
    return f"-0x{-val:04X}" if val < 0 else f"0x{val:04X}"


def _format_c_array(
    name: str, ctype: str, values: np.ndarray, per_line: int = 10
) -> str:
    flat = [int(v) for v in np.asarray(values).ravel().tolist()]
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for idx in range(0, len(flat), per_line):
        seg = ", ".join(
            _format_c_scalar(val, ctype) for val in flat[idx : idx + per_line]
        )
        comma = "," if (idx + per_line) < len(flat) else ""
        lines.append(f"    {seg}{comma}")
    lines.append("};")
    return "\n".join(lines)


def emit_c_artifacts(
    net: CompiledNetwork,
    bin_path: Path = Path("c_engine/weights.bin"),
    hdr_path: Path = Path("c_engine/weights_blob.h"),
) -> Dict[str, int]:
    """Write binary packed weights.bin and freestanding C11 header weights_blob.h."""
    blob, offsets = serialize_packed_weights(net)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_bytes(blob)

    blob_u8 = np.frombuffer(blob, dtype=np.uint8)
    sections = [
        "/* Generated by compiler/compile_weights.py; do not edit manually. */",
        "#ifndef SSD_GUARD_WEIGHTS_BLOB_H",
        "#define SSD_GUARD_WEIGHTS_BLOB_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define SSD_GUARD_TOTAL_TRITS {TOTAL_TRITS}u",
        f"#define SSD_GUARD_WEIGHTS_BYTES {TOTAL_PACKED_BYTES}u",
        f"#define SSD_GUARD_LUT_MIN_LOGIT ({LUT_MIN_LOGIT})",
        f"#define SSD_GUARD_LUT_STEP_SHIFT {LUT_STEP_SHIFT}u",
        "",
    ]
    for key, off in offsets.items():
        sections.append(f"#define OFFSET_{key.upper()} {off}u")
    sections.append("")

    array_specs = (
        ("SSD_GUARD_WEIGHTS_BLOB", "uint8_t", blob_u8, 10),
        ("SSD_GUARD_B1", "int32_t", net.b1, 8),
        ("SSD_GUARD_S1", "uint8_t", net.s1, 10),
        ("SSD_GUARD_B2", "int32_t", net.b2, 8),
        ("SSD_GUARD_S2", "uint8_t", net.s2, 10),

        ("SSD_GUARD_BQ", "int32_t", net.bQ, 8),
        ("SSD_GUARD_SQ", "uint8_t", net.sQ, 10),
        ("SSD_GUARD_BK", "int32_t", net.bK, 8),
        ("SSD_GUARD_SK", "uint8_t", net.sK, 10),
        ("SSD_GUARD_BV", "int32_t", net.bV, 8),
        ("SSD_GUARD_SV", "uint8_t", net.sV, 10),

        ("SSD_GUARD_THETA_ATTN", "int32_t", net.theta_attn, 4),
        ("SSD_GUARD_S_ATTN_SCORE", "uint8_t", net.s_attn_score, 4),
        ("SSD_GUARD_S_ATTN_CTX", "uint8_t", net.s_attn_ctx, 4),
        ("SSD_GUARD_BO", "int32_t", net.bO, 8),
        ("SSD_GUARD_SO", "uint8_t", net.sO, 10),
        ("SSD_GUARD_BR", "int32_t", net.bR, 8),
        ("SSD_GUARD_SR", "uint8_t", net.sR, 10),

        ("SSD_GUARD_CONV_IN_IDX", "uint8_t", net.conv_in_idx, 10),
        ("SSD_GUARD_B_CONV", "int32_t", net.b_conv, 8),
        ("SSD_GUARD_S_CONV", "uint8_t", net.s_conv, 10),
        ("SSD_GUARD_S_POOL", "uint8_t", net.s_pool, 10),
        ("SSD_GUARD_CARRY_SRC_IDX", "uint8_t", net.carry_src_idx, 10),
        ("SSD_GUARD_CARRY_SRC_GAIN", "uint8_t", net.carry_src_gain, 10),
        ("SSD_GUARD_CARRY_SRC_SHIFT", "uint8_t", net.carry_src_shift, 10),
        ("SSD_GUARD_CARRY_SRC_CAP", "uint8_t", net.carry_src_cap, 10),

        ("SSD_GUARD_B4A", "int32_t", net.b4a, 8),
        ("SSD_GUARD_S4A", "uint8_t", net.s4a, 10),
        ("SSD_GUARD_B4B", "int32_t", net.b4b, 8),
        ("SSD_GUARD_PROB_LUT", "uint16_t", net.prob_lut, 8),
    )

    for name, ctype, arr, per_line in array_specs:
        sections.append(_format_c_array(name, ctype, arr, per_line=per_line))
        sections.append("")

    sections.append("#endif /* SSD_GUARD_WEIGHTS_BLOB_H */")
    sections.append("")
    hdr_path.write_text("\n".join(sections), encoding="utf-8")
    return offsets


def main() -> None:
    net = compile_network()
    audit = verify_parameter_audit(net)
    offsets = emit_c_artifacts(net)
    kb = audit["packed_bytes"] / 1024
    print(
        f"[compile_weights] Compiled {audit['total_trits']:,} ternary weights "
        f"-> {audit['packed_bytes']:,} bytes ({kb:.3f} KB)"
    )
    print(
        f"  L1={audit['layer1_trits']:,} | L2={audit['layer2_trits']:,} | "
        f"L3A={audit['layer3a_trits']:,} | L3B={audit['layer3b_trits']:,} | "
        f"L4={audit['layer4_trits']:,}"
    )
    print(f"  Offsets: {offsets}")


if __name__ == "__main__":
    main()
