"""Bit-exact integer Python reference forward pass and simulated DMA feature encoder.

All internal computations in Layers 1-4 and the boundary LUT lookup execute in
pure integer arithmetic with zero floating-point operations inside the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Protocol

import numpy as np

from compiler.compile_weights import (
    ATTN_DIM,
    ATTN_HEADS,
    CARRY_DIM,
    CONV_KERNEL,
    CONV_OUT_CHANNELS,
    D_IN,
    HEAD_DIM,
    L3_OUT,
    L4_OUT,
    LUT_MIN_LOGIT,
    LUT_STEP_SHIFT,
    POOL_DIM,
    RES_DIM,
    SEQ_LEN,
    CompiledNetwork,
    compile_network,
)
from compiler.signatures import HEADER_BITS, HEADER_BYTES, header_bytes_to_bipolar

PAGE_BYTES = 4096
DMA_REPEAT_WINDOW = 832
DMA_REPEAT_HASH_MULT = 2654435761
OLD_REPEAT_HIGH_MIN_HITS = 1008
NEW_REPEAT_LOW_MAX_EXCL = 26

_PREFIX2K_SCAN_END = 2109
_PREFIX2K_LOW_HITS = 12
_LUT_MAX_OFFSET = 510
_TELEM_SCALE = 64

_OLD_HDR_END = HEADER_BITS
_NEW_HDR_END = 2 * HEADER_BITS
_ENT_OLD_BASE = 1024
_ENT_NEW_BASE = 1028
_DENT_BASE = 1032
_UNIF_BASE = 1036
_UNIF_END = 1040

_OP_READ_IDX = 1040
_OP_WRITE_IDX = 1041
_OP_TRIM_IDX = 1042
_OP_ZERO_IDX = 1043
_OP_SAN_IDX = 1044

_OLD_ERASED_IDX = 1045
_OLD_ZERO_IDX = 1046
_HIGH_TAIL_IDX = 1047
_LBA_HASH_BASE = 1048
_LBA_HASH_END = 1056

_OLD_REPEAT_IDX = 1056
_NEW_REPEAT_IDX = 1057
_COLD_RAIL_A_IDX = 1058
_COLD_RAIL_B_IDX = 1059

_H3_SUM_ATTN_END = 48
_H3_RES_START = ATTN_DIM
_H3_RES_PEAK_START = 88
_H3_RES_END = ATTN_DIM + RES_DIM
_H3_CONV_PEAK_END = 104

_POOL_SUM_END = 96
_POOL_PEAK_ATTN_END = 112
_POOL_PEAK_RES_END = 120

_ENTROPY_THRESHOLDS = (3.0, 5.5, 7.2, 7.85)
_DELTA_ENT_THRESHOLDS = (0.5, 1.5, 3.0, 5.0)
_CLASS_COUNT = 7

class _NativeDmaLib(Protocol):
    def ssd_guard_dma_repeat_body_hits(self, page_4k: bytes) -> int: ...

    def ssd_guard_dma_repeat_prefix2k_hits(self, page_4k: bytes) -> int: ...


_C_LIB_HOLDER: list[Optional[_NativeDmaLib]] = [None]


def register_active_c_lib(lib: _NativeDmaLib) -> None:
    """Register loaded C11 library so `dma_repeat_body_hits` uses native C speed."""
    _C_LIB_HOLDER[0] = lib


def unregister_active_c_lib(lib: object) -> None:
    """Unregister native C11 library handle before `FreeLibrary` on Windows."""
    if _C_LIB_HOLDER[0] is lib:
        _C_LIB_HOLDER[0] = None


def _dma_repeat_scan_limit_py(page_4k: bytes, limit_excl: int) -> int:
    assert len(page_4k) == PAGE_BYTES
    table_size = 256
    pos_tbl = [0] * table_size
    tag_tbl = [0] * table_size
    hits = 0
    view = memoryview(page_4k)

    for offset in range(HEADER_BYTES, limit_excl):
        word = (
            view[offset]
            | (view[offset + 1] << 8)
            | (view[offset + 2] << 16)
            | (view[offset + 3] << 24)
        )
        slot = ((word * DMA_REPEAT_HASH_MULT) & 0xFFFFFFFF) >> 24
        cand = pos_tbl[slot]
        prev_tag = tag_tbl[slot]
        cur_tag = word & 0xFFFF

        in_bounds = cand >= HEADER_BYTES and 1 <= (offset - cand) <= DMA_REPEAT_WINDOW
        token_eq = prev_tag == cur_tag and view[cand : cand + 4] == view[offset : offset + 4]
        if in_bounds and token_eq:
            hits += 1

        pos_tbl[slot] = offset
        tag_tbl[slot] = cur_tag
    return hits


def dma_repeat_body_hits_py(page_4k: bytes) -> int:
    """Bit-exact pure-Python model of `ssd_guard_dma_repeat_body_hits`."""
    return _dma_repeat_scan_limit_py(page_4k, PAGE_BYTES - 3)


def dma_repeat_prefix2k_hits_py(page_4k: bytes) -> int:
    """Bit-exact pure-Python model of `ssd_guard_dma_repeat_prefix2k_hits`."""
    return _dma_repeat_scan_limit_py(page_4k, _PREFIX2K_SCAN_END)


def dma_repeat_body_hits(page_4k: bytes) -> int:
    """Compute bounded 256-entry 4-byte repeat hits over body offsets."""
    assert len(page_4k) == PAGE_BYTES
    active_lib = _C_LIB_HOLDER[0]
    if active_lib is not None:
        return int(active_lib.ssd_guard_dma_repeat_body_hits(page_4k))
    return dma_repeat_body_hits_py(page_4k)


def dma_repeat_prefix2k_hits(page_4k: bytes) -> int:
    """Compute bounded 256-entry 4-byte repeat hits over prefix body offsets."""
    assert len(page_4k) == PAGE_BYTES
    active_lib = _C_LIB_HOLDER[0]
    if active_lib is not None:
        return int(active_lib.ssd_guard_dma_repeat_prefix2k_hits(page_4k))
    return dma_repeat_prefix2k_hits_py(page_4k)


WORKLOAD_CLASS_NAMES = (
    "Benign_OS_FS",
    "DB_Compaction_Vacuum",
    "Archive_Media_Write",
    "Legit_FullDisk_Crypto",
    "Ransomware_Fast",
    "Ransomware_Intermittent_Or_Slow",
    "Wiper_Sanitize_Attack",
)


class NVMeOpcode(IntEnum):
    """Simulated NVMe command categories inspected by the controller DMA tap."""

    IDLE_NOOP = 0
    READ = 1
    WRITE = 2
    TRIM_DEALLOCATE = 3
    WRITE_ZEROES = 4
    FORMAT_SANITIZE = 5


@dataclass
class ForwardTrace:
    """Complete bit-exact integer activations across Layers 1-4 for a 128-event window."""

    h1: np.ndarray
    h2: np.ndarray
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    ctx: np.ndarray
    a_out: np.ndarray
    r_out: np.ndarray
    c_out: np.ndarray
    h3: np.ndarray
    u_w: np.ndarray
    r_w: np.ndarray
    h4: np.ndarray
    logits: np.ndarray
    prob_u16: int

    @property
    def prob_attack(self) -> float:
        return self.prob_u16 / 65535.0

    @property
    def predicted_class(self) -> int:
        return int(np.argmax(self.logits[:_CLASS_COUNT]))


def clipped_relu_vec(acc: np.ndarray, bias: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Exact branchless-equivalent integer ClippedReLU([0, 127]) for shift >= 0."""
    summed = acc.astype(np.int32) + bias.astype(np.int32)
    positive = np.maximum(summed, 0)
    shifted = positive >> shift.astype(np.int32)
    return np.minimum(shifted, 127).astype(np.int8)


def lba_extent_hash8(lba: int) -> np.ndarray:
    """Deterministic 8-bit bipolar {-1, +1}^8 Murmur3 finalizer of (LBA >> 2)."""
    extent = (int(lba) >> 2) & 0xFFFFFFFF
    shift_wide = 0x10
    shift_mid = 0x0D

    hash_val = (extent ^ 0x9E3779B9) & 0xFFFFFFFF
    hash_val = ((hash_val ^ (hash_val >> shift_wide)) * 0x85EBCA6B) & 0xFFFFFFFF
    hash_val = ((hash_val ^ (hash_val >> shift_mid)) * 0xC2B2AE35) & 0xFFFFFFFF
    hash_val = (hash_val ^ (hash_val >> shift_wide)) & 0xFF

    bits = np.array([(hash_val >> bit_pos) & 1 for bit_pos in range(8)], dtype=np.int8)
    return (bits * 2) - 1


def shannon_entropy_bytes(buf: bytes) -> float:
    """DMA hardware pre-telemetry Shannon entropy in [0.0, 8.0] bits per byte."""
    length = len(buf)
    if length == 0:
        return 0.0
    counts = np.bincount(np.frombuffer(buf, dtype=np.uint8), minlength=256)
    non_zero = counts[counts > 0].astype(np.float64)
    probs = non_zero / float(length)
    return float(-np.sum(probs * np.log2(probs)))


def byte_uniformity_thermometer(buf_4k: bytes) -> np.ndarray:
    """4-bit bipolar thermometer measuring cryptographic byte uniformity and bit balance."""
    assert len(buf_4k) == PAGE_BYTES
    byte_arr = np.frombuffer(buf_4k, dtype=np.uint8)
    counts = np.bincount(byte_arr, minlength=256).astype(np.float64)
    expected = 16.0
    chi2 = float(np.sum((counts - expected) ** 2 / expected))

    one_bits = int(np.unpackbits(byte_arr).sum())
    bit_ratio = one_bits / 32768.0
    balanced_tight = 0.485 <= bit_ratio <= 0.515
    balanced_wide = 0.475 <= bit_ratio <= 0.525

    level_loose = 1 if chi2 < 1200.0 else -1
    level_mod = 1 if (chi2 < 600.0 and balanced_wide) else -1
    level_tight = 1 if (chi2 < 360.0 and balanced_tight) else -1
    level_strict = 1 if (chi2 < 310.0 and balanced_tight) else -1
    return np.array([level_loose, level_mod, level_tight, level_strict], dtype=np.int8)


def _inspect_old_page(
    old_page_4k: Optional[bytes], old_is_unmapped: bool
) -> tuple[bytes, int, int, float, int]:
    if old_is_unmapped or old_page_4k is None:
        return b"\xff" * PAGE_BYTES, 1, -1, 0.0, -1

    assert len(old_page_4k) == PAGE_BYTES
    arr_old = np.frombuffer(old_page_4k, dtype=np.uint8)
    erased_flag = 1 if bool(np.all(arr_old == 0xFF)) else -1
    zero_flag = 1 if bool(np.all(arr_old == 0x00)) else -1
    ent_old = shannon_entropy_bytes(old_page_4k)
    old_hits = dma_repeat_body_hits(old_page_4k)
    repeat_high = 1 if old_hits >= OLD_REPEAT_HIGH_MIN_HITS else -1
    return old_page_4k, erased_flag, zero_flag, ent_old, repeat_high


def _inspect_new_page(
    opcode: NVMeOpcode,
    old_buf: bytes,
    ent_old: float,
    old_repeat_high: int,
    new_page_4k: Optional[bytes],
) -> tuple[bytes, float, np.ndarray, int, int]:
    neg_unif = np.array([-1, -1, -1, -1], dtype=np.int8)
    if opcode == NVMeOpcode.WRITE:
        assert new_page_4k is not None and len(new_page_4k) == PAGE_BYTES
        ent_new = shannon_entropy_bytes(new_page_4k)
        ent_tail = shannon_entropy_bytes(new_page_4k[HEADER_BYTES:])
        unif_bits = byte_uniformity_thermometer(new_page_4k)
        high_tail = 1 if ent_tail > 7.85 else -1

        new_hits = dma_repeat_body_hits(new_page_4k)
        prefix_collapsed = (
            old_repeat_high == 1
            and dma_repeat_prefix2k_hits(new_page_4k) < _PREFIX2K_LOW_HITS
        )
        repeat_low = 1 if (new_hits < NEW_REPEAT_LOW_MAX_EXCL or prefix_collapsed) else -1
        return new_page_4k, ent_new, unif_bits, high_tail, repeat_low

    if opcode == NVMeOpcode.WRITE_ZEROES:
        return b"\x00" * PAGE_BYTES, 0.0, neg_unif, -1, -1
    if opcode == NVMeOpcode.READ:
        return old_buf, ent_old, neg_unif, -1, -1
    return b"\xff" * PAGE_BYTES, 0.0, neg_unif, -1, -1


def encode_io_event(
    opcode: NVMeOpcode = NVMeOpcode.IDLE_NOOP,
    lba: int = 0,
    old_page_4k: Optional[bytes] = None,
    new_page_4k: Optional[bytes] = None,
    old_is_unmapped: bool = True,
    is_cold_protected: Optional[bool] = None,
) -> np.ndarray:
    """Encode a single 4KB I/O command into x_t in {-1, +1}^1060."""
    feat = np.full(D_IN, -1, dtype=np.int8)
    if opcode == NVMeOpcode.IDLE_NOOP:
        feat[:_NEW_HDR_END] = 1
        feat[_OLD_ERASED_IDX] = 1
        return feat

    if is_cold_protected is None:
        cold_flag = (not old_is_unmapped) and (old_page_4k is not None)
    else:
        cold_flag = bool(is_cold_protected)

    old_buf, old_erased, old_zero, ent_old, old_repeat_high = _inspect_old_page(
        old_page_4k, old_is_unmapped
    )
    new_buf, ent_new, unif_bits, high_tail, new_repeat_low = _inspect_new_page(
        opcode, old_buf, ent_old, old_repeat_high, new_page_4k
    )

    feat[:_OLD_HDR_END] = header_bytes_to_bipolar(old_buf[:HEADER_BYTES])
    feat[_OLD_HDR_END:_NEW_HDR_END] = header_bytes_to_bipolar(new_buf[:HEADER_BYTES])

    for idx, thresh in enumerate(_ENTROPY_THRESHOLDS):
        feat[_ENT_OLD_BASE + idx] = 1 if ent_old > thresh else -1
        feat[_ENT_NEW_BASE + idx] = 1 if ent_new > thresh else -1

    delta_ent = ent_new - ent_old
    for idx, thresh in enumerate(_DELTA_ENT_THRESHOLDS):
        feat[_DENT_BASE + idx] = 1 if delta_ent > thresh else -1

    feat[_UNIF_BASE:_UNIF_END] = unif_bits
    feat[_OP_READ_IDX] = 1 if opcode == NVMeOpcode.READ else -1
    feat[_OP_WRITE_IDX] = 1 if opcode == NVMeOpcode.WRITE else -1
    feat[_OP_TRIM_IDX] = 1 if opcode == NVMeOpcode.TRIM_DEALLOCATE else -1
    feat[_OP_ZERO_IDX] = 1 if opcode == NVMeOpcode.WRITE_ZEROES else -1
    feat[_OP_SAN_IDX] = 1 if opcode == NVMeOpcode.FORMAT_SANITIZE else -1

    feat[_OLD_ERASED_IDX] = old_erased
    feat[_OLD_ZERO_IDX] = old_zero
    feat[_HIGH_TAIL_IDX] = high_tail
    feat[_LBA_HASH_BASE:_LBA_HASH_END] = lba_extent_hash8(lba)
    feat[_OLD_REPEAT_IDX] = old_repeat_high
    feat[_NEW_REPEAT_IDX] = new_repeat_low

    cold_trit = 1 if cold_flag else -1
    feat[_COLD_RAIL_A_IDX] = cold_trit
    feat[_COLD_RAIL_B_IDX] = cold_trit
    return feat


def lookup_prob_lut_u16(logit_attack: int, prob_lut: np.ndarray) -> int:
    """Bit-exact integer piecewise-linear LUT interpolation matching C runtime."""
    clamped = max(LUT_MIN_LOGIT, min(LUT_MIN_LOGIT + _LUT_MAX_OFFSET, int(logit_attack)))
    shifted = clamped - LUT_MIN_LOGIT
    idx = shifted >> LUT_STEP_SHIFT
    idx_next = min(idx + 1, 255)
    rem = shifted & ((1 << LUT_STEP_SHIFT) - 1)
    step = 1 << LUT_STEP_SHIFT

    val_lo = int(prob_lut[idx])
    val_hi = int(prob_lut[idx_next])
    return ((val_lo * (step - rem)) + (val_hi * rem)) >> LUT_STEP_SHIFT


def _compute_causal_attention(
    net: CompiledNetwork, q_act: np.ndarray, k_act: np.ndarray, v_act: np.ndarray
) -> np.ndarray:
    q_i32 = q_act.astype(np.int32)
    k_i32 = k_act.astype(np.int32)
    v_i32 = v_act.astype(np.int32)

    ctx = np.zeros((SEQ_LEN, ATTN_DIM), dtype=np.int8)
    causal_mask = np.tril(np.ones((SEQ_LEN, SEQ_LEN), dtype=np.int32), k=-1)

    for head_idx in range(ATTN_HEADS):
        col_start = head_idx * HEAD_DIM
        col_end = col_start + HEAD_DIM
        q_head = q_i32[:, col_start:col_end]
        k_head = k_i32[:, col_start:col_end]
        v_head = v_i32[:, col_start:col_end]

        dots = q_head @ k_head.T
        diff = dots - int(net.theta_attn[head_idx])
        pos_scores = np.maximum(diff, 0) >> int(net.s_attn_score[head_idx])
        scores = np.minimum(pos_scores, 127) * causal_mask

        attn_acc = scores @ v_head
        ctx_head = np.minimum(attn_acc >> int(net.s_attn_ctx[head_idx]), 127)
        ctx[:, col_start:col_end] = ctx_head.astype(np.int8)

    return ctx


def _compute_stride_conv(net: CompiledNetwork, h2_i32: np.ndarray) -> np.ndarray:
    h2_sel = h2_i32[:, net.conv_in_idx]
    pad_spec = ((CONV_KERNEL - 1, 0), (0, 0))
    h2_padded = np.pad(h2_sel, pad_spec, mode="constant")
    acc_conv = np.zeros((SEQ_LEN, CONV_OUT_CHANNELS), dtype=np.int32)
    w_conv_i32 = net.W_conv.astype(np.int32)

    for lag in range(CONV_KERNEL):
        start = (CONV_KERNEL - 1) - lag
        end = start + SEQ_LEN
        acc_conv += h2_padded[start:end, :] @ w_conv_i32[:, lag, :].T

    return clipped_relu_vec(acc_conv, net.b_conv[None, :], net.s_conv[None, :])


def _pool_layer3_features(net: CompiledNetwork, h3_act: np.ndarray) -> np.ndarray:
    h3_i32 = h3_act.astype(np.int32)
    pooled = np.zeros(POOL_DIM, dtype=np.int8)

    sum_src = np.concatenate(
        [
            h3_i32[:, :_H3_SUM_ATTN_END],
            h3_i32[:, _H3_RES_START:_H3_RES_END],
            h3_i32[:, _H3_RES_END:L3_OUT],
        ],
        axis=1,
    )
    summed = np.sum(sum_src, axis=0)
    pooled[:_POOL_SUM_END] = np.minimum(
        summed >> net.s_pool.astype(np.int32), 127
    ).astype(np.int8)

    pooled[_POOL_SUM_END:_POOL_PEAK_ATTN_END] = np.max(
        h3_act[:, _H3_SUM_ATTN_END:_H3_RES_START], axis=0
    )
    pooled[_POOL_PEAK_ATTN_END:_POOL_PEAK_RES_END] = np.max(
        h3_act[:, _H3_RES_PEAK_START:_H3_RES_END], axis=0
    )
    pooled[_POOL_PEAK_RES_END:POOL_DIM] = np.max(
        h3_act[:, _H3_RES_END:_H3_CONV_PEAK_END], axis=0
    )
    return pooled


class PythonRefModel:
    """Stateful bit-exact integer reference model across T=128 I/O windows."""

    def __init__(self, net: Optional[CompiledNetwork] = None) -> None:
        self.net = net if net is not None else compile_network()
        self.carry = np.zeros(CARRY_DIM, dtype=np.int8)

    def reset_state(self) -> None:
        self.carry.fill(0)

    def _next_carry(self, pooled: np.ndarray, update_state: bool) -> np.ndarray:
        net = self.net
        prev_carry = self.carry.astype(np.int32)
        decayed = (15 * prev_carry) >> 4

        src_vals = pooled[net.carry_src_idx].astype(np.int32)
        gains = net.carry_src_gain.astype(np.int32)
        shifts = net.carry_src_shift.astype(np.int32)
        trig_raw = (src_vals * gains) >> shifts
        trig = np.minimum(trig_raw, net.carry_src_cap.astype(np.int32))

        carry_next = np.minimum(decayed + trig, 127).astype(np.int8)
        if update_state:
            self.carry = carry_next.copy()
        return carry_next

    def forward_window(self, x_win: np.ndarray, update_state: bool = True) -> ForwardTrace:
        """Execute bit-exact integer forward pass on x_win of shape (128, 1060)."""
        assert x_win.shape == (SEQ_LEN, D_IN), f"Expected {(SEQ_LEN, D_IN)}, got {x_win.shape}"
        x_i32 = x_win.astype(np.int32)
        net = self.net

        acc1 = x_i32 @ net.W1.astype(np.int32)
        h1_act = clipped_relu_vec(acc1, net.b1[None, :], net.s1[None, :])

        telem_scaled = (x_i32[:, _NEW_HDR_END:D_IN] * _TELEM_SCALE).astype(np.int32)
        layer2_in = np.concatenate([h1_act.astype(np.int32), telem_scaled], axis=1)
        acc2 = layer2_in @ net.W2.astype(np.int32)
        h2_act = clipped_relu_vec(acc2, net.b2[None, :], net.s2[None, :])
        h2_i32 = h2_act.astype(np.int32)

        q_act = clipped_relu_vec(h2_i32 @ net.WQ.astype(np.int32), net.bQ[None, :], net.sQ[None, :])
        k_act = clipped_relu_vec(h2_i32 @ net.WK.astype(np.int32), net.bK[None, :], net.sK[None, :])
        v_act = clipped_relu_vec(h2_i32 @ net.WV.astype(np.int32), net.bV[None, :], net.sV[None, :])
        ctx_act = _compute_causal_attention(net, q_act, k_act, v_act)

        a_out = clipped_relu_vec(
            ctx_act.astype(np.int32) @ net.WO.astype(np.int32),
            net.bO[None, :],
            net.sO[None, :],
        )
        r_out = clipped_relu_vec(
            h2_i32 @ net.WR.astype(np.int32),
            net.bR[None, :],
            net.sR[None, :],
        )
        c_out = _compute_stride_conv(net, h2_i32)

        h3_act = np.concatenate([a_out, r_out, c_out], axis=1)
        assert h3_act.shape == (SEQ_LEN, L3_OUT)

        pooled = _pool_layer3_features(net, h3_act)
        carry_next = self._next_carry(pooled, update_state)

        layer4_in = np.concatenate([pooled.astype(np.int32), carry_next.astype(np.int32)], axis=0)
        acc4a = layer4_in @ net.W4a.astype(np.int32)
        h4_act = clipped_relu_vec(acc4a, net.b4a, net.s4a)

        logits = (h4_act.astype(np.int32) @ net.W4b.astype(np.int32)) + net.b4b.astype(np.int32)
        assert logits.shape == (L4_OUT,)
        prob_u16 = lookup_prob_lut_u16(int(logits[L4_OUT - 1]), net.prob_lut)

        return ForwardTrace(
            h1=h1_act, h2=h2_act, q=q_act, k=k_act, v=v_act,
            ctx=ctx_act, a_out=a_out, r_out=r_out, c_out=c_out, h3=h3_act,
            u_w=pooled, r_w=carry_next, h4=h4_act, logits=logits, prob_u16=prob_u16,
        )
