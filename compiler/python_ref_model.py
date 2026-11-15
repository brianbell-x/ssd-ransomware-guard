"""Bit-Exact Integer Python Reference Forward Pass & Simulated DMA Feature Encoder.

All internal computations in Layers 1–4 and the boundary LUT lookup execute in
100% pure integer arithmetic (zero floating-point operations inside the network).
Exposes full intermediate activations for bit-for-bit C parity verification and
white-box SMT circuit export.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np

from compiler.compile_weights import (
    ATTN_DIM,
    ATTN_HEADS,
    CARRY_DIM,
    CONV_KERNEL,
    CONV_OUT_CHANNELS,
    D_IN,
    HEAD_DIM,
    L1_OUT,
    L2_OUT,
    L3_OUT,
    L4_HID,
    L4_OUT,
    LUT_MIN_LOGIT,
    LUT_STEP_SHIFT,
    POOL_DIM,
    RES_DIM,
    SEQ_LEN,
    CompiledNetwork,
    compile_network,
)
from compiler.signatures import HEADER_BYTES, header_bytes_to_bipolar

PAGE_BYTES = 4096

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
    """Complete bit-exact integer activations across Layers 1–4 for a 128-event window."""

    h1: np.ndarray        # (128, 256) int8  in [0, 127]
    h2: np.ndarray        # (128, 128) int8  in [0, 127]
    q: np.ndarray         # (128, 64)  int8  in [0, 127]
    k: np.ndarray         # (128, 64)  int8  in [0, 127]
    v: np.ndarray         # (128, 64)  int8  in [0, 127]
    ctx: np.ndarray       # (128, 64)  int8  in [0, 127]
    a_out: np.ndarray     # (128, 64)  int8  in [0, 127]
    r_out: np.ndarray     # (128, 32)  int8  in [0, 127]
    c_out: np.ndarray     # (128, 16)  int8  in [0, 127]
    h3: np.ndarray        # (128, 112) int8  in [0, 127]
    u_w: np.ndarray       # (128,)     int8  in [0, 127]
    r_w: np.ndarray       # (16,)      int8  in [0, 127]
    h4: np.ndarray        # (64,)      int8  in [0, 127]
    logits: np.ndarray    # (8,)       int32 signed logits
    prob_u16: int         # uint16 [0..65535] calibrated P(Attack)

    @property
    def prob_attack(self) -> float:
        return self.prob_u16 / 65535.0

    @property
    def predicted_class(self) -> int:
        return int(np.argmax(self.logits[:7]))


def clipped_relu_vec(acc: np.ndarray, bias: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Exact branchless-equivalent integer ClippedReLU([0, 127]) for shift >= 0."""
    s = acc.astype(np.int32) + bias.astype(np.int32)
    pos = np.maximum(s, 0)
    shifted = pos >> shift.astype(np.int32)
    return np.minimum(shifted, 127).astype(np.int8)


def lba_extent_hash8(lba: int) -> np.ndarray:
    """Deterministic 8-bit bipolar {-1, +1}^8 hash of (LBA >> 2) (16KB extent)."""
    ext = (int(lba) >> 2) & 0xFFFFFFFF
    # Bijective Murmur3-style 32-bit finalizer
    h = (ext ^ 0x9E3779B9) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFF
    bits = np.array([(h >> b) & 1 for b in range(8)], dtype=np.int8)
    return (bits * 2) - 1


def shannon_entropy_bytes(buf: bytes) -> float:
    """DMA hardware pre-telemetry Shannon entropy (bits/byte in [0.0, 8.0])."""
    n = len(buf)
    if n == 0:
        return 0.0
    counts = np.bincount(np.frombuffer(buf, dtype=np.uint8), minlength=256)
    nz = counts[counts > 0].astype(np.float64)
    p = nz / float(n)
    return float(-np.sum(p * np.log2(p)))


def byte_uniformity_thermometer(buf_4k: bytes) -> np.ndarray:
    """4-bit bipolar thermometer measuring cryptographic byte uniformity & bit balance."""
    assert len(buf_4k) == PAGE_BYTES
    arr = np.frombuffer(buf_4k, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    # Expected count per byte value on 4096 uniform random bytes is 16.0; E[chi2] = 255
    chi2 = float(np.sum((counts - 16.0) ** 2 / 16.0))
    # Popcount balance across 32,768 bits
    pop_ones = int(np.unpackbits(arr).sum())
    bit_ratio = pop_ones / 32768.0
    balanced_bits = 0.485 <= bit_ratio <= 0.515

    # Chi-square thresholds: lower chi2 = closer to ideal CSPRNG/AES output
    t0 = 1 if chi2 < 1200.0 else -1
    t1 = 1 if (chi2 < 600.0 and 0.475 <= bit_ratio <= 0.525) else -1
    t2 = 1 if (chi2 < 360.0 and balanced_bits) else -1
    t3 = 1 if (chi2 < 310.0 and balanced_bits) else -1
    return np.array([t0, t1, t2, t3], dtype=np.int8)


def encode_io_event(
    opcode: NVMeOpcode = NVMeOpcode.IDLE_NOOP,
    lba: int = 0,
    old_page_4k: Optional[bytes] = None,
    new_page_4k: Optional[bytes] = None,
    old_is_unmapped: bool = True,
) -> np.ndarray:
    """Encode a single 4KB I/O command into x_t in {-1, +1}^1056 (DMA hardware pre-stage)."""
    x = np.full(D_IN, -1, dtype=np.int8)

    if opcode == NVMeOpcode.IDLE_NOOP:
        # Idle padding event: Old_Header=0xFF (+1s), New_Header=0xFF (+1s), all opcodes=-1
        x[0:512] = 1
        x[512:1024] = 1
        x[1045] = 1  # Old_Is_Erased_Unmapped
        return x

    if old_is_unmapped or old_page_4k is None:
        old_buf = b"\xff" * PAGE_BYTES
        old_erased_flag = 1
        old_zero_flag = -1
        ent_old = 0.0
    else:
        assert len(old_page_4k) == PAGE_BYTES
        old_buf = old_page_4k
        arr_old = np.frombuffer(old_buf, dtype=np.uint8)
        old_erased_flag = 1 if bool(np.all(arr_old == 0xFF)) else -1
        old_zero_flag = 1 if bool(np.all(arr_old == 0x00)) else -1
        ent_old = shannon_entropy_bytes(old_buf)

    if opcode == NVMeOpcode.WRITE:
        assert new_page_4k is not None and len(new_page_4k) == PAGE_BYTES
        new_buf = new_page_4k
        ent_new = shannon_entropy_bytes(new_buf)
        ent_tail = shannon_entropy_bytes(new_buf[HEADER_BYTES:])
        unif_bits = byte_uniformity_thermometer(new_buf)
        high_tail_flag = 1 if ent_tail > 7.85 else -1
    elif opcode == NVMeOpcode.WRITE_ZEROES:
        new_buf = b"\x00" * PAGE_BYTES
        ent_new = 0.0
        unif_bits = np.array([-1, -1, -1, -1], dtype=np.int8)
        high_tail_flag = -1
    elif opcode == NVMeOpcode.READ:
        new_buf = old_buf
        ent_new = ent_old
        unif_bits = np.array([-1, -1, -1, -1], dtype=np.int8)
        high_tail_flag = -1
    else:
        # TRIM_DEALLOCATE or FORMAT_SANITIZE
        new_buf = b"\xff" * PAGE_BYTES
        ent_new = 0.0
        unif_bits = np.array([-1, -1, -1, -1], dtype=np.int8)
        high_tail_flag = -1

    # [0..511]: Old_Header, [512..1023]: New_Header
    x[0:512] = header_bytes_to_bipolar(old_buf[:HEADER_BYTES])
    x[512:1024] = header_bytes_to_bipolar(new_buf[:HEADER_BYTES])

    # [1024..1027]: Entropy_Old thermometer > [3.0, 5.5, 7.2, 7.85]
    for i, thr in enumerate((3.0, 5.5, 7.2, 7.85)):
        x[1024 + i] = 1 if ent_old > thr else -1

    # [1028..1031]: Entropy_New thermometer > [3.0, 5.5, 7.2, 7.85]
    for i, thr in enumerate((3.0, 5.5, 7.2, 7.85)):
        x[1028 + i] = 1 if ent_new > thr else -1

    # [1032..1035]: Delta_Entropy = Entropy_New - Entropy_Old > [+0.5, +1.5, +3.0, +5.0]
    delta_ent = ent_new - ent_old
    for i, thr in enumerate((0.5, 1.5, 3.0, 5.0)):
        x[1032 + i] = 1 if delta_ent > thr else -1

    # [1036..1039]: Byte_Uniformity_New
    x[1036:1040] = unif_bits

    # [1040..1044]: Opcode flags
    x[1040] = 1 if opcode == NVMeOpcode.READ else -1
    x[1041] = 1 if opcode == NVMeOpcode.WRITE else -1
    x[1042] = 1 if opcode == NVMeOpcode.TRIM_DEALLOCATE else -1
    x[1043] = 1 if opcode == NVMeOpcode.WRITE_ZEROES else -1
    x[1044] = 1 if opcode == NVMeOpcode.FORMAT_SANITIZE else -1

    # [1045..1046]: Old full-page prior state
    x[1045] = old_erased_flag
    x[1046] = old_zero_flag

    # [1047]: High_Entropy_Tail_New (bytes 64..4095 > 7.85 bits/byte)
    x[1047] = high_tail_flag

    # [1048..1055]: LBA_Hash (8-bit bipolar hash of LBA >> 2)
    x[1048:1056] = lba_extent_hash8(lba)
    return x


def lookup_prob_lut_u16(logit_attack: int, prob_lut: np.ndarray) -> int:
    """Bit-exact integer piecewise-linear LUT interpolation matching C runtime."""
    l_clamped = max(LUT_MIN_LOGIT, min(LUT_MIN_LOGIT + 510, int(logit_attack)))
    shifted = l_clamped - LUT_MIN_LOGIT  # in [0..510]
    idx = shifted >> LUT_STEP_SHIFT      # in [0..255]
    idx_next = min(idx + 1, 255)
    rem = shifted & ((1 << LUT_STEP_SHIFT) - 1)  # in {0, 1}
    step = 1 << LUT_STEP_SHIFT                   # 2
    v0 = int(prob_lut[idx])
    v1 = int(prob_lut[idx_next])
    return ((v0 * (step - rem)) + (v1 * rem)) >> LUT_STEP_SHIFT


class PythonRefModel:
    """Stateful bit-exact integer reference model across T=128 I/O windows."""

    def __init__(self, net: Optional[CompiledNetwork] = None) -> None:
        self.net = net if net is not None else compile_network()
        self.carry = np.zeros(CARRY_DIM, dtype=np.int8)

    def reset_state(self) -> None:
        self.carry.fill(0)

    def forward_window(self, x_win: np.ndarray, update_state: bool = True) -> ForwardTrace:
        """Execute bit-exact integer forward pass on x_win of shape (128, 1056) in {-1, +1}."""
        assert x_win.shape == (SEQ_LEN, D_IN), f"Expected {(SEQ_LEN, D_IN)}, got {x_win.shape}"
        x_i32 = x_win.astype(np.int32)
        net = self.net

        # =====================================================================
        # LAYER 1: Soft-TCAM Grammar Bank (128, 1056) x (1056, 256) -> (128, 256)
        # =====================================================================
        acc1 = x_i32 @ net.W1.astype(np.int32)
        h1 = clipped_relu_vec(acc1, net.b1[None, :], net.s1[None, :])

        # =====================================================================
        # LAYER 2: Differential State-Transition Logic Gates (128, 288) -> (128, 128)
        # =====================================================================
        telem_scaled = (x_i32[:, 1024:1056] * 64).astype(np.int32)
        z1 = np.concatenate([h1.astype(np.int32), telem_scaled], axis=1)
        acc2 = z1 @ net.W2.astype(np.int32)
        h2 = clipped_relu_vec(acc2, net.b2[None, :], net.s2[None, :])
        h2_i32 = h2.astype(np.int32)

        # =====================================================================
        # LAYER 3A: 4-Head Causal Thresholded Integer Attention + Residual
        # =====================================================================
        q = clipped_relu_vec(h2_i32 @ net.WQ.astype(np.int32), net.bQ[None, :], net.sQ[None, :])
        k = clipped_relu_vec(h2_i32 @ net.WK.astype(np.int32), net.bK[None, :], net.sK[None, :])
        v = clipped_relu_vec(h2_i32 @ net.WV.astype(np.int32), net.bV[None, :], net.sV[None, :])

        q_i32 = q.astype(np.int32)
        k_i32 = k.astype(np.int32)
        v_i32 = v.astype(np.int32)

        ctx = np.zeros((SEQ_LEN, ATTN_DIM), dtype=np.int8)
        causal_mask = np.tril(np.ones((SEQ_LEN, SEQ_LEN), dtype=np.int32), k=-1)  # j < t strictly

        for h in range(ATTN_HEADS):
            c0 = h * HEAD_DIM
            c1 = c0 + HEAD_DIM
            qh = q_i32[:, c0:c1]   # (128, 16)
            kh = k_i32[:, c0:c1]   # (128, 16)
            vh = v_i32[:, c0:c1]   # (128, 16)

            # Raw pairwise dot products d[t, j]
            dots = qh @ kh.T       # (128, 128)
            diff = dots - int(net.theta_attn[h])
            pos_scores = np.maximum(diff, 0) >> int(net.s_attn_score[h])
            scores = np.minimum(pos_scores, 127) * causal_mask  # zero for j >= t

            attn_acc = scores @ vh  # (128, 16) non-negative int32
            ctx_h = np.minimum(attn_acc >> int(net.s_attn_ctx[h]), 127).astype(np.int8)
            ctx[:, c0:c1] = ctx_h

        a_out = clipped_relu_vec(
            ctx.astype(np.int32) @ net.WO.astype(np.int32),
            net.bO[None, :],
            net.sO[None, :],
        )
        r_out = clipped_relu_vec(
            h2_i32 @ net.WR.astype(np.int32),
            net.bR[None, :],
            net.sR[None, :],
        )

        # =====================================================================
        # LAYER 3B: Causal 1D Stride Convolution Bank (K=16, 48 -> 16)
        # =====================================================================
        h2_sel = h2_i32[:, net.conv_in_idx]  # (128, 48)
        # Zero-pad 15 steps on the past boundary for causal lag = 0..15
        h2_padded = np.pad(h2_sel, ((CONV_KERNEL - 1, 0), (0, 0)), mode="constant")
        acc_conv = np.zeros((SEQ_LEN, CONV_OUT_CHANNELS), dtype=np.int32)
        w_conv_i32 = net.W_conv.astype(np.int32)  # (16, 16, 48)

        for lag in range(CONV_KERNEL):
            start = (CONV_KERNEL - 1) - lag
            end = start + SEQ_LEN
            # h2_padded[start:end] corresponds to step (t - lag)
            acc_conv += h2_padded[start:end, :] @ w_conv_i32[:, lag, :].T

        c_out = clipped_relu_vec(acc_conv, net.b_conv[None, :], net.s_conv[None, :])

        # Concatenate H3: [a_out (64), r_out (32), c_out (16)] -> (128, 112)
        h3 = np.concatenate([a_out, r_out, c_out], axis=1)
        assert h3.shape == (SEQ_LEN, L3_OUT)
        h3_i32 = h3.astype(np.int32)

        # =====================================================================
        # LAYER 4: Sequence Pooling, Recurrent Carry & Classification Head
        # =====================================================================
        u_w = np.zeros(POOL_DIM, dtype=np.int8)

        # Sum-pooled slices: u_w[0..47]=H3[:,0..47], u_w[48..79]=H3[:,64..95], u_w[80..95]=H3[:,96..111]
        sum_src = np.concatenate(
            [h3_i32[:, 0:48], h3_i32[:, 64:96], h3_i32[:, 96:112]],
            axis=1,
        )  # (128, 96)
        summed = np.sum(sum_src, axis=0)  # non-negative int32 (96,)
        u_w[0:96] = np.minimum(summed >> net.s_pool.astype(np.int32), 127).astype(np.int8)

        # Max-pooled slices:
        u_w[96:112] = np.max(h3[:, 48:64], axis=0)     # Head 4 peak homogenization
        u_w[112:120] = np.max(h3[:, 88:96], axis=0)    # Peak R_out[24..31] (Format/Wipe)
        u_w[120:128] = np.max(h3[:, 96:104], axis=0)   # Peak periodic stride conv[0..7]

        # Recurrent Low-and-Slow Carry State r_w in [0, 127]^16
        r_prev = self.carry.astype(np.int32)
        decayed = (15 * r_prev) >> 4
        src_vals = u_w[net.carry_src_idx].astype(np.int32)
        trig_raw = (src_vals * net.carry_src_gain.astype(np.int32)) >> net.carry_src_shift.astype(np.int32)
        trig = np.minimum(trig_raw, net.carry_src_cap.astype(np.int32))
        r_w = np.minimum(decayed + trig, 127).astype(np.int8)

        if update_state:
            self.carry = r_w.copy()

        # Final ternary projections: [u_w (128), r_w (16)] -> h4 (64) -> logits (8)
        z4 = np.concatenate([u_w.astype(np.int32), r_w.astype(np.int32)], axis=0)
        acc4a = z4 @ net.W4a.astype(np.int32)
        h4 = clipped_relu_vec(acc4a, net.b4a, net.s4a)

        logits = (h4.astype(np.int32) @ net.W4b.astype(np.int32)) + net.b4b.astype(np.int32)
        assert logits.shape == (L4_OUT,)

        prob_u16 = lookup_prob_lut_u16(int(logits[7]), net.prob_lut)

        return ForwardTrace(
            h1=h1,
            h2=h2,
            q=q,
            k=k,
            v=v,
            ctx=ctx,
            a_out=a_out,
            r_out=r_out,
            c_out=c_out,
            h3=h3,
            u_w=u_w,
            r_w=r_w,
            h4=h4,
            logits=logits,
            prob_u16=prob_u16,
        )
