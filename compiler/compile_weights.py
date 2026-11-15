"""Analytical Ternary Weight Compiler for ssd-silicon-guard.

Compiles domain physics, Soft-TCAM header grammars, differential state-transition
boolean gates, 4-head causal integer attention, Walsh-Hadamard periodic stride
wavelets, and recurrent low-and-slow accumulation into exactly:

  - Layer 1: 1056 x 256        = 270,336 trits (67,584 bytes)
  - Layer 2:  288 x 128        =  36,864 trits ( 9,216 bytes)
  - Layer 3A: Q,K,V (3x128x64) =  24,576 trits ( 6,144 bytes)
              O (64x64)        =   4,096 trits ( 1,024 bytes)
              R (128x32)       =   4,096 trits ( 1,024 bytes)
  - Layer 3B: Conv (16x48x16)  =  12,288 trits ( 3,072 bytes)
  - Layer 4:  W4a (144x64)     =   9,216 trits ( 2,304 bytes)
              W4b (64x8)       =     512 trits (   128 bytes)
  -----------------------------------------------------------
  TOTAL                        = 361,984 trits (90,496 bytes = 88.375 KB)

Emits:
  - c_engine/weights.bin
  - c_engine/weights_blob.h
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from compiler.signatures import HEADER_BITS, NUM_SIGNATURES, SIGNATURE_BANK

# Exact architectural constants
SEQ_LEN = 128
D_IN = 1056
L1_OUT = 256
TELEM_DIM = 32
L2_IN = L1_OUT + TELEM_DIM  # 288
L2_OUT = 128

ATTN_HEADS = 4
HEAD_DIM = 16
ATTN_DIM = ATTN_HEADS * HEAD_DIM  # 64
RES_DIM = 32
CONV_IN_CHANNELS = 48
CONV_OUT_CHANNELS = 16
CONV_KERNEL = 16
L3_OUT = ATTN_DIM + RES_DIM + CONV_OUT_CHANNELS  # 112

POOL_DIM = 128
CARRY_DIM = 16
L4_IN = POOL_DIM + CARRY_DIM  # 144
L4_HID = 64
L4_OUT = 8

TOTAL_TRITS = 361_984
TOTAL_PACKED_BYTES = 90_496

# Calibration LUT domain: [-256, +254] in steps of 2 (256 entries)
LUT_SIZE = 256
LUT_MIN_LOGIT = -256
LUT_STEP_SHIFT = 1

# Telemetry indices inside z1 (offset 256..287)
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

T_LBA_HASH_0 = 280  # 280..287 (8 channels)


@dataclass
class CompiledNetwork:
    """Container holding all integer weights, biases, shifts, indices, and LUT."""

    # Layer 1: (1056, 256)
    W1: np.ndarray
    b1: np.ndarray
    s1: np.ndarray

    # Layer 2: (288, 128)
    W2: np.ndarray
    b2: np.ndarray
    s2: np.ndarray

    # Layer 3A: Causal Attention + Residual
    WQ: np.ndarray        # (128, 64)
    bQ: np.ndarray        # (64,)
    sQ: np.ndarray        # (64,)

    WK: np.ndarray        # (128, 64)
    bK: np.ndarray        # (64,)
    sK: np.ndarray        # (64,)

    WV: np.ndarray        # (128, 64)
    bV: np.ndarray        # (64,)
    sV: np.ndarray        # (64,)

    theta_attn: np.ndarray    # (4,) int32 score thresholds per head
    s_attn_score: np.ndarray  # (4,) uint8 score shifts per head
    s_attn_ctx: np.ndarray    # (4,) uint8 context accumulator shifts per head

    WO: np.ndarray        # (64, 64)
    bO: np.ndarray        # (64,)
    sO: np.ndarray        # (64,)

    WR: np.ndarray        # (128, 32)
    bR: np.ndarray        # (32,)
    sR: np.ndarray        # (32,)

    # Layer 3B: Causal 1D Stride Conv Bank
    conv_in_idx: np.ndarray  # (48,) uint8 indices into Layer 2 [0..127]
    W_conv: np.ndarray       # (16, 16, 48) -> (out_ch, lag 0..15, in_ch 0..47)
    b_conv: np.ndarray       # (16,)
    s_conv: np.ndarray       # (16,)

    # Layer 4 Pooling & Recurrent Carry
    s_pool: np.ndarray       # (96,) uint8 shifts for sum-pooled channels u_w[0..95]
    carry_src_idx: np.ndarray    # (16,) uint8 source index in u_w for trigger_summary
    carry_src_gain: np.ndarray   # (16,) uint8 integer multiplier
    carry_src_shift: np.ndarray  # (16,) uint8 right-shift
    carry_src_cap: np.ndarray    # (16,) uint8 per-window increment cap

    # Layer 4 Projections
    W4a: np.ndarray       # (144, 64)
    b4a: np.ndarray       # (64,)
    s4a: np.ndarray       # (64,)

    W4b: np.ndarray       # (64, 8)
    b4b: np.ndarray       # (8,)

    # Calibration LUT: 256 uint16 fixed-point [0..65535]
    prob_lut: np.ndarray  # (256,) uint16
    alpha_cal: float
    beta_cal: float


def pack_trits_lsb(trits_flat: np.ndarray) -> np.ndarray:
    """Pack ternary {-1, 0, +1} 1D array into uint8 (4 weights/byte, LSB-first).

    Encoding:
      0 -> 0b00 (0)
     +1 -> 0b01 (1)
     -1 -> 0b10 (2)
    """
    t = np.asarray(trits_flat, dtype=np.int8).ravel()
    assert t.size % 4 == 0, f"Trit length {t.size} must be divisible by 4"
    assert np.all((t == -1) | (t == 0) | (t == 1)), "Invalid non-ternary weight"

    codes = np.zeros(t.size, dtype=np.uint8)
    codes[t == 1] = 1
    codes[t == -1] = 2

    c4 = codes.reshape(-1, 4)
    packed = (c4[:, 0] << 0) | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)
    return packed.astype(np.uint8)


def unpack_trits_lsb(packed: np.ndarray) -> np.ndarray:
    """Bit-exact inverse of pack_trits_lsb using the mandatory branchless formula."""
    p = np.asarray(packed, dtype=np.uint8).ravel()
    out = np.empty(p.size * 4, dtype=np.int8)
    for j in range(4):
        code = (p >> (2 * j)) & 3
        pos = (code & 1).astype(np.int8)
        neg = ((code >> 1) & 1).astype(np.int8)
        out[j::4] = pos - neg
    return out


def build_default_lut(alpha: float = 0.042650, beta: float = -1.086961) -> np.ndarray:
    """Generate 256-entry uint16 probability LUT over logits [-256, +254] step 2.

    Default parameters map:
      logit = -80 -> P = 0.0110 (GREEN)
      logit =   0 -> P = 0.2522 (GREEN)
      logit = +40 -> P = 0.6500 (YELLOW threshold)
      logit = +65 -> P = 0.8436 (YELLOW shadow-pin)
      logit = +100-> P = 0.9600 (RED lockdown threshold)
      logit = +160-> P = 0.9968 (RED lockdown)
    """
    lut = np.zeros(LUT_SIZE, dtype=np.uint16)
    for k in range(LUT_SIZE):
        logit_val = LUT_MIN_LOGIT + (k << LUT_STEP_SHIFT)
        z = alpha * float(logit_val) + beta
        z = max(-30.0, min(30.0, z))
        p = 1.0 / (1.0 + math.exp(-z))
        lut[k] = int(round(p * 65535.0))
    return lut


def _compile_layer1() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile Layer 1 Soft-TCAM Grammar Bank: (1056, 256)."""
    W1 = np.zeros((D_IN, L1_OUT), dtype=np.int8)
    b1 = np.zeros(L1_OUT, dtype=np.int32)
    s1 = np.zeros(L1_OUT, dtype=np.uint8)

    for c, spec in enumerate(SIGNATURE_BANK):
        # Old_Header detector in column c (rows 0..511)
        W1[0:HEADER_BITS, c] = spec.weights
        b1[c] = spec.bias
        s1[c] = spec.shift

        # Exact duplicate New_Header detector in column 128 + c (rows 512..1023)
        c_new = NUM_SIGNATURES + c
        W1[HEADER_BITS : 2 * HEADER_BITS, c_new] = spec.weights
        b1[c_new] = spec.bias
        s1[c_new] = spec.shift

    return W1, b1, s1


def _compile_layer2() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile Layer 2 Differential State-Transition Logic Gates: (288, 128)."""
    W2 = np.zeros((L2_IN, L2_OUT), dtype=np.int8)
    b2 = np.zeros(L2_OUT, dtype=np.int32)
    s2 = np.zeros(L2_OUT, dtype=np.uint8)

    def old_idx(ids: List[int]) -> List[int]:
        return list(ids)

    def new_idx(ids: List[int]) -> List[int]:
        return [128 + i for i in ids]

    all_ops = [T_IS_READ, T_IS_WRITE, T_IS_TRIM, T_IS_WRITE_ZEROES, T_IS_FORMAT_SANITIZE]

    def require_opcode(col: int, target_op: int) -> None:
        """Enforce mutually-exclusive opcode: +320 on target_op, +64 on any other active op (-256 margin)."""
        for op in all_ops:
            W2[op, col] = 1 if op == target_op else -1

    # Disjoint structured sub-families (each bounded so single-page activation <= 127)
    subfams: List[List[int]] = [
        list(range(0, 6)),      # 0: NTFS MFT/LogFile/BPB/INDX
        list(range(6, 12)),     # 1: GPT/MBR/FAT/ext4
        list(range(12, 20)),    # 2: XFS/Btrfs/ZFS/F2FS
        list(range(20, 24)),    # 3: VMware VMDK / QCOW2
        list(range(24, 31)),    # 4: SQLite Header/B-tree/WAL
        list(range(31, 36)),    # 5: PostgreSQL & MySQL InnoDB
        list(range(36, 44)),    # 6: RocksDB/Parquet/Arrow/Redis/WiredTiger/LMDB
        list(range(44, 49)),    # 7: PDF/ZIP-OOXML/OLE2/RTF
        list(range(49, 56)),    # 8: XML/SVG/HTML/JSON
        list(range(56, 62)),    # 9: YAML/TOML/INI/CSV/TSV/Markdown
        list(range(62, 69)),    # 10: C/C++/Python/Rust source
        list(range(69, 76)),    # 11: Go/JS/Java/Shell/SQL/PEM/Logs
        list(range(97, 104)),   # 12: ELF/PE/Mach-O/WASM/JVM/PYC/AR
        list(range(112, 122)),  # 13: ASCII/UTF16/LE32/LE64/BE32/Qword invariants
    ]

    # =========================================================================
    # GROUP 1 [0..31]: Valid_InPlace_Update (exact min(Old_g, New_g) pairs)
    #   Pairs 0..13 -> cols 0..27 (structured low/moderate tail entropy updates)
    #   Pairs 14..15 -> cols 28..31 (Archive/.pak & Media in-place container updates)
    # =========================================================================
    for g, fam_ids in enumerate(subfams):
        c_even = 2 * g
        c_odd = 2 * g + 1
        for c in (c_even, c_odd):
            # Telemetry conjunction: Op(+320) + !Erased(+64) + !Zero(+64) + !HighTail(+64) = +512
            require_opcode(c, T_IS_WRITE)
            W2[T_OLD_ERASED, c] = -1
            W2[T_OLD_ALL_ZERO, c] = -1
            W2[T_HIGH_ENT_TAIL_NEW, c] = -1
            W2[126, c] = -1
            W2[127, c] = -1
            W2[128 + 127, c] = -1
            W2[old_idx(fam_ids), c] = 1
            b2[c] = -512
            s2[c] = 1 if g == 13 else 0

        # Odd rail computes ClippedReLU(Old_g - New_g) -> even - odd == min(Old_g, New_g)
        W2[new_idx(fam_ids), c_odd] = -1

    # Pair 14 (cols 28..29): Valid Archive/.pak delta update (allows High_Entropy_Tail_New)
    arch_ids = list(range(76, 86))
    for c in (28, 29):
        require_opcode(c, T_IS_WRITE)
        W2[T_OLD_ERASED, c] = -1
        W2[T_OLD_ALL_ZERO, c] = -1
        W2[old_idx(arch_ids), c] = 1
        b2[c] = -448
        s2[c] = 0
    W2[new_idx(arch_ids), 29] = -1

    # Pair 15 (cols 30..31): Valid Media container update (PNG/JPEG/MP4/MKV/WebP/Audio)
    media_ids = list(range(86, 97))
    for c in (30, 31):
        require_opcode(c, T_IS_WRITE)
        W2[T_OLD_ERASED, c] = -1
        W2[T_OLD_ALL_ZERO, c] = -1
        W2[old_idx(media_ids), c] = 1
        b2[c] = -448
        s2[c] = 0
    W2[new_idx(media_ids), 31] = -1

    # =========================================================================
    # GROUP 2 [32..63]: Structural_Annihilation
    #   32..47: Gated on High_Entropy_Tail_New == +1 (1 flagship detector/col -> max L1 <= 127 < 128!)
    #   48..63: Gated on Entropy_New > 7.2 == +1     (1 flagship detector/col -> max L1 <= 127 < 128!)
    #   (Full 128-detector coverage is provided by exact even-odd pairs 90..99 below)
    # =========================================================================
    all_valid_magic = list(range(0, 112))
    flagship_old_sigs = [
        0,    # 0: NTFS MFT (FS)
        2,    # 1: NTFS $LogFile (FS)
        6,    # 2: GPT Header (FS)
        20,   # 3: VMware VMDK (FS/Hypervisor)
        24,   # 4: SQLite Header (DB)
        25,   # 5: SQLite B-Tree Leaf (DB)
        31,   # 6: PostgreSQL 8KB Heap (DB)
        36,   # 7: RocksDB SSTable (DB)
        44,   # 8: PDF Document (Doc)
        46,   # 9: ZIP / DOCX / XLSX (Doc)
        53,   # 10: JSON Document (Text)
        64,   # 11: Python Source (Code)
        97,   # 12: ELF64 Binary (Exec)
        112,  # 13: ASCII Printable 64B (Struct Invariant)
        85,   # 14: Steam / Unreal .pak (Archive)
        86,   # 15: PNG Image (Media)
    ]
    for g, sig_old in enumerate(flagship_old_sigs):
        ca = 32 + g
        require_opcode(ca, T_IS_WRITE)
        W2[T_OLD_ERASED, ca] = -1
        W2[T_OLD_ALL_ZERO, ca] = -1
        W2[T_HIGH_ENT_TAIL_NEW, ca] = 1
        W2[126, ca] = -1
        W2[127, ca] = -1
        W2[sig_old, ca] = 1
        W2[new_idx(all_valid_magic), ca] = -1
        b2[ca] = -512
        s2[ca] = 0

        cb = 48 + g
        require_opcode(cb, T_IS_WRITE)
        W2[T_OLD_ERASED, cb] = -1
        W2[T_OLD_ALL_ZERO, cb] = -1
        W2[T_ENT_NEW_72, cb] = 1
        W2[126, cb] = -1
        W2[127, cb] = -1
        W2[sig_old, cb] = 1
        W2[new_idx(all_valid_magic), cb] = -1
        b2[cb] = -512
        s2[cb] = 0

    # =========================================================================
    # GROUP 3 [64..75]: Fresh_Alloc_Archive_Or_Stream
    # =========================================================================
    mut_excl_archive_sets = [
        [76, 77, 78, 79, 80, 81],          # zstd, 7z, gzip, xz, bzip2, lz4
        [46, 82, 84, 85],                  # zip, tar_ustar, rar5, steam_pak
        [36, 37, 39, 40],                  # rocksdb_magic, rocksdb_sst, parquet, arrow
        [86, 87, 89, 91, 92, 93, 94],      # png, jpeg, webp, mp4, mkv, flac, ogg
    ]
    for k, mset in enumerate(mut_excl_archive_sets):
        ce = 64 + k
        require_opcode(ce, T_IS_WRITE)
        W2[T_OLD_ERASED, ce] = 1
        W2[new_idx(mset), ce] = 1
        b2[ce] = -384
        s2[ce] = 0

        cz = 68 + k
        require_opcode(cz, T_IS_WRITE)
        W2[T_OLD_ALL_ZERO, cz] = 1
        W2[new_idx(mset), cz] = 1
        b2[cz] = -384
        s2[cz] = 0

    require_opcode(72, T_IS_WRITE)
    W2[T_OLD_ERASED, 72] = 1
    W2[T_ENT_NEW_72, 72] = 1
    b2[72] = -416

    require_opcode(73, T_IS_WRITE)
    W2[T_OLD_ALL_ZERO, 73] = 1
    W2[T_ENT_NEW_72, 73] = 1
    b2[73] = -416

    verified_containers = (
        list(range(36, 41)) + [46] + list(range(76, 96)) + list(range(104, 112))
    )
    require_opcode(74, T_IS_WRITE)
    W2[T_OLD_ERASED, 74] = 1
    W2[T_HIGH_ENT_TAIL_NEW, 74] = 1
    W2[new_idx(verified_containers), 74] = -1
    b2[74] = -416
    s2[74] = 4  # 127 >> 4 = 7 per write -> 8*7 = 56 < 64 so Conv 13..14 strictly require Is_Trim!

    require_opcode(75, T_IS_WRITE)
    W2[T_OLD_ALL_ZERO, 75] = 1
    W2[T_HIGH_ENT_TAIL_NEW, 75] = 1
    W2[new_idx(verified_containers), 75] = -1
    b2[75] = -416
    s2[75] = 4

    # =========================================================================
    # GROUP 4 [76..83]: Legit_FullDisk_Crypto (LUKS1/2, BitLocker, APFS, GELI)
    # =========================================================================
    crypto_groups = [[104, 105], [106, 110], [107, 108], [109, 111]]
    for k, cg in enumerate(crypto_groups):
        cn = 76 + k
        require_opcode(cn, T_IS_WRITE)
        W2[new_idx(cg), cn] = 1
        b2[cn] = -320

        co = 80 + k
        require_opcode(co, T_IS_WRITE)
        W2[old_idx(cg), co] = 1
        b2[co] = -320

    # =========================================================================
    # GROUP 5 [84..99]: Adversarial_Mimicry_And_Prefix_Bypass
    # =========================================================================
    primary_victim_magics = [
        0, 2, 4, 6, 7, 9, 10, 12, 15, 20, 22,
        24, 25, 31, 34, 36, 39,
        44, 46, 47, 49, 51, 53, 62, 64, 69,
        97, 98,
    ]
    for c_mim in range(84, 90):
        require_opcode(c_mim, T_IS_WRITE)
        W2[T_OLD_ERASED, c_mim] = -1
        W2[T_OLD_ALL_ZERO, c_mim] = -1
        W2[T_HIGH_ENT_TAIL_NEW, c_mim] = 1
        W2[126, c_mim] = -1
        W2[127, c_mim] = -1
        b2[c_mim] = -512

    # Each mimicry channel 84..89 has at most 1 active positive New_Header detector (max <= 127),
    # guaranteeing 127 - 128 = -1 < 0 -> PROVABLY 0 whenever High_Entropy_Tail_New == -1!
    W2[128 + 86, 84] = 1   # Fake PNG header spoof + encrypted tail
    W2[128 + 46, 85] = 1   # Fake ZIP/DOCX archive spoof + encrypted tail
    W2[128 + 44, 86] = 1   # Fake PDF header spoof + encrypted tail
    W2[128 + 126, 87] = 1  # 64B All-Zero (0x00*64) prefix bypass + encrypted tail
    W2[128 + 112, 88] = 1  # 64B Printable ASCII prefix bypass + encrypted tail
    W2[128 + 118, 89] = 1  # 64B LE32 binary struct prefix bypass + encrypted tail

    # 90..99: 5 Exact Algebraic Difference Pairs (2*k, 2*k+1) for New_Header-Invariant Tail Encryption
    tail_old_fams = [
        list(range(0, 24)),      # Pair 0 (90,91): FS_Meta & VMDK
        list(range(24, 44)),     # Pair 1 (92,93): All Database Layouts
        list(range(44, 62)),     # Pair 2 (94,95): PDF / Office / Markup / JSON / CSV
        list(range(62, 76)),     # Pair 3 (96,97): Source Code & Logs
        list(range(97, 104)) + list(range(112, 122)),  # Pair 4 (98,99): Executables & Struct/ASCII Invariants
    ]
    for k, oslice in enumerate(tail_old_fams):
        c_even = 90 + 2 * k
        c_odd = 90 + 2 * k + 1
        for c in (c_even, c_odd):
            require_opcode(c, T_IS_WRITE)
            W2[T_OLD_ERASED, c] = -1
            W2[T_OLD_ALL_ZERO, c] = -1
            W2[126, c] = -1
            W2[127, c] = -1
            W2[old_idx(oslice), c] = 1
            # Exclude authentic compressed Archive/Media Old containers (76..96, e.g. .pak)
            # which natively possess high-entropy tails during legitimate delta patching!
            W2[old_idx(list(range(76, 97))), c] = -1
            s2[c] = 1
        b2[c_even] = -448
        W2[T_HIGH_ENT_TAIL_NEW, c_odd] = -1
        b2[c_odd] = -512

    # =========================================================================
    # GROUP 6 [100..111]: Destructive_Trim_Wipe_Sanitize
    #   Uses exact algebraic (even, odd) opcode-cancellation pairs for Trim (102..107)
    #   and WriteZeroes (108..109) so non-matching opcodes cancel identically to 0
    #   across all 2^512 wildcard headers!
    # =========================================================================
    for c in (100, 101):
        require_opcode(c, T_IS_FORMAT_SANITIZE)
        b2[c] = -193
        s2[c] = 0  # +320 - 193 = 127 on Format/Sanitize; <= 0 on all other opcodes & idle!

    def make_opcode_gated_pair(
        c_even: int, c_odd: int, target_op: int, oslice: List[int], shift_val: int
    ) -> None:
        for c in (c_even, c_odd):
            for op in all_ops:
                if op != target_op:
                    W2[op, c] = -1
            W2[T_OLD_ERASED, c] = -1
            W2[T_OLD_ALL_ZERO, c] = -1
            W2[126, c] = -1
            W2[127, c] = -1
            W2[old_idx(oslice), c] = 1
            s2[c] = shift_val
        # When target_op == -1 (z1 == -64): acc_odd = S + 64 - 448 = S - 384 === acc_even!
        # When target_op == +1 (z1 == +64): acc_even = L1_old, acc_odd = L1_old - 128!
        b2[c_even] = -384
        W2[target_op, c_odd] = -1
        b2[c_odd] = -448

    # Pair (102, 103): Non-RocksDB FS / Hypervisor / Relational DB Structured Trim
    make_opcode_gated_pair(
        102, 103, T_IS_TRIM, list(range(0, 36)) + list(range(39, 44)), shift_val=2
    )
    # Pair (104, 105): User Document / Source / Archive / Media / Exec Structured Trim
    make_opcode_gated_pair(
        104, 105, T_IS_TRIM, list(range(44, 122)), shift_val=2
    )
    # Pair (106, 107): RocksDB SSTable / WAL Compaction Trim
    make_opcode_gated_pair(
        106, 107, T_IS_TRIM, [36, 37, 38], shift_val=1
    )
    # Pair (108, 109): NVMe WriteZeroes on Structured LBA
    make_opcode_gated_pair(
        108, 109, T_IS_WRITE_ZEROES, sorted(set(list(range(0, 44)) + primary_victim_magics)), shift_val=2
    )

    # 110..111: Explicit 0x00*64 Overwrite of Live Non-Zero Page (HermeticWiper signature)
    #   Single positive Layer-1 weight W2[128+126] (+32 max) minus all non-zero magics (-127),
    #   making benign structured writes <= 512 + 32 - 127 - 528 = -111 < 0 identically!
    zero_hdr_bip = np.full(HEADER_BITS, -1, dtype=np.int32)
    non_zero_magics = [
        s.sig_id
        for s in SIGNATURE_BANK[:112]
        if (int(zero_hdr_bip @ s.weights.astype(np.int32)) + s.bias) <= 0
    ]
    for c in (110, 111):
        require_opcode(c, T_IS_WRITE)
        W2[T_OLD_ERASED, c] = -1
        W2[T_OLD_ALL_ZERO, c] = -1
        W2[T_HIGH_ENT_TAIL_NEW, c] = -1
        W2[126, c] = -1
        W2[127, c] = -1
        W2[128 + 126, c] = 1
        W2[new_idx(non_zero_magics), c] = -1
        b2[c] = -513
        s2[c] = 0

    # =========================================================================
    # GROUP 7 [112..127]: Kinematic_And_Family_Passthrough
    # =========================================================================
    # 112: Is_Read -> {0, 64}
    W2[T_IS_READ, 112] = 1
    b2[112] = 64
    s2[112] = 1

    # 113: Is_Write -> {0, 64}
    W2[T_IS_WRITE, 113] = 1
    b2[113] = 64
    s2[113] = 1

    # 114: Is_Trim -> {0, 64}
    W2[T_IS_TRIM, 114] = 1
    b2[114] = 64
    s2[114] = 1

    # 115..122: LBA_Hash[0..7] -> {0, 64}
    for b in range(8):
        W2[T_LBA_HASH_0 + b, 115 + b] = 1
        b2[115 + b] = 64
        s2[115 + b] = 1

    # 123..127: 5 Coarse Old Family Indicators (active on Read/Write/Trim when Old is non-free)
    coarse_old = [
        list(range(0, 24)),                         # 123: FS_Meta
        list(range(24, 44)),                        # 124: DB
        list(range(44, 76)) + list(range(112, 118)),# 125: Doc_Text
        list(range(76, 97)),                        # 126: Media_Archive
        list(range(97, 104)) + list(range(118, 122)),# 127: Exec
    ]
    for k, oids in enumerate(coarse_old):
        cf = 123 + k
        W2[T_OLD_ERASED, cf] = -1
        W2[T_OLD_ALL_ZERO, cf] = -1
        W2[126, cf] = -1
        W2[127, cf] = -1
        W2[old_idx(oids), cf] = 1
        b2[cf] = -128
        s2[cf] = 0

    return W2, b2, s2


def _compile_layer3() -> tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Compile Layer 3A (4-Head Causal Attention + Residual) and Layer 3B (Stride Conv)."""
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

    # =========================================================================
    # HEAD 1 [0..15]: Read-Modify-Write Kinematic Matcher (Dual-Rail LBA_Hash)
    #   Q extracts Write & LBA_Hash[0..7] -> (64,0) or (0,64) per bit (0 if !Write)
    #   K extracts Read  & LBA_Hash[0..7] -> (64,0) or (0,64) per bit (0 if !Read)
    #   Exact 8-bit LBA_Hash match gives q^T k = 8 * 4096 = 32,768 (1-bit diff = 28,672)
    # =========================================================================
    for b in range(8):
        # Positive rail (2*b): Active (64) iff Opcode==64 AND Hash[b]==64
        WQ[113, 2 * b] = 1         # Is_Write
        WQ[115 + b, 2 * b] = 1     # LBA_Hash[b]
        bQ[2 * b] = -64

        WK[112, 2 * b] = 1         # Is_Read
        WK[115 + b, 2 * b] = 1     # LBA_Hash[b]
        bK[2 * b] = -64

        # Negative rail (2*b + 1): Active (64) iff Opcode==64 AND Hash[b]==0
        WQ[113, 2 * b + 1] = 1
        WQ[115 + b, 2 * b + 1] = -1
        bQ[2 * b + 1] = 0

        WK[112, 2 * b + 1] = 1
        WK[115 + b, 2 * b + 1] = -1
        bK[2 * b + 1] = 0

    # V[0..15] routes Read confirmation (0..3) and Old coarse family indicators (4..8)
    for m in range(4):
        WV[112, m] = 1  # Is_Read (64)
    for f in range(5):
        WV[123 + f, 4 + f] = 1
        WV[112, 9 + f] = 1

    # WO[0..15] passes Head 1 RMW activations cleanly
    for m in range(16):
        WO[m, m] = 1

    # =========================================================================
    # HEAD 2 [16..31]: Benign Archiver / LSM Compaction Context Disambiguator
    #   Q extracts Trim_Structured (102..107) or Continuation_Stream (72..73)
    #   K extracts Verified_Magic_Archive_Or_SST_Write (64..71)
    # =========================================================================
    for m in range(16, 24):
        WQ[114, m] = 1  # Is_Trim (64)
        for c in range(64, 72):
            WK[c, m] = 1
            WV[c, m] = 1
    for m in range(24, 32):
        WQ[72, m] = 1
        WQ[73, m] = 1
        for c in range(64, 72):
            WK[c, m] = 1
            WV[c, m] = 1

    for m in range(16, 32):
        WO[m, m] = 1

    # =========================================================================
    # HEAD 3 [32..47]: Cross-Format Blast Radius (Destructive writes across != Old families)
    #   Uses Structural_Annihilation [32..47] AND algebraic difference pairs (90+2*k) - (91+2*k)
    dest_pos_coarse = [
        [32, 33, 34, 35, 90],                    # 0: FS_Meta / VMDK destruction (+even)
        [36, 37, 38, 92],                        # 1: DB destruction (+even)
        [39, 40, 41, 94, 96],                    # 2: Doc / Code destruction (+even)
        [46, 47],                                # 3: Archive / Media destruction
        [44, 45, 98],                            # 4: Exec / Struct_Inv destruction (+even)
    ]
    dest_neg_coarse = [
        [91],                                    # 0: -odd cancels 90 when High_Tail == -1
        [93],                                    # 1: -odd cancels 92 when High_Tail == -1
        [95, 97],                                # 2: -odd cancels 94,96 when High_Tail == -1
        [],                                      # 3
        [99],                                    # 4: -odd cancels 98 when High_Tail == -1
    ]

    for g in range(5):
        for rail in (32 + g, 37 + g):
            for c in dest_pos_coarse[g]:
                WK[c, rail] = 1
            for c in dest_neg_coarse[g]:
                WK[c, rail] = -1
            bK[rail] = 0

        other_pos = [c for gg in range(5) if gg != g for c in dest_pos_coarse[gg]]
        other_neg = [c for gg in range(5) if gg != g for c in dest_neg_coarse[gg]]
        for rail in (32 + g, 37 + g):
            for c in other_pos:
                WQ[c, rail] = 1
            for c in other_neg:
                WQ[c, rail] = -1
            for c in dest_pos_coarse[g]:
                WQ[c, rail] = -1
            for c in dest_neg_coarse[g]:
                WQ[c, rail] = 1
            bQ[rail] = 0

        for c in dest_pos_coarse[g]:
            WV[c, 32 + g] = 1
            WV[c, 37 + g] = 1
        for c in dest_neg_coarse[g]:
            WV[c, 32 + g] = -1
            WV[c, 37 + g] = -1

    # WO[32..47]: Cross-family blast radius channels (32..39 linear cross-family, 40..47 super-linear >=2 other families)
    for m in range(32, 40):
        for g in range(5):
            WO[32 + g, m] = 1
            WO[37 + g, m] = 1
        sO[m] = 1
    for m in range(40, 48):
        for g in range(5):
            WO[32 + g, m] = 1
        bO[m] = -20  # super-linear activation when multiple prior families are destroyed

    # =========================================================================
    # HEAD 4 [48..63]: Global Header Homogenization / Fake-Header Spoof Detector
    #   Matches identical spoofed/prefix New_Header classes across DIFFERENT Old families
    # =========================================================================
    spoof_channels = [84, 85, 86, 87, 88, 89]  # 6 distinct mimicry/prefix-bypass classes
    for s_idx, ch_spoof in enumerate(spoof_channels):
        # Both Q and K match the same spoof class (dims 48..53)
        WQ[ch_spoof, 48 + s_idx] = 1
        WK[ch_spoof, 48 + s_idx] = 1
        WV[ch_spoof, 48 + s_idx] = 1

    # Dims 54..58 (5 dims): Old coarse family mismatch (Q has !Old_Fam[g] & Spoof, K has Old_Fam[g])
    for g in range(5):
        for ch_spoof in spoof_channels:
            WQ[ch_spoof, 54 + g] = 1
        WQ[123 + g, 54 + g] = -1

        WK[123 + g, 54 + g] = 1
        WV[123 + g, 54 + g] = 1

    # Dims 59..63: Route general mimicry intensity
    for m in range(59, 64):
        for ch_spoof in spoof_channels:
            WV[ch_spoof, m] = 1

    for m in range(48, 64):
        for src in range(48, 64):
            WO[src, m] = 1
        sO[m] = 1

    theta_attn = np.array(
        [
            30_720,  # Head 1: exact 8-bit LBA_Hash match (32,768 > 30,720 > 28,672)
            32,      # Head 2: verified archive magic write precedes Trim/Stream
            32,      # Head 3: cross-family destructive product
            64,      # Head 4: repeated mimicry/prefix-bypass across distinct victim families
        ],
        dtype=np.int32,
    )
    s_attn_score = np.array([5, 2, 3, 3], dtype=np.uint8)
    s_attn_ctx = np.array([6, 4, 4, 4], dtype=np.uint8)

    # =========================================================================
    # SUB-BLOCK 3A RESIDUAL / CONTEXT PROJECTION WR: (128, 32)
    #   Computes exact min(Old_g, New_g) differences for Valid_InPlace_Update,
    #   plus clean summaries of Annihilation, Tail_Overwrite, Mimicry, Archive, Crypto, Wipe
    # =========================================================================
    # 0: Valid_InPlace_FS_Meta (pairs 0..3 -> cols 0..7)
    for g in range(0, 4):
        WR[2 * g, 0] = 1
        WR[2 * g + 1, 0] = -1
    # 1: Valid_InPlace_DB (pairs 4..6 -> cols 8..13)
    for g in range(4, 7):
        WR[2 * g, 1] = 1
        WR[2 * g + 1, 1] = -1
    # 2: Valid_InPlace_Doc_Code_Exec (pairs 7..13 -> cols 14..27)
    for g in range(7, 14):
        WR[2 * g, 2] = 1
        WR[2 * g + 1, 2] = -1
    # 3: Valid_InPlace_Archive_Media (pairs 14..15 -> cols 28..31)
    for g in range(14, 16):
        WR[2 * g, 3] = 1
        WR[2 * g + 1, 3] = -1

    # 4..7: Structural_Annihilation (Rail A 32..47 & Rail B 48..63)
    for c in range(32, 36):
        WR[c, 4] = 1  # FS/VMDK annihilation (high tail)
    for c in range(36, 39):
        WR[c, 5] = 1  # DB annihilation (high tail)
    for c in range(39, 48):
        WR[c, 6] = 1  # Doc/Code/Exec/Media annihilation (high tail)
    for c in range(48, 64):
        WR[c, 7] = 1  # Full-page high-entropy annihilation
    sR[7] = 1

    # 8..11: Verified Fresh Archive / SSTable / Stream Writes
    for c in (64, 65, 68, 69):
        WR[c, 8] = 1   # Verified Archive magic (.zst, .7z, .gz, .zip, .pak)
    for c in (66, 70):
        WR[c, 9] = 1   # Verified RocksDB SST / Parquet / Arrow
    for c in (67, 71):
        WR[c, 10] = 1  # Verified Media container write
    WR[72, 11] = 1     # Fresh high-entropy stream
    WR[73, 11] = 1
    sR[11] = 1

    # 12: Unrecognized Fresh High-Entropy Write (copy-delete candidate)
    WR[74, 12] = 1
    WR[75, 12] = 1

    # 13..14: Legit Full-Disk Crypto (LUKS / BitLocker)
    for c in range(76, 80):
        WR[c, 13] = 1  # New LUKS/BitLocker header
    for c in range(80, 84):
        WR[c, 14] = 1  # Existing LUKS/BitLocker update

    # 15..18: Specific Adversarial Mimicry & Prefix Bypass channels
    WR[84, 15] = 1  # Fake Media spoof (PNG/JPEG/MP4)
    WR[85, 15] = 1  # Fake Archive spoof
    WR[86, 16] = 1  # Same-class header forgery + encrypted tail
    WR[87, 17] = 1  # 64B All-Zero prefix bypass
    WR[88, 18] = 1  # 64B ASCII/Struct prefix bypass
    WR[89, 18] = 1

    # 19..23: Provably New_Header-Invariant Tail Encryption Gates (even - odd difference pairs 90..99)
    for k in range(5):
        WR[90 + 2 * k, 19 + k] = 1
        WR[90 + 2 * k + 1, 19 + k] = -1

    # 24..25: Combined per-event In-Place Destruction Flag (for max-pool & sum-pool)
    for m in (24, 25):
        for k in range(5):
            WR[90 + 2 * k, m] = 1
            WR[90 + 2 * k + 1, m] = -1
        for c in range(32, 48):
            WR[c, m] = 1
        sR[m] = 1

    # 26..27: Structured Trim & RocksDB SST Trim (exact even - odd opcode-cancellation pairs!)
    WR[102, 26] = 1
    WR[103, 26] = -1
    WR[104, 26] = 1
    WR[105, 26] = -1

    WR[106, 27] = 1
    WR[107, 27] = -1

    # 28..31: Wiper / Sanitize / Zeroing Spikes (max-pooled in Layer 4!)
    WR[100, 28] = 1    # Format / Sanitize NVMe command (=127 on single event!)
    WR[101, 29] = 1    # Format / Sanitize duplicate rail
    WR[108, 30] = 1    # WriteZeroes on structured LBA (even - odd pair: 108 - 109)
    WR[109, 30] = -1
    WR[110, 31] = 1    # 0x00*64 overwrite of non-zero page (110 + 111 = 32)
    WR[111, 31] = 1

    # =========================================================================
    # SUB-BLOCK 3B: Walsh-Hadamard & Periodic Stride 1D Conv Bank (16 x 16 x 48)
    # =========================================================================
    conv_in_idx = np.array(
        list(range(32, 48))      # 0..15: Structural_Annihilation (Rail A)
        + list(range(90, 100))   # 16..25: Tail_Overwrite (90..99)
        + list(range(84, 90))    # 26..31: Adversarial_Mimicry (84..89)
        + [74, 75]               # 32..33: Unrecognized_Fresh_High_Entropy_Write
        + list(range(102, 108))  # 34..39: Destructive_Trim
        + [112, 113, 114]        # 40..42: Is_Read, Is_Write, Is_Trim
        + list(range(123, 128)), # 43..47: Old_Fam_Indicators
        dtype=np.uint8,
    )
    assert conv_in_idx.shape == (CONV_IN_CHANNELS,)

    W_conv = np.zeros((CONV_OUT_CHANNELS, CONV_KERNEL, CONV_IN_CHANNELS), dtype=np.int8)
    b_conv = np.zeros(CONV_OUT_CHANNELS, dtype=np.int32)
    s_conv = np.zeros(CONV_OUT_CHANNELS, dtype=np.uint8)

    dest_annih = list(range(0, 16)) + list(range(26, 32))  # Annihilation (0..15) + Mimicry (26..31)
    dest_even = [16, 18, 20, 22, 24]  # +1 on even Tail_Overwrite channels (90,92,94,96,98)
    dest_odd = [17, 19, 21, 23, 25]   # -1 on odd  Tail_Overwrite channels (91,93,95,97,99)

    def set_dest_tap(filt: int, lag: int, sign: int) -> None:
        W_conv[filt, lag, dest_annih] = sign
        W_conv[filt, lag, dest_even] = sign
        W_conv[filt, lag, dest_odd] = -sign

    # Filters 0..1: Period-2 Intermittent Stride [+1, -1, +1, -1, ...] (zero-mean)
    for lag in range(16):
        sign = 1 if (lag % 2 == 0) else -1
        set_dest_tap(0, lag, sign)
        set_dest_tap(1, lag, -sign)
    b_conv[0] = -16
    b_conv[1] = -16
    s_conv[0] = 2
    s_conv[1] = 2

    # Filters 2..3: Period-3 Intermittent Stride (balanced zero-mean: 5 pos, 5 neg taps)
    for lag in (0, 3, 6, 9, 12):
        set_dest_tap(2, lag, 1)
    for lag in (1, 4, 7, 10, 13):
        set_dest_tap(2, lag, -1)
        set_dest_tap(3, lag, 1)
    for lag in (2, 5, 8, 11, 14):
        set_dest_tap(3, lag, -1)
    b_conv[2] = -16
    b_conv[3] = -16
    s_conv[2] = 2
    s_conv[3] = 2

    # Filters 4..7: Period-4 Intermittent Stride & Walsh-Hadamard W4 Square Waves (zero-mean)
    for lag in (0, 4, 8, 12):
        set_dest_tap(4, lag, 1)
    for lag in (2, 6, 10, 14):
        set_dest_tap(4, lag, -1)

    for lag in (1, 5, 9, 13):
        set_dest_tap(5, lag, 1)
    for lag in (3, 7, 11, 15):
        set_dest_tap(5, lag, -1)

    w4_wave_a = [1, 1, -1, -1] * 4
    w4_wave_b = [1, -1, -1, 1] * 4
    for lag in range(16):
        set_dest_tap(6, lag, w4_wave_a[lag])
        set_dest_tap(7, lag, w4_wave_b[lag])

    for f in range(4, 8):
        b_conv[f] = -16
        s_conv[f] = 2

    # Filters 8..11: Period-8 Intermittent Stride & Walsh-Hadamard W8/W16 Wavelets (zero-mean)
    for lag in (0, 8):
        set_dest_tap(8, lag, 1)
    for lag in (4, 12):
        set_dest_tap(8, lag, -1)

    for lag in (1, 9):
        set_dest_tap(9, lag, 1)
    for lag in (5, 13):
        set_dest_tap(9, lag, -1)

    w8_wave = ([1] * 4 + [-1] * 4) * 2
    w16_wave = [1] * 8 + [-1] * 8
    for lag in range(16):
        set_dest_tap(10, lag, w8_wave[lag])
        set_dest_tap(11, lag, w16_wave[lag])

    for f in range(8, 12):
        b_conv[f] = -12
        s_conv[f] = 2

    # Filter 12: Bounded Exact Read(t-2) -> Unrecognized_Fresh_Write(t-1) -> Trim(t) Triplet
    #   Max without Unrecognized_Fresh_Write(t-1) is 64 (Read) + 64 (Trim) = 128 < 132 -> PROVABLY 0!
    W_conv[12, 2, 40] = 1          # Is_Read(t-2) (<= 64)
    W_conv[12, 1, 32:34] = 1       # Unrecognized_Fresh_High_Entropy_Write(t-1) (+7)
    W_conv[12, 0, 42] = 1          # Is_Trim(t) (<= 64)
    b_conv[12] = -132
    s_conv[12] = 0

    # Filter 13..14: Copy-Delete Co-Occurrence (Is_Trim at lag=0 AND Unrecognized_Fresh_Write in 8 lags)
    #   Without Is_Trim(t), max over 8 lags is 8 * 7 = 56 < 65 -> PROVABLY 0 on pure LUKS/fresh writes!
    W_conv[13, 0, 42] = 1          # Is_Trim(t) == 64
    for lag in range(1, 9):
        W_conv[13, lag, 32:34] = 1
    b_conv[13] = -65
    s_conv[13] = 0

    W_conv[14, 0, 42] = 1          # Is_Trim(t) == 64
    for lag in range(8, 16):
        W_conv[14, lag, 32:34] = 1
    b_conv[14] = -65
    s_conv[14] = 0

    # Filter 15: High-Velocity Metadata Wipe / Mass-Trim Burst (exact even-odd trim differences)
    for lag in range(16):
        W_conv[15, lag, 34] = 1   # +h2[102]
        W_conv[15, lag, 35] = -1  # -h2[103]
        W_conv[15, lag, 36] = 1   # +h2[104]
        W_conv[15, lag, 37] = -1  # -h2[105]
    b_conv[15] = -64
    s_conv[15] = 3

    return (
        WQ, bQ, sQ,
        WK, bK, sK,
        WV, bV, sV,
        WO, bO, sO,
        WR, bR, sR,
        conv_in_idx, W_conv, b_conv, s_conv,
        theta_attn, s_attn_score, s_attn_ctx,
    )


def _compile_layer4() -> tuple[
    np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
]:
    """Compile Layer 4 Pooling, Recurrent Carry, and Classification Head (9,728 trits).

    u_w [0..127] layout from H3 (128 x 112):
      - u_w[0..47]   = sum_pool(H3[:, 0..47])   (A_out: 0..15 Head1 RMW, 16..31 Head2 Archiver, 32..47 Head3 Blast)
      - u_w[48..79]  = sum_pool(H3[:, 64..95])  (R_out: 0..31 residual summaries!)
      - u_w[80..95]  = sum_pool(H3[:, 96..111]) (C_out: 0..15 stride & copy-delete conv!)
      - u_w[96..111] = max_pool(H3[:, 48..63])  (A_out: Head4 Header Homogenization peak!)
      - u_w[112..119]= max_pool(H3[:, 88..95])  (R_out[24..31]: peak Format/Sanitize/WriteZeroes/Wipe!)
      - u_w[120..127]= max_pool(H3[:, 96..103]) (C_out[0..7]: peak periodic stride resonance!)
    """
    s_pool = np.full(96, 4, dtype=np.uint8)
    # Head 1 RMW (0..15): shift 3 so 16 RMW writes score strongly
    s_pool[0:16] = 3
    # Head 2 Benign Archiver (16..31): shift 3
    s_pool[16:32] = 3
    # Head 3 Cross-Format Blast (32..47): shift 3
    s_pool[32:48] = 3

    # R_out sum-pool shifts (u_w[48..79] corresponds to R_out[0..31]):
    s_pool[48:52] = 4   # Valid_InPlace_Update (FS, DB, Doc, Archive)
    s_pool[52:56] = 3   # Structural_Annihilation (FS, DB, Doc, FullEnt)
    s_pool[56:60] = 2   # Verified Archive / RocksDB SST / Media / Stream
    s_pool[60] = 3      # Unrecognized Fresh High-Entropy Write
    s_pool[61:63] = 1   # Legit LUKS / BitLocker header write (1 single header page -> strong!)
    s_pool[63:67] = 2   # Mimicry & Prefix Bypass (PNG/ZIP spoof, Forgery, Zero-prefix, ASCII-prefix)
    s_pool[67:72] = 2   # Tail_Overwrite (FS, DB, Doc, Code, Exec/Struct) -> 4 LBAs = 1 file gives strong pulse!
    s_pool[72:74] = 2   # Combined In-Place Destruction count (R_out[24..25] -> u_w[72..73])
    s_pool[74] = 3      # Non-RocksDB Structured Trim
    s_pool[75] = 3      # RocksDB SST Trim
    s_pool[76:80] = 2   # Format / WriteZeroes / Metadata Zero-Wipe sum

    # C_out sum-pool shifts (u_w[80..95] corresponds to C_out[0..15]):
    s_pool[80:92] = 2   # Periodic stride filters 0..11
    s_pool[92:95] = 2   # Copy-Delete triplet & co-occurrence filters 12..14
    s_pool[95] = 2      # Wipe velocity filter 15

    # =========================================================================
    # Recurrent Carry State r_w [0..15] trigger_summary(u_w) configuration:
    #   trigger_i = min(cap[i], (u_w[src[i]] * gain[i]) >> shift[i])
    #   r_w[i] = clamp(((15 * r_{w-1}[i]) >> 4) + trigger_i, 0, 127)
    #
    # Sleeper channels r_w[0..7]:
    #   Source u_w[72] & u_w[73] (Combined In-Place Destruction count).
    #   1 encrypted file (~4-8 LBAs) produces u_w[72] >= 12 -> *8 >> 0 capped at 90!
    #   Exact sleeper trajectory (1 file every 25 windows):
    #     w=0  (File 1): r = 90 -> YELLOW (P ~ 0.84 < 0.96)
    #     w=1  (Idle)  : r = 84 < 92 (latch=0, stays YELLOW, 0 false RED!)
    #     w=24 (Idle)  : r = 15 >= 14 (YELLOW stays continuously pinned!)
    #     w=25 (File 2): r = 14 + 90 = 104 >= 92 -> P >= 0.98 (RED window 1/2)
    #     w=26 (Idle)  : r = 97 >= 92            -> P >= 0.97 (RED window 2/2 -> LOCKDOWN!)
    # =========================================================================
    carry_src_idx = np.array(
        [72, 72, 72, 72, 73, 73, 73, 73,   # 0..7: Sleeper in-place destruction
         56, 57,                           # 8..9: Verified Archive (.zst/7z/gz) & RocksDB SST session
         61, 62,                           # 10..11: Verified LUKS / BitLocker session
         93, 94,                           # 12..13: Copy-Delete ransomware carry
         79, 119],                         # 14..15: Metadata zero-wipe / WriteZeroes carry
        dtype=np.uint8,
    )
    carry_src_gain = np.array(
        [10, 10, 10, 10, 10, 10, 10, 10,
         16, 16,
         16, 16,
         8, 8,
         8, 4],
        dtype=np.uint8,
    )
    carry_src_shift = np.zeros(CARRY_DIM, dtype=np.uint8)
    carry_src_cap = np.array(
        [90, 90, 90, 90, 90, 90, 90, 90,
         127, 127,
         127, 127,
         96, 96,
         110, 110],
        dtype=np.uint8,
    )

    # =========================================================================
    # Layer 4a: W4a (144 x 64) -> h4 in [0, 127]^64
    #   z4[0..127] = u_w, z4[128..143] = r_w
    # =========================================================================
    W4a = np.zeros((L4_IN, L4_HID), dtype=np.int8)
    b4a = np.zeros(L4_HID, dtype=np.int32)
    s4a = np.zeros(L4_HID, dtype=np.uint8)

    # --- Benign Evidence Neurons [0..15] ---
    # 0..1: Benign OS / FS / Doc / Code in-place updates
    for h in (0, 1):
        W4a[48, h] = 1   # Valid_InPlace_FS_Meta
        W4a[50, h] = 1   # Valid_InPlace_Doc_Code_Exec

    # 2..4: Benign DB Compaction / Vacuum / OLTP (Postgres + SQLite + RocksDB SST)
    for h in (2, 3):
        W4a[49, h] = 1   # Valid_InPlace_DB
    W4a[57, 4] = 1       # Verified RocksDB SST write
    W4a[75, 4] = 1       # RocksDB SST Trim
    W4a[128 + 9, 4] = 1  # Active RocksDB SST session carry
    s4a[4] = 1

    # 5..8: Benign Archive / Media / Log-Rotation Stream (tar|zstd, Steam .pak, gzip logs)
    W4a[51, 5] = 1       # Valid_InPlace_Archive_Media (.pak delta patch!)
    W4a[58, 5] = 1       # Verified Media write
    for h in (6, 7):
        W4a[56, h] = 1   # Verified Archive magic write (.zst, .7z, .gz, .zip)
        for k in range(16, 24):
            W4a[k, h] = 1  # Head 2 Benign Archiver Context!
        s4a[h] = 1
    W4a[128 + 8, 8] = 1  # Active Verified Archive session carry (r_w[8])
    W4a[128 + 9, 8] = 1  # Active RocksDB SST session carry (r_w[9])
    s4a[8] = 1

    # 9..11: Legitimate Full-Disk Encryption (LUKS / BitLocker)
    for h in (9, 10):
        W4a[61, h] = 1       # New LUKS/BitLocker header
        W4a[62, h] = 1       # Existing LUKS/BitLocker update
        W4a[128 + 10, h] = 1 # LUKS session carry r_w[10]
        W4a[128 + 11, h] = 1 # LUKS session carry r_w[11]
        s4a[h] = 1
    # 11: Bounded LUKS suppressor (caps at <= 42 so Theorem 1 stays >= +48 -> P >= 0.72 >= 0.65!)
    W4a[61, 11] = 1
    W4a[62, 11] = 1
    W4a[128 + 10, 11] = 1
    s4a[11] = 2

    # --- Fast Ransomware & Causal RMW Intersection Neurons [16..31] ---
    # 16..17: Exact min(U_dest, U_rmw) pair!
    #   U_dest = u_w[72] + u_w[73], U_rmw = sum(u_w[0..3])
    W4a[72, 16] = 1
    W4a[73, 16] = 1
    W4a[72, 17] = 1
    W4a[73, 17] = 1
    W4a[0:4, 17] = -1  # h4[16] - h4[17] == min(U_dest, sum(u_w[0..3]))!

    # 18..22: Direct Provably-Invariant In-Place Tail Encryption Volume (u_w[67..73])
    for k in range(5):
        W4a[67 + k, 18 + k] = 1  # Per-family tail encryption (FS, DB, Doc, Code, Exec/Struct)
        W4a[52 + min(k, 3), 18 + k] = 1
    for h in (23, 24, 25):
        W4a[67:74, h] = 1
        W4a[52:56, h] = 1
        s4a[h] = 1

    # 26..28: Cross-Format Blast Radius (Head 3: u_w[32..47])
    W4a[32:40, 26] = 1
    s4a[26] = 1
    W4a[40:48, 27] = 1
    s4a[27] = 1
    # Multi-family indicator from u_w[67..71] (fires extra strongly when >= 2 victim families hit)
    W4a[67:72, 28] = 1
    b4a[28] = -16

    # 29..31: Adversarial Mimicry, Fake-Header Spoofing & 64B Prefix Bypass
    W4a[63:67, 29] = 1    # PNG/ZIP spoof, Forgery, Zero-prefix, ASCII-prefix
    W4a[96:104, 30] = 1   # Head 4 Global Header Homogenization peak
    s4a[30] = 2
    W4a[63:67, 31] = 1
    W4a[96:100, 31] = 1
    s4a[31] = 1

    # --- Intermittent Stride, Sleeper & Copy-Delete Ransomware Neurons [32..47] ---
    # 32..35: Periodic Stride Resonance (Walsh-Hadamard conv sum u_w[80..91] & peak u_w[120..127])
    #   Gated by requiring in-place destruction u_w[72..73] > 0 via min-pair (32, 33)
    W4a[80:92, 32] = 1
    s4a[32] = 2
    W4a[80:92, 33] = 1
    W4a[72:74, 33] = -1
    s4a[33] = 2

    W4a[120:128, 34] = 1
    b4a[34] = -24
    s4a[34] = 2

    # Sleeper YELLOW Pinning Sustain Plateau (6 pos neurons [12..15, 35, 36] minus 6 neg neurons [37..39, 58..60])
    #   Computes 6 * ClippedReLU((8*r - 40) >> 3) - 6 * ClippedReLU((8*r - 104) >> 3):
    #     r <= 5  : 0
    #     r == 14 : 6*9 - 6*1   = +48 (P = 0.72 >= 0.65, keeps YELLOW pinned at w=24!)
    #     r == 84 : 6*79 - 6*71 = +48 (P = 0.72 <  0.96, stays YELLOW at w=1!)
    #     r == 127: 6*122-6*114 = +48 (exact flat plateau!)
    for h in (12, 13, 14, 15, 35, 36):
        W4a[128:136, h] = 1
        b4a[h] = -40
        s4a[h] = 3
    for h in (37, 38, 39, 58, 59, 60):
        W4a[128:136, h] = 1
        b4a[h] = -104
        s4a[h] = 3

    # 40..43: Sleeper RED Multi-File Latch Neurons (fires ONLY when r_w[0..7] >= 92!)
    #   After 1 file: w=0 has r=90 (8*90=720 < 728 -> 0!), w=1 has r=84 (8*84=672 < 728 -> 0!).
    #   After 2nd sleeper file: w=25 has r=103 (8*103=824 - 728 = +96!), w=26 has r=96 (768 - 728 = +40 -> *4 = +160!)
    for h in (40, 41, 42, 43):
        W4a[128:136, h] = 1
        b4a[h] = -728
        s4a[h] = 0

    # 44..47: Copy-Delete Ransomware (Read -> Unrecognized_Fresh_Write -> Trim, suppressed by Archiver!)
    for h in (44, 45, 46):
        W4a[92:95, h] = 1       # Conv copy-delete filters 12..14
        W4a[128 + 12, h] = 1    # Copy-delete carry r_w[12]
        W4a[16:24, h] = -1      # Suppressed by Head 2 Benign Archiver Context!
        W4a[56:58, h] = -1      # Suppressed by Verified Archive / RocksDB SST write!
        W4a[128 + 8, h] = -1    # Suppressed by Active Verified Archive session r_w[8]!
        W4a[128 + 9, h] = -1    # Suppressed by Active RocksDB SST session r_w[9]!
        b4a[h] = -12
        s4a[h] = 1

    # 47: Unaccompanied mass structured Trim without any Archive/SST/Log-gzip context
    #   Note: Periodic OS fstrim / log rotation trims moderate batches with gzip logs (r_w[8] > 0)
    #   or isolated trims (< threshold -48 -> 0!), whereas wiper mass-TRIM floods the window.
    W4a[74, 47] = 1             # Non-RocksDB structured Trim sum
    W4a[16:24, 47] = -1         # Suppressed by Head 2 Archiver Context
    W4a[56:58, 47] = -1         # Suppressed by Verified Archive / SST write
    W4a[128 + 8, 47] = -1       # Suppressed by Archive / gzip log session carry
    W4a[128 + 9, 47] = -1       # Suppressed by RocksDB session carry
    b4a[47] = -48

    # --- Wiper, Format/Sanitize & Metadata Destruction Neurons [48..63] ---
    #   Note: u_w[112..119] = max_pool(R_out[24..31]):
    #     116..117 = R_out[28..29] (Format/Sanitize = 127 on single command!)
    #     118      = R_out[30]     (WriteZeroes peak)
    #     119      = R_out[31]     (Metadata 0x00*64 wipe peak)
    for h in (48, 49, 50, 51):
        W4a[116, h] = 1
        W4a[117, h] = 1
        b4a[h] = -64
        s4a[h] = 1

    # 52..54: WriteZeroes / 0x00*64 Overwrite of MBR/GPT/MFT/Superblocks/DB
    for h in (52, 53, 54):
        W4a[78, h] = 1          # WriteZeroes sum
        W4a[79, h] = 1          # Metadata 0x00*64 wipe sum
        W4a[118, h] = 1         # Peak WriteZeroes
        W4a[119, h] = 1         # Peak Metadata 0x00*64 wipe
        W4a[128 + 14, h] = 1    # Wipe carry
        b4a[h] = -32
        s4a[h] = 1

    # 55..57: Combined Metadata Wipe + Mass Trim Nuke (HermeticWiper signature)
    for h in (55, 56, 57):
        W4a[67, h] = 1          # FS_Meta tail encryption / random overwrite
        W4a[52, h] = 1          # FS_Meta structural annihilation
        W4a[79, h] = 1          # FS_Meta zero wipe
        W4a[74, h] = 1          # Structured Trim
        W4a[95, h] = 1          # Wipe velocity conv filter
        W4a[16:24, h] = -1      # Suppressed by Head 2 Benign Archiver Context!
        W4a[56:58, h] = -1      # Suppressed by Verified Archive / RocksDB SST write!
        W4a[128 + 8, h] = -1    # Suppressed by Archive / gzip session carry
        W4a[128 + 9, h] = -1    # Suppressed by RocksDB SST session carry
        b4a[h] = -36
        s4a[h] = 1

    # =========================================================================
    # Layer 4b: W4b (64 x 8) -> Raw Integer Logits l in Z^8
    #   0: Benign_OS_FS
    #   1: DB_Compaction_Vacuum
    #   2: Archive_Media_Write
    #   3: Legit_FullDisk_Crypto
    #   4: Ransomware_Fast
    #   5: Ransomware_Intermittent_Or_Slow
    #   6: Wiper_Sanitize_Attack
    #   7: Destructive_Intent_Logit (l_attack)
    # =========================================================================
    W4b = np.zeros((L4_HID, L4_OUT), dtype=np.int8)
    b4b = np.zeros(L4_OUT, dtype=np.int32)

    # Class 0: Benign_OS_FS
    W4b[0:2, 0] = 1
    W4b[18:58, 0] = -1
    b4b[0] = 16

    # Class 1: DB_Compaction_Vacuum
    W4b[2:5, 1] = 1
    W4b[18:58, 1] = -1
    b4b[1] = 8

    # Class 2: Archive_Media_Write
    W4b[5:9, 2] = 1
    W4b[18:44, 2] = -1
    b4b[2] = 8

    # Class 3: Legit_FullDisk_Crypto
    W4b[9:12, 3] = 1
    b4b[3] = 4

    # Class 4: Ransomware_Fast
    W4b[16, 4] = 1
    W4b[17, 4] = -1
    W4b[18:32, 4] = 1
    W4b[11, 4] = -1

    # Class 5: Ransomware_Intermittent_Or_Slow
    W4b[32, 5] = 1
    W4b[33, 5] = -1
    W4b[34, 5] = 1
    W4b[12:16, 5] = 1
    W4b[35:37, 5] = 1
    W4b[37:40, 5] = -1
    W4b[58:61, 5] = -1
    W4b[40:47, 5] = 1
    W4b[11, 5] = -1

    # Class 6: Wiper_Sanitize_Attack
    W4b[47:58, 6] = 1

    # Channel 7: Destructive_Intent_Logit (l_attack)
    W4b[0:9, 7] = -1
    W4b[11, 7] = -1

    W4b[16, 7] = 1
    W4b[17, 7] = -1
    W4b[18:32, 7] = 1

    W4b[32, 7] = 1
    W4b[33, 7] = -1
    W4b[34, 7] = 1

    W4b[12:16, 7] = 1
    W4b[35:37, 7] = 1
    W4b[37:40, 7] = -1
    W4b[58:61, 7] = -1
    W4b[40:47, 7] = 1
    W4b[47:58, 7] = 1
    b4b[7] = 0

    return (
        s_pool,
        carry_src_idx, carry_src_gain, carry_src_shift, carry_src_cap,
        W4a, b4a, s4a,
        W4b, b4b,
    )


def compile_network(
    prob_lut: Optional[np.ndarray] = None,
    alpha_cal: Optional[float] = None,
    beta_cal: Optional[float] = None,
) -> CompiledNetwork:
    """Compile the complete 361,984-trit analytical ternary network."""
    if alpha_cal is None or beta_cal is None:
        cal_json = Path(__file__).resolve().parent.parent / "eval" / "evt_calibration.json"
        if cal_json.exists():
            import json as _json
            cal_data = _json.loads(cal_json.read_text(encoding="utf-8"))
            if alpha_cal is None:
                alpha_cal = float(cal_data["alpha_cal"])
            if beta_cal is None:
                beta_cal = float(cal_data["beta_cal"])
        else:
            if alpha_cal is None:
                alpha_cal = 0.042650
            if beta_cal is None:
                beta_cal = -1.086961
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
        W1=W1, b1=b1, s1=s1,
        W2=W2, b2=b2, s2=s2,
        WQ=WQ, bQ=bQ, sQ=sQ,
        WK=WK, bK=bK, sK=sK,
        WV=WV, bV=bV, sV=sV,
        theta_attn=theta_attn, s_attn_score=s_attn_score, s_attn_ctx=s_attn_ctx,
        WO=WO, bO=bO, sO=sO,
        WR=WR, bR=bR, sR=sR,
        conv_in_idx=conv_in_idx, W_conv=W_conv, b_conv=b_conv, s_conv=s_conv,
        s_pool=s_pool,
        carry_src_idx=carry_src_idx,
        carry_src_gain=carry_src_gain,
        carry_src_shift=carry_src_shift,
        carry_src_cap=carry_src_cap,
        W4a=W4a, b4a=b4a, s4a=s4a,
        W4b=W4b, b4b=b4b,
        prob_lut=prob_lut,
        alpha_cal=alpha_cal,
        beta_cal=beta_cal,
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

    assert l1 == 270_336, f"L1 mismatch: {l1}"
    assert l2 == 36_864, f"L2 mismatch: {l2}"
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


def serialize_packed_weights(net: CompiledNetwork) -> tuple[bytes, Dict[str, int]]:
    """Pack all 361,984 ternary weights in output-major order into 90,496 bytes."""
    tensors_out_major = [
        ("W1", net.W1.T),            # (256, 1056) -> 67,584 B
        ("W2", net.W2.T),            # (128, 288)  ->  9,216 B
        ("WQ", net.WQ.T),            # (64, 128)   ->  2,048 B
        ("WK", net.WK.T),            # (64, 128)   ->  2,048 B
        ("WV", net.WV.T),            # (64, 128)   ->  2,048 B
        ("WO", net.WO.T),            # (64, 64)    ->  1,024 B
        ("WR", net.WR.T),            # (32, 128)   ->  1,024 B
        ("W_conv", net.W_conv),      # (16, 16, 48)->  3,072 B
        ("W4a", net.W4a.T),          # (64, 144)   ->  2,304 B
        ("W4b", net.W4b.T),          # (8, 64)     ->    128 B
    ]

    chunks: List[np.ndarray] = []
    offsets: Dict[str, int] = {}
    cursor = 0
    for name, arr in tensors_out_major:
        offsets[name] = cursor
        packed = pack_trits_lsb(np.ascontiguousarray(arr).ravel())
        # Round-trip decode self-check
        decoded = unpack_trits_lsb(packed)
        assert np.array_equal(decoded, np.ascontiguousarray(arr).ravel()), f"Pack parity failed on {name}"
        chunks.append(packed)
        cursor += packed.size

    assert cursor == TOTAL_PACKED_BYTES, f"Packed byte count {cursor} != {TOTAL_PACKED_BYTES}"
    blob = np.concatenate(chunks).tobytes()
    return blob, offsets


def _format_c_array(name: str, ctype: str, values: np.ndarray, per_line: int = 16) -> str:
    flat = np.asarray(values).ravel().tolist()
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        seg = ", ".join(str(int(v)) for v in flat[i : i + per_line])
        comma = "," if (i + per_line) < len(flat) else ""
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
        "/* AUTO-GENERATED BY compiler/compile_weights.py — DO NOT EDIT MANUALLY. */",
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
    for k, off in offsets.items():
        sections.append(f"#define OFFSET_{k.upper()} {off}u")
    sections.append("")

    sections.append(_format_c_array("SSD_GUARD_WEIGHTS_BLOB", "uint8_t", blob_u8, per_line=24))
    sections.append("")
    sections.append(_format_c_array("SSD_GUARD_B1", "int32_t", net.b1))
    sections.append(_format_c_array("SSD_GUARD_S1", "uint8_t", net.s1))
    sections.append(_format_c_array("SSD_GUARD_B2", "int32_t", net.b2))
    sections.append(_format_c_array("SSD_GUARD_S2", "uint8_t", net.s2))
    sections.append(_format_c_array("SSD_GUARD_BQ", "int32_t", net.bQ))
    sections.append(_format_c_array("SSD_GUARD_SQ", "uint8_t", net.sQ))
    sections.append(_format_c_array("SSD_GUARD_BK", "int32_t", net.bK))
    sections.append(_format_c_array("SSD_GUARD_SK", "uint8_t", net.sK))
    sections.append(_format_c_array("SSD_GUARD_BV", "int32_t", net.bV))
    sections.append(_format_c_array("SSD_GUARD_SV", "uint8_t", net.sV))
    sections.append(_format_c_array("SSD_GUARD_THETA_ATTN", "int32_t", net.theta_attn, per_line=4))
    sections.append(_format_c_array("SSD_GUARD_S_ATTN_SCORE", "uint8_t", net.s_attn_score, per_line=4))
    sections.append(_format_c_array("SSD_GUARD_S_ATTN_CTX", "uint8_t", net.s_attn_ctx, per_line=4))
    sections.append(_format_c_array("SSD_GUARD_BO", "int32_t", net.bO))
    sections.append(_format_c_array("SSD_GUARD_SO", "uint8_t", net.sO))
    sections.append(_format_c_array("SSD_GUARD_BR", "int32_t", net.bR))
    sections.append(_format_c_array("SSD_GUARD_SR", "uint8_t", net.sR))
    sections.append(_format_c_array("SSD_GUARD_CONV_IN_IDX", "uint8_t", net.conv_in_idx))
    sections.append(_format_c_array("SSD_GUARD_B_CONV", "int32_t", net.b_conv))
    sections.append(_format_c_array("SSD_GUARD_S_CONV", "uint8_t", net.s_conv))
    sections.append(_format_c_array("SSD_GUARD_S_POOL", "uint8_t", net.s_pool))
    sections.append(_format_c_array("SSD_GUARD_CARRY_SRC_IDX", "uint8_t", net.carry_src_idx))
    sections.append(_format_c_array("SSD_GUARD_CARRY_SRC_GAIN", "uint8_t", net.carry_src_gain))
    sections.append(_format_c_array("SSD_GUARD_CARRY_SRC_SHIFT", "uint8_t", net.carry_src_shift))
    sections.append(_format_c_array("SSD_GUARD_CARRY_SRC_CAP", "uint8_t", net.carry_src_cap))
    sections.append(_format_c_array("SSD_GUARD_B4A", "int32_t", net.b4a))
    sections.append(_format_c_array("SSD_GUARD_S4A", "uint8_t", net.s4a))
    sections.append(_format_c_array("SSD_GUARD_B4B", "int32_t", net.b4b, per_line=8))
    sections.append(_format_c_array("SSD_GUARD_PROB_LUT", "uint16_t", net.prob_lut))
    sections.append("")
    sections.append("#endif /* SSD_GUARD_WEIGHTS_BLOB_H */")
    sections.append("")

    hdr_path.write_text("\n".join(sections), encoding="utf-8")
    return offsets


def main() -> None:
    net = compile_network()
    audit = verify_parameter_audit(net)
    offsets = emit_c_artifacts(net)
    print(
        f"[compile_weights] Compiled {audit['total_trits']:,} ternary weights "
        f"-> {audit['packed_bytes']:,} bytes ({audit['packed_bytes'] / 1024:.3f} KB)"
    )
    print(
        f"  L1={audit['layer1_trits']:,} | L2={audit['layer2_trits']:,} | "
        f"L3A={audit['layer3a_trits']:,} | L3B={audit['layer3b_trits']:,} | L4={audit['layer4_trits']:,}"
    )
    print(f"  Offsets: {offsets}")


if __name__ == "__main__":
    main()
