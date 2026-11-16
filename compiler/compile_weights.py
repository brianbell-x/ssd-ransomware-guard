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

from compiler.signatures import (
    HEADER_BITS,
    NUM_SIGNATURES,
    SIGNATURE_BANK,
    sig_ids,
)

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

_CLS_BENIGN_OS = 0
_CLS_DB_VACUUM = 1
_CLS_ARCHIVE = 2
_CLS_DISK_CRYPTO = 3
_CLS_RANSOM_FAST = 4
_CLS_RANSOM_SLOW = 5
_CLS_WIPER = 6
_CLS_ATTACK = 7

_U_HEAD2_ARCHIVER = slice(16, 24)
_U_HEAD3_BLAST_A = slice(32, 40)
_U_HEAD3_BLAST_B = slice(40, 48)

_U_VALID_FS = 48
_U_VALID_DB = 49
_U_VALID_DOC_STRUCT = 50
_U_VALID_MEDIA_ARCH = 51
_U_VALID_ALL = slice(48, 52)
_U_ANNIH_FS = 52
_U_ANNIH_SUM = slice(52, 56)

_U_ARCH_STREAM_A = 56
_U_ARCH_STREAM_B = 57
_U_ARCH_MEDIA = 58
_U_GRAMMAR_DROP = 59
_U_FRESH_UNVERIFIED = 60
_U_CRYPTO_NEW = 61
_U_CRYPTO_OLD = 62

_U_SPOOF_SUM = slice(63, 67)
_U_TAIL_OVERWRITE_BASE = 67
_U_TAIL_OVERWRITE_ALL = slice(67, 74)
_U_TAIL_GROUP_A = slice(72, 74)
_U_WIPE_TRIM = 74
_U_WIPE_ROCKS_TRIM = 75
_U_WIPE_ZERO_HDR = 79

_U_CONV_STRIDE = slice(80, 92)
_U_CONV_BURST = slice(92, 95)
_U_CONV_CHURN = 95
_U_PEAK_HEAD4_ALL = slice(96, 104)
_U_PEAK_HEAD4_LOW = slice(96, 100)
_U_PEAK_FORMAT = slice(116, 118)
_U_PEAK_ZERO_WIPE = slice(118, 120)

_U_PEAK_CONV = slice(120, 128)
_U_CARRY_DAMAGE = slice(128, 136)

_CARRY_ARCH_A = _CARRY_OFFSET + 8
_CARRY_ARCH_B = _CARRY_OFFSET + 9
_CARRY_CRYPTO_NEW = _CARRY_OFFSET + 10
_CARRY_CRYPTO_OLD = _CARRY_OFFSET + 11
_CARRY_CONV_BURST = _CARRY_OFFSET + 12

_CARRY_TAIL_B = _CARRY_OFFSET + 13
_CARRY_ZERO_WIPE = _CARRY_OFFSET + 14
_CARRY_GRAMMAR_DROP = _CARRY_OFFSET + 15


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
        lut[idx] = round(prob * 65535.0)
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


def _norm_idx(spec: object) -> object:
    return list(spec) if isinstance(spec, tuple) else spec


def _wire_edges(
    mat: np.ndarray, rules: tuple[tuple[object, object, int], ...]
) -> None:
    """Assign ternary {-1, +1} edges from declarative (rows, cols, weight) rules."""
    for src_rows, dst_cols, weight in rules:
        mat[_norm_idx(src_rows), _norm_idx(dst_cols)] = weight


def _tail_old_families() -> List[List[int]]:
    exec_and_inv = [
        *range(97, 104),
        *sig_ids(
            "inv_ascii_alpha_prose",
            "inv_utf16le_bmp_text",
            "inv_utf16be_bmp_text",
            "inv_be32_uint_array",
        ),
    ]
    return [
        list(range(24)),
        list(range(24, 44)),
        list(range(44, 62)),
        list(range(62, 76)),
        exec_and_inv,
    ]


def _strict_magic_ids() -> List[int]:
    named_magics = sig_ids(
        "f2fs_superblock",
        "vmware_vmdk_kdmv",
        "vmware_vmdk_cowd",
        "qemu_qcow2_hdr",
        "postgres_btree_page_8k",
        "postgres_wal_xlog",
        "mysql_innodb_fil_index",
        "rocksdb_table_magic",
        "rocksdb_sst_datablock",
        "parquet_par1",
        "arrow_feather_ipc",
        "redis_rdb_snapshot",
        "lmdb_meta_page",
        "pdf_header",
        "zip_ooxml_pk0304",
        "ole2_cfb_doc",
        "rtf_document",
    )
    return [
        *range(16),
        *named_magics,
        *range(24, 31),
        *range(76, 82),
        *range(84, 94),
        *range(97, 104),
    ]


def _valid_update_subfamilies() -> List[List[int]]:
    bounds = (
        (0, 6),
        (6, 12),
        (12, 20),
        (20, 24),
        (24, 31),
        (31, 36),
        (36, 44),
        (44, 49),
        (49, 56),
        (56, 62),
        (62, 69),
        (69, 76),
        (97, 104),
        (112, 122),
    )
    return [list(range(lo_id, hi_id)) for lo_id, hi_id in bounds]


def _compile_l2_valid_updates(
    W2: np.ndarray, b2: np.ndarray, s2: np.ndarray
) -> None:
    """Populate Group 1 [0..31]: valid in-place structured & container updates."""
    subfams = _valid_update_subfamilies()
    strict_groups = {0, 1, 2, 3, 4, 5, 6, 7, 12}
    base_strict = _strict_magic_ids()
    doc_strict = sig_ids(
        "pdf_header", "zip_ooxml_pk0304", "ole2_cfb_doc", "rtf_document"
    )
    syslog_id = sig_ids("syslog_iso8601")[0]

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
            W2[_new_sig_rows(doc_strict), c_odd] = -1
        elif grp in strict_groups:
            sub_ids = sorted({*base_strict, *fam_ids, syslog_id})
            W2[_new_sig_rows(sub_ids), c_odd] = -1
        else:
            W2[new_sparse_zero, [c_even, c_odd]] = -1
            W2[new_sparse_ones, [c_even, c_odd]] = -1
            W2[_new_sig_rows(fam_ids), c_odd] = -1

    container_pairs = (
        ((28, 29), list(range(76, 86))),
        ((30, 31), list(range(86, 97))),
    )
    for pair_cols, fam_ids in container_pairs:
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
    all_valid_new = _new_sig_rows(list(range(112)))
    flagship_old_sigs = sig_ids(
        "ntfs_mft_file0",
        "ntfs_logfile_rstr",
        "gpt_efi_part",
        "vmware_vmdk_kdmv",
        "sqlite_db_header",
        "sqlite_btree_table_leaf",
        "postgres_heap_page_8k",
        "rocksdb_table_magic",
        "pdf_header",
        "zip_ooxml_pk0304",
        "json_obj_space",
        "python_import",
        "elf64_binary",
        "inv_ascii_msb_zero_64",
        "unreal_steam_pak",
        "png_ihdr",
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

    ent72_flagship_sigs = sig_ids(
        "ntfs_mft_file0",
        "vmware_vmdk_kdmv",
        "sqlite_db_header",
        "postgres_heap_page_8k",
        "pdf_header",
        "python_import",
    )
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
    zip_pak_ids = sig_ids(
        "zip_ooxml_pk0304", "tar_ustar_magic", "rar5_archive", "unreal_steam_pak"
    )
    lsm_col_ids = sig_ids(
        "rocksdb_table_magic",
        "rocksdb_sst_datablock",
        "parquet_par1",
        "arrow_feather_ipc",
    )
    media_ids = [
        *sig_ids("png_ihdr", "jpeg_jfif_exif", "webp_riff"),
        *range(91, 95),
    ]
    archive_sets = (
        (list(range(76, 82)), -394),
        (zip_pak_ids, -402),
        (lsm_col_ids, -412),
        (media_ids, -396),
    )
    degenerate_new = _new_sig_rows(
        [_SIG_SPARSE_ZERO, _SIG_SPARSE_ONES, _SIG_ALL_ZERO, _SIG_ALL_ERASED]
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

    lsm_and_col = list(range(36, 41))
    archives_and_media = list(range(76, 96))
    disk_crypto = list(range(104, 112))
    zip_sig = sig_ids("zip_ooxml_pk0304")
    verified_containers = [*lsm_and_col, *zip_sig, *archives_and_media, *disk_crypto]
    verified_new = _new_sig_rows(verified_containers)
    for col, old_flag in ((74, T_OLD_ERASED), (75, T_OLD_ALL_ZERO)):
        _require_opcode(W2, col, T_IS_WRITE)
        W2[old_flag, col] = 1
        W2[T_HIGH_ENT_TAIL_NEW, col] = 1
        W2[verified_new, col] = -1
        b2[col] = -416
        s2[col] = 4

    crypto_groups = (
        sig_ids("luks1_header", "luks2_primary"),
        sig_ids("luks2_secondary", "apfs_filevault_nxsb"),
        sig_ids("bitlocker_vol_bpb", "bitlocker_fve_meta"),
        sig_ids("bitlocker_ntfs_bpb", "freebsd_geli_hdr"),
    )
    for idx, crypto_ids in enumerate(crypto_groups):
        col_new = 76 + idx
        _require_opcode(W2, col_new, T_IS_WRITE)
        W2[_new_sig_rows(crypto_ids), col_new] = 1
        b2[col_new] = -320

        col_old = 80 + idx
        _require_opcode(W2, col_old, T_IS_WRITE)
        W2[crypto_ids, col_old] = 1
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


def _primary_victim_magics() -> List[int]:
    return sig_ids(
        "ntfs_mft_file0",
        "ntfs_logfile_rstr",
        "ntfs_boot_bpb",
        "gpt_efi_part",
        "mbr_boot_55aa",
        "ext4_extent_hdr",
        "ext4_superblock",
        "xfs_superblock_xfsb",
        "btrfs_super_bhrfs",
        "vmware_vmdk_kdmv",
        "vmware_vmdk_desc",
        "sqlite_db_header",
        "sqlite_btree_table_leaf",
        "postgres_heap_page_8k",
        "mysql_innodb_fil_index",
        "rocksdb_table_magic",
        "parquet_par1",
        "pdf_header",
        "zip_ooxml_pk0304",
        "ole2_cfb_doc",
        "xml_declaration",
        "html_doctype",
        "json_obj_space",
        "c_cpp_include",
        "python_import",
        "go_package_decl",
        "elf64_binary",
        "win_pe_mz",
    )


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

    spoof_sig_ids = sig_ids(
        "png_ihdr",
        "zip_ooxml_pk0304",
        "pdf_header",
        "exact_all_zero_64b",
        "inv_ascii_msb_zero_64",
        "inv_le32_uint_array",
    )
    for offset, sig_idx in enumerate(spoof_sig_ids):
        W2[NUM_SIGNATURES + sig_idx, 84 + offset] = 1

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

    fs_db_trim = [*range(36), *range(39, 44)]
    rocks_trim = sig_ids(
        "rocksdb_table_magic", "rocksdb_sst_datablock", "rocksdb_wal_record"
    )
    wz_targets = sorted({*range(44), *_primary_victim_magics()})

    _make_opcode_gated_pair(W2, b2, s2, 102, 103, T_IS_TRIM, fs_db_trim, 2)
    _make_opcode_gated_pair(W2, b2, s2, 104, 105, T_IS_TRIM, list(range(44, 122)), 2)
    _make_opcode_gated_pair(W2, b2, s2, 106, 107, T_IS_TRIM, rocks_trim, 1)
    _make_opcode_gated_pair(W2, b2, s2, 108, 109, T_IS_WRITE_ZEROES, wz_targets, 2)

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

    coarse_old = (
        list(range(24)),
        list(range(24, 44)),
        [*range(44, 76), *range(112, 118)],
        list(range(76, 97)),
        [*range(97, 104), *range(118, 122)],
    )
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


def _blast_head_groups() -> tuple[tuple[List[int], ...], tuple[List[int], ...]]:
    doc_tail_even = (94, 96)
    doc_collapse_even = (58, 60)
    doc_tail_odd = (95, 97)
    doc_collapse_odd = (59, 61)

    fs_pos = [*range(32, 36), 90, 54]
    db_pos = [*range(36, 39), 92, 56]
    doc_pos = [*range(39, 42), *doc_tail_even, *doc_collapse_even]
    arch_pos = list(range(46, 48))
    exec_pos = [44, 45, 98, 62]
    pos_groups = (fs_pos, db_pos, doc_pos, arch_pos, exec_pos)

    fs_neg = [91, 55]
    db_neg = [93, 57]
    doc_neg = [*doc_tail_odd, *doc_collapse_odd]
    exec_neg = [99, 63]
    neg_groups = (fs_neg, db_neg, doc_neg, [], exec_neg)
    return pos_groups, neg_groups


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
    dest_pos_coarse, dest_neg_coarse = _blast_head_groups()

    for grp in range(5):
        other_pos = [
            chan
            for other in range(5)
            if other != grp
            for chan in dest_pos_coarse[other]
        ]
        other_neg = [
            chan
            for other in range(5)
            if other != grp
            for chan in dest_neg_coarse[other]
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

    head3_wide = slice(32, 40)
    head3_tight = slice(40, 48)
    head4_all = slice(48, 64)
    WO[32:42, head3_wide] = 1
    sO[head3_wide] = 1
    WO[32:37, head3_tight] = 1
    bO[head3_tight] = -20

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

    WV[spoof_channels, 59:64] = 1
    WO[head4_all, head4_all] = 1
    sO[head4_all] = 1


def _compile_l3_residual(WR: np.ndarray, sR: np.ndarray) -> None:
    """Populate Layer 3A residual summary projection WR (128, 32) and shifts sR."""
    valid_pair_ranges = ((0, 4), (4, 7), (7, 14), (14, 16))
    for out_col, (g_start, g_end) in enumerate(valid_pair_ranges):
        for grp in range(g_start, g_end):
            WR[2 * grp, out_col] = 1
            WR[2 * grp + 1, out_col] = -1

    strict_odd_rows = [2 * grp + 1 for grp in (*range(8), 12)]
    direct_rules = (
        (slice(32, 36), 4, 1),
        (slice(36, 39), 5, 1),
        (slice(39, 48), 6, 1),
        (slice(48, 54), 7, 1),
        ((64, 65, 68, 69), 8, 1),
        ((66, 70), 9, 1),
        ((67, 71), 10, 1),
        (strict_odd_rows, 11, 1),
        ((74, 75), 12, 1),
        (slice(76, 80), 13, 1),
        (slice(80, 84), 14, 1),
        ((84, 85), 15, 1),
        (86, 16, 1),
        (87, 17, 1),
        ((88, 89), 18, 1),
        ((102, 104), 26, 1),
        ((103, 105), 26, -1),
        (106, 27, 1),
        (107, 27, -1),
        (100, 28, 1),
        (101, 29, 1),
        (108, 30, 1),
        (109, 30, -1),
        ((110, 111), 31, 1),
    )
    _wire_edges(WR, direct_rules)
    sR[7] = 1
    sR[11] = 1

    for idx in range(5):
        WR[54 + 2 * idx, 7] = 1
        WR[55 + 2 * idx, 7] = -1
        even_rows = [90 + 2 * idx, 54 + 2 * idx]
        odd_rows = [91 + 2 * idx, 55 + 2 * idx]
        WR[even_rows, 19 + idx] = 1
        WR[odd_rows, 19 + idx] = -1
        for summary_col in (24, 25):
            WR[even_rows, summary_col] = 1
            WR[odd_rows, summary_col] = -1

    WR[32:54, [24, 25]] = 1
    sR[24:26] = 1


def _populate_walsh_stride_taps(W_conv: np.ndarray) -> None:
    collapse_even_taps = (38, 43, 45, 41)
    collapse_odd_taps = (39, 44, 46, 47)
    dest_annih = [*range(16), *range(26, 32)]
    dest_even = [*range(16, 26, 2), *collapse_even_taps]
    dest_odd = [*range(17, 27, 2), *collapse_odd_taps]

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

    w4_wave_a = (1, 1, -1, -1) * 4
    w4_wave_b = (1, -1, -1, 1) * 4
    w8_wave = (1, 1, 1, 1, -1, -1, -1, -1) * 2
    w16_wave = (*(1,) * 8, *(-1,) * 8)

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


def _compile_l3_stride_conv() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Compile Layer 3B Walsh-Hadamard & periodic stride 1D conv bank (16x16x48)."""
    conv_channels = [
        *range(32, 48),
        *range(90, 100),
        *range(84, 90),
        74,
        75,
        *range(102, 106),
        54,
        55,
        112,
        60,
        114,
        *range(56, 60),
        61,
    ]
    conv_in_idx = np.array(conv_channels, dtype=np.uint8)
    assert conv_in_idx.shape == (CONV_IN_CHANNELS,)

    W_conv = np.zeros(
        (CONV_OUT_CHANNELS, CONV_KERNEL, CONV_IN_CHANNELS), dtype=np.int8
    )
    b_conv = np.zeros(CONV_OUT_CHANNELS, dtype=np.int32)
    s_conv = np.zeros(CONV_OUT_CHANNELS, dtype=np.uint8)

    _populate_walsh_stride_taps(W_conv)
    b_conv[0:8] = -16
    b_conv[8:12] = -12
    s_conv[0:12] = 2

    fresh_pair = slice(32, 34)
    W_conv[12, 2, 40] = 1
    W_conv[12, 1, fresh_pair] = 1
    W_conv[12, 0, 42] = 1
    b_conv[12] = -132

    W_conv[13, 0, 42] = 1
    W_conv[13, 1:9, fresh_pair] = 1
    b_conv[13] = -65

    W_conv[14, 0, 42] = 1
    W_conv[14, 8:16, fresh_pair] = 1
    b_conv[14] = -65

    W_conv[15, :, [34, 36]] = 1
    W_conv[15, :, [35, 37]] = -1
    b_conv[15] = -64
    s_conv[15] = 3

    return conv_in_idx, W_conv, b_conv, s_conv


def _compile_layer3() -> tuple[np.ndarray, ...]:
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

    theta_attn = np.array((30_720, 32, 32, 64), dtype=np.int32)
    s_attn_score = np.array((5, 2, 3, 3), dtype=np.uint8)
    s_attn_ctx = np.array((6, 4, 4, 4), dtype=np.uint8)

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
    pool_shift_ranges = (
        (slice(0, 48), 3),
        (_U_VALID_ALL, 4),
        (_U_ANNIH_SUM, 3),
        (slice(56, 60), 2),
        (_U_FRESH_UNVERIFIED, 3),
        (slice(61, 63), 1),
        (slice(63, 74), 2),
        (slice(74, 76), 3),
        (slice(76, 79), 2),
        (_U_WIPE_ZERO_HDR, 0),
        (slice(80, 96), 2),
    )
    for span, shift_val in pool_shift_ranges:
        s_pool[span] = shift_val

    carry_tail_sources = (
        _U_ARCH_STREAM_A,
        _U_ARCH_STREAM_B,
        _U_CRYPTO_NEW,
        _U_CRYPTO_OLD,
        93,
        73,
        _U_WIPE_ZERO_HDR,
        _U_GRAMMAR_DROP,
    )
    carry_sources = (*(72,) * 4, *(73,) * 4, *carry_tail_sources)
    carry_gains = (*(10,) * 8, *(16,) * 4, 8, 6, 8, 3)
    carry_caps = (*(90,) * 8, *(127,) * 4, 96, *(127,) * 3)

    carry_src_idx = np.array(carry_sources, dtype=np.uint8)
    carry_src_gain = np.array(carry_gains, dtype=np.uint8)
    carry_src_shift = np.zeros(CARRY_DIM, dtype=np.uint8)
    carry_src_cap = np.array(carry_caps, dtype=np.uint8)
    return s_pool, carry_src_idx, carry_src_gain, carry_src_shift, carry_src_cap


def _suppress_benign_archiver(W4a: np.ndarray, spans: tuple[slice, ...]) -> None:
    """Apply Head-2 archiver, verified archive/SST, and session carry suppression."""
    arch_carry = [_CARRY_ARCH_A, _CARRY_ARCH_B]
    for span in spans:
        W4a[_U_HEAD2_ARCHIVER, span] = -1
        W4a[56:58, span] = -1
        W4a[arch_carry, span] = -1


def _compile_l4_hidden() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compile Layer 4a feature-to-hidden projection W4a (144, 64), b4a, s4a."""
    W4a = np.zeros((L4_IN, L4_HID), dtype=np.int8)
    b4a = np.zeros(L4_HID, dtype=np.int32)
    s4a = np.zeros(L4_HID, dtype=np.uint8)

    sleeper_pos = [*range(12, 16), 35, 36]
    sleeper_neg = [*range(37, 40), *range(58, 61)]
    crypto_all = [_U_CRYPTO_NEW, _U_CRYPTO_OLD, _CARRY_CRYPTO_NEW, _CARRY_CRYPTO_OLD]
    crypto_primary = [_U_CRYPTO_NEW, _U_CRYPTO_OLD, _CARRY_CRYPTO_NEW]
    zero_wipe_inputs = [78, _U_WIPE_ZERO_HDR, 118, 119, _CARRY_ZERO_WIPE]
    hybrid_wipe_inputs = [
        _U_ANNIH_FS,
        _U_TAIL_OVERWRITE_BASE,
        _U_WIPE_TRIM,
        _U_WIPE_ZERO_HDR,
        _U_CONV_CHURN,
        _CARRY_ZERO_WIPE,
    ]
    grammar_drop_inputs = [
        _U_GRAMMAR_DROP,
        73,
        _CARRY_TAIL_B,
        _CARRY_GRAMMAR_DROP,
    ]

    h4_burst = slice(44, 47)
    h4_burst_and_trim = slice(44, 48)
    h4_format = slice(48, 52)
    h4_zero_wipe = slice(52, 55)
    h4_hybrid_wipe = slice(55, 58)
    h4_grammar_drop = slice(61, 64)

    hidden_rules = (
        ((_U_VALID_FS, _U_VALID_DOC_STRUCT), slice(0, 2), 1),
        (_U_VALID_DB, slice(2, 4), 1),
        ((_U_ARCH_STREAM_B, _U_WIPE_ROCKS_TRIM, _CARRY_ARCH_B), 4, 1),
        ((_U_VALID_MEDIA_ARCH, _U_ARCH_MEDIA), 5, 1),
        (_U_ARCH_STREAM_A, slice(6, 8), 1),
        (_U_HEAD2_ARCHIVER, slice(6, 8), 1),
        ((_CARRY_ARCH_A, _CARRY_ARCH_B), 8, 1),
        (crypto_all, slice(9, 11), 1),
        (crypto_primary, 11, 1),
        (_U_TAIL_GROUP_A, slice(16, 18), 1),
        (slice(0, 4), 17, -1),
        (_U_TAIL_OVERWRITE_ALL, slice(23, 26), 1),
        (_U_ANNIH_SUM, slice(23, 26), 1),
        (_U_HEAD3_BLAST_A, 26, 1),
        (_U_HEAD3_BLAST_B, 27, 1),
        (slice(67, 72), 28, 1),
        (_U_SPOOF_SUM, 29, 1),
        (_U_PEAK_HEAD4_ALL, 30, 1),
        (_U_SPOOF_SUM, 31, 1),
        (_U_PEAK_HEAD4_LOW, 31, 1),
        (_U_CONV_STRIDE, slice(32, 34), 1),
        (_U_TAIL_GROUP_A, 33, -1),
        (_U_PEAK_CONV, 34, 1),
        (_U_CARRY_DAMAGE, sleeper_pos, 1),
        (_U_CARRY_DAMAGE, sleeper_neg, 1),
        (_U_CARRY_DAMAGE, slice(40, 44), 1),
        (_U_CONV_BURST, h4_burst, 1),
        (_CARRY_CONV_BURST, h4_burst, 1),
        (_U_WIPE_TRIM, 47, 1),
        (_U_PEAK_FORMAT, h4_format, 1),
        (zero_wipe_inputs, h4_zero_wipe, 1),
        (hybrid_wipe_inputs, h4_hybrid_wipe, 1),
        (grammar_drop_inputs, h4_grammar_drop, 1),
        (_U_VALID_ALL, h4_grammar_drop, -1),
    )
    _wire_edges(W4a, hidden_rules)

    for idx in range(5):
        W4a[_U_TAIL_OVERWRITE_BASE + idx, 18 + idx] = 1
        W4a[_U_ANNIH_FS + min(idx, 3), 18 + idx] = 1

    _suppress_benign_archiver(
        W4a, (h4_burst_and_trim, h4_hybrid_wipe, h4_grammar_drop)
    )

    shift_specs = (
        (4, 1),
        (slice(6, 9), 1),
        (slice(9, 11), 1),
        (11, 2),
        (slice(23, 28), 1),
        (30, 2),
        (31, 1),
        (slice(32, 35), 2),
        (sleeper_pos, 3),
        (sleeper_neg, 3),
        (h4_burst, 1),
        (h4_format, 1),
        (h4_hybrid_wipe, 1),
    )
    for cols, shift_val in shift_specs:
        s4a[_norm_idx(cols)] = shift_val

    bias_specs = (
        (28, -16),
        (34, -24),
        (sleeper_pos, -40),
        (sleeper_neg, -104),
        (slice(40, 44), -728),
        (h4_burst, -12),
        (47, -48),
        (h4_format, -64),
        (h4_zero_wipe, -32),
        (h4_hybrid_wipe, -36),
        (h4_grammar_drop, -64),
    )
    for cols, bias_val in bias_specs:
        b4a[_norm_idx(cols)] = bias_val

    return W4a, b4a, s4a


def _compile_l4_logits() -> tuple[np.ndarray, np.ndarray]:
    """Compile Layer 4b hidden-to-logit projection W4b (64, 8) and biases b4b."""
    W4b = np.zeros((L4_HID, L4_OUT), dtype=np.int8)
    b4b = np.zeros(L4_OUT, dtype=np.int32)

    logit_rules = (
        (slice(0, 2), _CLS_BENIGN_OS, 1),
        (slice(18, 58), _CLS_BENIGN_OS, -1),
        (slice(61, 64), _CLS_BENIGN_OS, -1),
        (slice(2, 5), _CLS_DB_VACUUM, 1),
        (slice(18, 58), _CLS_DB_VACUUM, -1),
        (slice(61, 64), _CLS_DB_VACUUM, -1),
        (slice(5, 9), _CLS_ARCHIVE, 1),
        (slice(18, 44), _CLS_ARCHIVE, -1),
        (slice(9, 12), _CLS_DISK_CRYPTO, 1),
        (16, _CLS_RANSOM_FAST, 1),
        (17, _CLS_RANSOM_FAST, -1),
        (slice(18, 32), _CLS_RANSOM_FAST, 1),
        (slice(61, 64), _CLS_RANSOM_FAST, 1),
        (11, _CLS_RANSOM_FAST, -1),
        ((32, 34), _CLS_RANSOM_SLOW, 1),
        (33, _CLS_RANSOM_SLOW, -1),
        (slice(12, 16), _CLS_RANSOM_SLOW, 1),
        (slice(35, 37), _CLS_RANSOM_SLOW, 1),
        (slice(37, 40), _CLS_RANSOM_SLOW, -1),
        (slice(58, 61), _CLS_RANSOM_SLOW, -1),
        (slice(40, 47), _CLS_RANSOM_SLOW, 1),
        (slice(61, 64), _CLS_RANSOM_SLOW, 1),
        (11, _CLS_RANSOM_SLOW, -1),
        (slice(47, 58), _CLS_WIPER, 1),
        (slice(0, 9), _CLS_ATTACK, -1),
        (11, _CLS_ATTACK, -1),
        ((16, 32, 34), _CLS_ATTACK, 1),
        ((17, 33), _CLS_ATTACK, -1),
        (slice(18, 32), _CLS_ATTACK, 1),
        (slice(12, 16), _CLS_ATTACK, 1),
        (slice(35, 37), _CLS_ATTACK, 1),
        (slice(37, 40), _CLS_ATTACK, -1),
        (slice(58, 61), _CLS_ATTACK, -1),
        (slice(40, 58), _CLS_ATTACK, 1),
        (slice(61, 64), _CLS_ATTACK, 1),
    )
    _wire_edges(W4b, logit_rules)

    b4b[_CLS_BENIGN_OS] = 16
    b4b[_CLS_DB_VACUUM] = 8
    b4b[_CLS_ARCHIVE] = 8
    b4b[_CLS_DISK_CRYPTO] = 4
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
