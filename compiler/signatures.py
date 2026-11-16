"""Exact Soft-TCAM magic-byte masks and bit-level structural invariants (Layer 1).

Defines 128 structural detectors operating on a 64-byte (512-bit, MSB-first)
header window. In Layer 1, columns 0..127 inspect Old_Header and columns
128..255 inspect New_Header identically across nine coarse format families:
filesystem/hypervisor metadata, database pages, documents/code/text, archives,
media containers, executables, disk encryption headers, bit-level structural
invariants, and exact all-zero / all-erased constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

HEADER_BYTES = 64
HEADER_BITS = 512
NUM_SIGNATURES = 128

FAM_FS_META = "FS_META"
FAM_DB = "DB"
FAM_DOC_TEXT = "DOC_TEXT"
FAM_ARCHIVE = "ARCHIVE"
FAM_MEDIA = "MEDIA"
FAM_EXEC = "EXEC"
FAM_DISK_CRYPTO = "DISK_CRYPTO"
FAM_STRUCT_INV = "STRUCT_INV"
FAM_ZERO_ERASED = "ZERO_ERASED"


@dataclass(frozen=True)
class SignatureSpec:
    """Compiled Soft-TCAM detector specification over 512 header bits."""

    sig_id: int
    name: str
    family: str
    weights: np.ndarray
    active_bits: int
    bias: int
    shift: int
    tau_bit_flips: int
    exact_activation: int
    csprng_fp_prob: float


def bit_index(byte_idx: int, bit_b: int) -> int:
    """MSB-first bit index per byte: idx = byte_i * 8 + (7 - bit_b)."""
    assert 0 <= byte_idx < HEADER_BYTES
    assert 0 <= bit_b < 8
    return byte_idx * 8 + (7 - bit_b)


class HeaderMask:
    """512-trit Soft-TCAM header mask."""

    def __init__(self) -> None:
        self.w = np.zeros(HEADER_BITS, dtype=np.int8)

    def _write_byte_bits(
        self, byte_idx: int, byte_val: int, wildcard_case: bool
    ) -> None:
        for bit_pos in range(8):
            if wildcard_case and bit_pos == 5:
                continue
            bit_val = (byte_val >> bit_pos) & 1
            self.w[bit_index(byte_idx, bit_pos)] = 1 if bit_val else -1

    def exact_bytes(self, offset: int, data: bytes) -> HeaderMask:
        for idx, byte_val in enumerate(data):
            self._write_byte_bits(offset + idx, byte_val, wildcard_case=False)
        return self

    def ascii_ci(self, offset: int, text: str) -> HeaderMask:
        """Case-insensitive ASCII string match (wildcards bit 5 on letters)."""
        raw = text.encode("ascii")
        for idx, byte_val in enumerate(raw):
            is_alpha = (65 <= byte_val <= 90) or (97 <= byte_val <= 122)
            self._write_byte_bits(offset + idx, byte_val, wildcard_case=is_alpha)
        return self

    def set_bit(self, byte_idx: int, bit_b: int, val: int) -> HeaderMask:
        """Require bit_b of byte_idx to equal val in {0, 1}."""
        assert val in (0, 1)
        self.w[bit_index(byte_idx, bit_b)] = 1 if val == 1 else -1
        return self

    def top_bits_zero(self, byte_idx: int, n_top_bits: int) -> HeaderMask:
        """Require top n_top_bits (MSB downward) of byte_idx to be 0."""
        for step in range(n_top_bits):
            self.set_bit(byte_idx, 7 - step, 0)
        return self

    def low_bits_zero(self, byte_idx: int, n_low_bits: int) -> HeaderMask:
        """Require bottom n_low_bits (LSB upward) of byte_idx to be 0."""
        for step in range(n_low_bits):
            self.set_bit(byte_idx, step, 0)
        return self

    def ascii_msb_zero_range(self, start_byte: int, end_byte: int) -> HeaderMask:
        """Require bit 7 (MSB) == 0 across [start_byte, end_byte)."""
        for byte_idx in range(start_byte, end_byte):
            idx = bit_index(byte_idx, 7)
            if self.w[idx] == 0:
                self.w[idx] = -1
        return self

    def zero_bytes(self, start_byte: int, count: int) -> HeaderMask:
        return self.exact_bytes(start_byte, b"\x00" * count)


RawSpecEntry = tuple[str, str, np.ndarray, Optional[tuple[int, int]]]
NamedMask = tuple[str, HeaderMask]


def _new_mask() -> HeaderMask:
    return HeaderMask()


def _ascii_prefix_mask(prefix: bytes) -> HeaderMask:
    return _new_mask().exact_bytes(0, prefix).ascii_msb_zero_range(len(prefix), 64)


def _ascii_ci_prefix_mask(prefix: str) -> HeaderMask:
    return _new_mask().ascii_ci(0, prefix).ascii_msb_zero_range(len(prefix), 64)


def _sqlite_btree_mask(flag_byte: bytes, interior: bool) -> HeaderMask:
    builder = (
        _new_mask()
        .exact_bytes(0, flag_byte)
        .top_bits_zero(1, 4)
        .top_bits_zero(3, 5)
        .top_bits_zero(5, 3)
        .top_bits_zero(7, 2)
    )
    start_off = 12 if interior else 8
    if interior:
        builder.zero_bytes(8, 1)
    for off in range(start_off, 40, 2):
        builder.top_bits_zero(off, 4)
    return builder


def _postgres_page_mask(pd_special: bytes, with_line_ptrs: bool) -> HeaderMask:
    builder = (
        _new_mask()
        .zero_bytes(11, 1)
        .top_bits_zero(10, 4)
        .top_bits_zero(13, 4)
        .low_bits_zero(12, 2)
        .top_bits_zero(15, 4)
        .low_bits_zero(14, 3)
        .exact_bytes(16, pd_special)
        .zero_bytes(22, 2)
    )
    if with_line_ptrs:
        for off in range(24, 56, 4):
            builder.top_bits_zero(off + 1, 1).top_bits_zero(off + 3, 1)
    return builder


def _innodb_page_mask(page_type_be: bytes) -> HeaderMask:
    return (
        _new_mask()
        .zero_bytes(4, 1)
        .exact_bytes(24, page_type_be)
        .zero_bytes(34, 2)
        .zero_bytes(38, 1)
    )


def _compute_threshold_params(
    weights: np.ndarray,
    target_fp_max: float = 1e-8,
    min_tau: int = 4,
    prefer_high_saturation: bool = True,
) -> tuple[int, int, int, int, float]:
    """Analytically compute integer (bias, shift, tau, exact_act, fp_prob)."""
    active_k = int(np.count_nonzero(weights))
    assert active_k >= 48, f"Signature requires >= 48 active bits, got {active_k}"

    denom = 1 << active_k
    tail_sum = 0
    min_matches = active_k
    for matches in range(active_k, -1, -1):
        next_sum = tail_sum + math.comb(active_k, matches)
        if next_sum / denom <= target_fp_max:
            tail_sum = next_sum
            min_matches = matches
        else:
            break

    fp_prob = tail_sum / denom
    acc_min = 2 * min_matches - active_k
    span = active_k - acc_min

    if active_k >= 400:
        shift = 0
    elif span > 180 and prefer_high_saturation:
        shift = 1
    else:
        shift = 0

    bias = (1 << shift) - acc_min
    exact_act = min(127, max(0, (active_k + bias) >> shift))
    tau = (active_k - acc_min) // 2
    assert tau >= min_tau, f"Insufficient bit-flip margin tau={tau} for K={active_k}"
    assert exact_act >= 12, f"Exact activation too small ({exact_act}) for K={active_k}"
    return bias, shift, tau, exact_act, fp_prob


def _ntfs_and_boot_specs() -> List[NamedMask]:
    return [
        (
            "ntfs_mft_file0",
            _new_mask()
            .exact_bytes(0, b"FILE")
            .zero_bytes(5, 1)
            .top_bits_zero(7, 8)
            .zero_bytes(23, 1)
            .exact_bytes(28, b"\x00\x04\x00\x00"),
        ),
        (
            "ntfs_mft_baad",
            _new_mask()
            .exact_bytes(0, b"BAAD")
            .zero_bytes(5, 1)
            .zero_bytes(7, 1)
            .zero_bytes(23, 1)
            .exact_bytes(28, b"\x00\x04\x00\x00"),
        ),
        (
            "ntfs_logfile_rstr",
            _new_mask()
            .exact_bytes(0, b"RSTR")
            .zero_bytes(5, 1)
            .zero_bytes(7, 1)
            .exact_bytes(16, b"\x00\x10\x00\x00")
            .exact_bytes(20, b"\x00\x10\x00\x00"),
        ),
        (
            "ntfs_logfile_rcrd",
            _new_mask()
            .exact_bytes(0, b"RCRD")
            .zero_bytes(5, 1)
            .zero_bytes(7, 1)
            .zero_bytes(24, 4)
            .zero_bytes(36, 2),
        ),
        (
            "ntfs_boot_bpb",
            _new_mask()
            .exact_bytes(0, b"\xeb\x52\x90NTFS    ")
            .exact_bytes(11, b"\x00\x02"),
        ),
        (
            "ntfs_indx_record",
            _new_mask()
            .exact_bytes(0, b"INDX")
            .zero_bytes(5, 1)
            .zero_bytes(7, 1)
            .zero_bytes(26, 2)
            .zero_bytes(34, 2)
            .zero_bytes(38, 2),
        ),
        (
            "gpt_efi_part",
            _new_mask()
            .exact_bytes(0, b"EFI PART\x00\x00\x01\x00\x5c\x00\x00\x00")
            .zero_bytes(20, 4),
        ),
        (
            "mbr_boot_55aa",
            _new_mask()
            .exact_bytes(0, b"\xfa\x33\xc0\x8e\xd0\xbc\x00\x7c")
            .exact_bytes(62, b"\x55\xaa"),
        ),
        (
            "fat32_vbr_bpb",
            _new_mask()
            .exact_bytes(0, b"\xeb\x58\x90MSDOS5.0")
            .exact_bytes(11, b"\x00\x02"),
        ),
    ]


def _posix_and_vm_fs_specs() -> List[NamedMask]:
    return [
        (
            "ext4_extent_hdr",
            _new_mask()
            .exact_bytes(0, b"\x0a\xf3")
            .top_bits_zero(3, 4)
            .top_bits_zero(5, 4)
            .top_bits_zero(6, 5)
            .zero_bytes(7, 1)
            .zero_bytes(8, 4)
            .top_bits_zero(15, 4),
        ),
        (
            "ext4_superblock",
            _new_mask()
            .zero_bytes(25, 3)
            .zero_bytes(29, 3)
            .exact_bytes(56, b"\x53\xef")
            .top_bits_zero(58, 5)
            .zero_bytes(59, 1)
            .top_bits_zero(60, 5)
            .zero_bytes(61, 3),
        ),
        (
            "ext4_jbd2_journal",
            _new_mask()
            .exact_bytes(0, b"\xc0\x3b\x39\x98\x00\x00\x00")
            .top_bits_zero(7, 5)
            .zero_bytes(12, 4),
        ),
        (
            "xfs_superblock_xfsb",
            _new_mask().exact_bytes(0, b"XFSB\x00\x00\x10\x00").zero_bytes(28, 4),
        ),
        (
            "xfs_inode_in",
            _new_mask()
            .exact_bytes(0, b"IN")
            .top_bits_zero(4, 6)
            .top_bits_zero(5, 5)
            .zero_bytes(6, 2)
            .zero_bytes(44, 6),
        ),
        (
            "xfs_btree_ab3b",
            _new_mask()
            .exact_bytes(0, b"AB3B\x00")
            .top_bits_zero(5, 4)
            .top_bits_zero(6, 4)
            .zero_bytes(48, 4),
        ),
        (
            "btrfs_super_bhrfs",
            _new_mask().exact_bytes(0, b"_BHRfS_M").zero_bytes(12, 4),
        ),
        (
            "btrfs_tree_node",
            _new_mask().zero_bytes(34, 6).zero_bytes(50, 6).top_bits_zero(63, 5),
        ),
        (
            "zfs_uberblock",
            _new_mask()
            .exact_bytes(0, b"\x0c\xb1\xba\x00\x00\x00\x00\x00")
            .zero_bytes(10, 6),
        ),
        (
            "zfs_zap_header",
            _new_mask()
            .exact_bytes(0, b"\x80\x00\x00\x00\x00\x00\x00\x03")
            .zero_bytes(12, 4),
        ),
        (
            "f2fs_superblock",
            _new_mask()
            .exact_bytes(0, b"\x10\x20\xf5\xf2\x01\x00\x02\x00")
            .zero_bytes(12, 3),
        ),
        (
            "vmware_vmdk_kdmv",
            _new_mask()
            .exact_bytes(0, b"KDMV")
            .zero_bytes(5, 3)
            .zero_bytes(10, 2)
            .zero_bytes(20, 4),
        ),
        (
            "vmware_vmdk_cowd",
            _new_mask()
            .exact_bytes(0, b"COWD\x01\x00\x00\x00")
            .zero_bytes(10, 2)
            .zero_bytes(20, 2),
        ),
        ("vmware_vmdk_desc", _ascii_prefix_mask(b"# Disk DescriptorFile")),
        (
            "qemu_qcow2_hdr",
            _new_mask().exact_bytes(0, b"QFI\xfb\x00\x00\x00\x03\x00\x00\x00\x00"),
        ),
    ]


def _fs_meta_specs() -> List[NamedMask]:
    return [*_ntfs_and_boot_specs(), *_posix_and_vm_fs_specs()]


def _sqlite_wal_frame_mask() -> HeaderMask:
    builder = _new_mask().zero_bytes(0, 1).zero_bytes(4, 1).exact_bytes(24, b"\x0d")
    for off in range(32, 60, 2):
        builder.top_bits_zero(off, 4)
    return builder


def _relational_db_specs() -> List[NamedMask]:
    wal_magic = b"\x37\x7f\x06\x82\x00\x2d\xe2\x18\x00\x00\x10\x00"
    return [
        (
            "sqlite_db_header",
            _new_mask()
            .exact_bytes(0, b"SQLite format 3\x00")
            .exact_bytes(18, b"\x01\x01\x00\x40\x20\x20"),
        ),
        ("sqlite_btree_table_leaf", _sqlite_btree_mask(b"\x0d", interior=False)),
        ("sqlite_btree_table_interior", _sqlite_btree_mask(b"\x05", interior=True)),
        ("sqlite_btree_index_leaf", _sqlite_btree_mask(b"\x0a", interior=False)),
        ("sqlite_btree_index_interior", _sqlite_btree_mask(b"\x02", interior=True)),
        ("sqlite_wal_header", _new_mask().exact_bytes(0, wal_magic)),
        ("sqlite_wal_frame", _sqlite_wal_frame_mask()),
        (
            "postgres_heap_page_8k",
            _postgres_page_mask(b"\x00\x20\x04\x20", with_line_ptrs=True),
        ),
        (
            "postgres_btree_page_8k",
            _postgres_page_mask(b"\xf0\x1f\x04\x20", with_line_ptrs=False),
        ),
        (
            "postgres_wal_xlog",
            _new_mask()
            .exact_bytes(0, b"\xd1\x10")
            .zero_bytes(3, 1)
            .zero_bytes(6, 2)
            .low_bits_zero(8, 8)
            .low_bits_zero(9, 4)
            .zero_bytes(14, 2)
            .zero_bytes(19, 1),
        ),
        (
            "mysql_innodb_fil_index",
            _innodb_page_mask(b"\x45\xbf")
            .top_bits_zero(40, 3)
            .zero_bytes(62, 1)
            .top_bits_zero(63, 3),
        ),
        (
            "mysql_innodb_fil_undo",
            _innodb_page_mask(b"\x00\x02")
            .top_bits_zero(40, 4)
            .top_bits_zero(42, 4)
            .zero_bytes(44, 1),
        ),
    ]


def _kv_and_columnar_db_specs() -> List[NamedMask]:
    rocks_magic = b"\x57\xfb\x80\x8b\x24\x75\x47\xdb\x00\x00\x00\x04"
    return [
        ("rocksdb_table_magic", _new_mask().exact_bytes(0, rocks_magic)),
        (
            "rocksdb_sst_datablock",
            _new_mask()
            .exact_bytes(0, b"RDBSST01")
            .zero_bytes(8, 2)
            .ascii_msb_zero_range(12, 44),
        ),
        (
            "rocksdb_wal_record",
            _new_mask()
            .top_bits_zero(5, 3)
            .top_bits_zero(6, 5)
            .zero_bytes(11, 4)
            .zero_bytes(16, 3)
            .top_bits_zero(19, 4)
            .ascii_msb_zero_range(20, 44),
        ),
        (
            "parquet_par1",
            _new_mask()
            .exact_bytes(0, b"PAR1\x15")
            .zero_bytes(12, 3)
            .ascii_msb_zero_range(16, 48),
        ),
        (
            "arrow_feather_ipc",
            _new_mask()
            .exact_bytes(0, b"ARROW1\x00\x00\xff\xff\xff\xff")
            .zero_bytes(14, 2),
        ),
        (
            "redis_rdb_snapshot",
            _new_mask().exact_bytes(0, b"REDIS001").exact_bytes(9, b"\xfa\x09redis-ver"),
        ),
        (
            "mongodb_wiredtiger_page",
            _new_mask()
            .zero_bytes(0, 8)
            .zero_bytes(19, 1)
            .top_bits_zero(24, 4)
            .zero_bytes(26, 2),
        ),
        (
            "lmdb_meta_page",
            _new_mask()
            .zero_bytes(0, 4)
            .exact_bytes(12, b"\xde\xc0\xef\xbe\x01\x00\x00\x00"),
        ),
    ]


def _db_specs() -> List[NamedMask]:
    return [*_relational_db_specs(), *_kv_and_columnar_db_specs()]


def _toml_section_mask() -> HeaderMask:
    builder = (
        _new_mask()
        .exact_bytes(0, b"[")
        .set_bit(1, 6, 1)
        .set_bit(2, 6, 1)
        .ascii_msb_zero_range(1, 64)
    )
    for byte_idx in range(1, 6):
        builder.set_bit(byte_idx, 5, 1)
    return builder


def _digit_nibble(mask: HeaderMask, pos: int) -> HeaderMask:
    return (
        mask.set_bit(pos, 7, 0)
        .set_bit(pos, 6, 0)
        .set_bit(pos, 5, 1)
        .set_bit(pos, 4, 1)
    )


def _markup_specs() -> List[NamedMask]:
    pdf_hdr = _digit_nibble(_new_mask().exact_bytes(0, b"%PDF-1."), 7)
    pdf_hdr.ascii_msb_zero_range(16, 48)
    ole2_magic = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

    return [
        ("pdf_header", pdf_hdr),
        ("pdf_obj_dict", _ascii_prefix_mask(b"1 0 obj\n<<")),
        (
            "zip_ooxml_pk0304",
            _new_mask()
            .exact_bytes(0, b"PK\x03\x04")
            .zero_bytes(5, 1)
            .top_bits_zero(4, 2)
            .zero_bytes(9, 1)
            .top_bits_zero(27, 7)
            .top_bits_zero(29, 4)
            .ascii_msb_zero_range(30, 46),
        ),
        ("ole2_cfb_doc", _new_mask().exact_bytes(0, ole2_magic).zero_bytes(8, 8)),
        ("rtf_document", _ascii_prefix_mask(b"{\\rtf1\\ansi")),
        ("xml_declaration", _ascii_prefix_mask(b"<?xml version=")),
        ("svg_xml_doc", _ascii_prefix_mask(b"<svg xmlns=")),
        ("html_doctype", _ascii_ci_prefix_mask("<!DOCTYPE html")),
        ("html_root_tag", _ascii_ci_prefix_mask("<html")),
    ]


def _config_specs() -> List[NamedMask]:
    tsv_mask = (
        _new_mask()
        .exact_bytes(4, b"\t")
        .set_bit(0, 6, 1)
        .set_bit(1, 6, 1)
        .ascii_msb_zero_range(0, 64)
    )
    md_mask = (
        _new_mask()
        .exact_bytes(0, b"# ")
        .set_bit(2, 6, 1)
        .ascii_msb_zero_range(2, 64)
    )

    return [
        ("json_obj_space", _ascii_prefix_mask(b'{ "')),
        ("json_arr_obj", _ascii_prefix_mask(b'[{"')),
        ("json_pretty_obj", _ascii_prefix_mask(b'{\n  "')),
        ("yaml_frontmatter", _ascii_prefix_mask(b"---\n")),
        ("toml_section_hdr", _toml_section_mask()),
        ("ini_systemd_unit", _ascii_prefix_mask(b"[Unit]\n")),
        ("csv_comma_header", _ascii_prefix_mask(b"id,")),
        ("tsv_tab_table", tsv_mask),
        ("markdown_heading", md_mask),
    ]


def _code_specs() -> List[NamedMask]:
    iso_log = _digit_nibble(_new_mask().exact_bytes(0, b"202"), 3)
    iso_log.exact_bytes(4, b"-").exact_bytes(7, b"-").ascii_msb_zero_range(8, 64)
    rust_fn = (
        _new_mask()
        .exact_bytes(0, b"fn ")
        .set_bit(3, 6, 1)
        .set_bit(3, 5, 1)
        .ascii_msb_zero_range(3, 64)
    )

    return [
        ("c_cpp_include", _ascii_prefix_mask(b"#include ")),
        ("c_cpp_pragma", _ascii_prefix_mask(b"#pragma once")),
        ("python_import", _ascii_prefix_mask(b"import ")),
        ("python_from_import", _ascii_prefix_mask(b"from ")),
        ("python_def_func", _ascii_prefix_mask(b"def ")),
        ("rust_fn_decl", rust_fn),
        ("rust_pub_item", _ascii_prefix_mask(b"pub ")),
        ("go_package_decl", _ascii_prefix_mask(b"package ")),
        ("js_ts_export", _ascii_prefix_mask(b"export ")),
        ("java_public_class", _ascii_prefix_mask(b"public class ")),
        ("shell_shebang", _ascii_prefix_mask(b"#!/usr/bin/")),
        ("sql_create_table", _ascii_ci_prefix_mask("CREATE TABLE ")),
        ("pem_armor_header", _ascii_prefix_mask(b"-----BEGIN ")),
        ("syslog_iso8601", iso_log),
    ]


def _doc_text_specs() -> List[NamedMask]:
    return [*_markup_specs(), *_config_specs(), *_code_specs()]


def _archive_specs() -> List[NamedMask]:
    bzip_hdr = _digit_nibble(_new_mask().exact_bytes(0, b"BZh"), 3)
    bzip_hdr.exact_bytes(4, b"\x31\x41\x59\x26\x53\x59")

    return [
        (
            "zstd_frame",
            _new_mask()
            .exact_bytes(0, b"\x28\xb5\x2f\xfd")
            .set_bit(4, 3, 0)
            .set_bit(4, 4, 0)
            .zero_bytes(6, 2)
            .top_bits_zero(8, 2),
        ),
        (
            "sevenzip_7z",
            _new_mask()
            .exact_bytes(0, b"7z\xbc\xaf\x27\x1c\x00")
            .top_bits_zero(7, 5)
            .zero_bytes(16, 2),
        ),
        (
            "gzip_deflate",
            _new_mask()
            .exact_bytes(0, b"\x1f\x8b\x08")
            .top_bits_zero(3, 3)
            .zero_bytes(7, 1)
            .top_bits_zero(8, 5)
            .top_bits_zero(9, 4)
            .zero_bytes(10, 1),
        ),
        ("xz_lzma2", _new_mask().exact_bytes(0, b"\xfd7zXZ\x00\x00").top_bits_zero(7, 4)),
        ("bzip2_bzh", bzip_hdr),
        (
            "lz4_frame",
            _new_mask()
            .exact_bytes(0, b"\x04\x22\x4d\x18")
            .set_bit(4, 7, 0)
            .set_bit(4, 6, 1)
            .set_bit(4, 1, 0)
            .low_bits_zero(5, 4)
            .top_bits_zero(5, 1)
            .zero_bytes(7, 2),
        ),
        (
            "tar_ustar_magic",
            _new_mask().exact_bytes(0, b"ustar\x0000").ascii_msb_zero_range(8, 40),
        ),
        (
            "tar_entry_block",
            _new_mask()
            .set_bit(0, 6, 1)
            .set_bit(1, 6, 1)
            .ascii_msb_zero_range(0, 24)
            .zero_bytes(40, 16),
        ),
        ("rar5_archive", _new_mask().exact_bytes(0, b"Rar!\x1a\x07\x01\x00")),
        (
            "unreal_steam_pak",
            _new_mask()
            .exact_bytes(0, b"\xe1\x12\x6f\x5a")
            .top_bits_zero(4, 4)
            .zero_bytes(5, 3)
            .zero_bytes(12, 4),
        ),
    ]


def _media_specs() -> List[NamedMask]:
    return [
        ("png_ihdr", _new_mask().exact_bytes(0, b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")),
        (
            "jpeg_jfif_exif",
            _new_mask()
            .exact_bytes(0, b"\xff\xd8\xff")
            .set_bit(3, 7, 1)
            .set_bit(3, 6, 1)
            .set_bit(3, 5, 1)
            .set_bit(3, 4, 0)
            .zero_bytes(4, 1)
            .ascii_msb_zero_range(6, 11)
            .zero_bytes(10, 1)
            .exact_bytes(11, b"\x01"),
        ),
        (
            "gif89a_image",
            _new_mask()
            .exact_bytes(0, b"GIF89a")
            .top_bits_zero(7, 3)
            .top_bits_zero(9, 3)
            .zero_bytes(11, 1),
        ),
        ("webp_riff", _new_mask().exact_bytes(0, b"RIFF").exact_bytes(8, b"WEBPVP8")),
        ("wav_riff", _new_mask().exact_bytes(0, b"RIFF").exact_bytes(8, b"WAVEfmt ")),
        (
            "mp4_mov_ftyp",
            _new_mask()
            .zero_bytes(0, 3)
            .exact_bytes(4, b"ftyp")
            .ascii_msb_zero_range(8, 16),
        ),
        (
            "mkv_webm_ebml",
            _new_mask().exact_bytes(0, b"\x1a\x45\xdf\xa3").exact_bytes(5, b"\x42\x86\x81\x01"),
        ),
        ("flac_audio", _new_mask().exact_bytes(0, b"fLaC\x00\x00\x00\x22")),
        (
            "ogg_container",
            _new_mask().exact_bytes(0, b"OggS\x00").top_bits_zero(5, 5).zero_bytes(6, 8),
        ),
        (
            "mp3_id3v2",
            _new_mask()
            .exact_bytes(0, b"ID3")
            .top_bits_zero(3, 5)
            .zero_bytes(4, 1)
            .top_bits_zero(6, 1)
            .top_bits_zero(7, 1)
            .top_bits_zero(8, 1)
            .top_bits_zero(9, 1)
            .ascii_msb_zero_range(10, 14)
            .zero_bytes(14, 2),
        ),
        (
            "bmp_dib_image",
            _new_mask()
            .exact_bytes(0, b"BM")
            .zero_bytes(6, 4)
            .zero_bytes(12, 2)
            .exact_bytes(14, b"\x28\x00\x00\x00"),
        ),
    ]


def _exec_specs() -> List[NamedMask]:
    return [
        (
            "elf64_binary",
            _new_mask()
            .exact_bytes(0, b"\x7fELF")
            .top_bits_zero(4, 6)
            .top_bits_zero(5, 6)
            .exact_bytes(6, b"\x01")
            .zero_bytes(9, 7),
        ),
        (
            "win_pe_mz",
            _new_mask()
            .exact_bytes(0, b"MZ")
            .zero_bytes(5, 1)
            .zero_bytes(9, 1)
            .zero_bytes(28, 8),
        ),
        (
            "macho_64_binary",
            _new_mask()
            .exact_bytes(0, b"\xcf\xfa\xed\xfe")
            .zero_bytes(6, 1)
            .top_bits_zero(12, 4)
            .zero_bytes(13, 3),
        ),
        ("wasm_module", _new_mask().exact_bytes(0, b"\x00asm\x01\x00\x00\x00")),
        (
            "jvm_class_cafe",
            _new_mask().exact_bytes(0, b"\xca\xfe\xba\xbe\x00\x00\x00").top_bits_zero(7, 1),
        ),
        (
            "python_pyc_code",
            _new_mask().exact_bytes(2, b"\x0d\x0a\x00\x00\x00\x00").zero_bytes(14, 2),
        ),
        (
            "unix_ar_archive",
            _new_mask().exact_bytes(0, b"!<arch>\n").ascii_msb_zero_range(8, 32),
        ),
    ]


def _disk_crypto_specs() -> List[NamedMask]:
    return [
        (
            "luks1_header",
            _new_mask().exact_bytes(0, b"LUKS\xba\xbe\x00\x01").ascii_msb_zero_range(8, 24),
        ),
        ("luks2_primary", _new_mask().exact_bytes(0, b"LUKS\xba\xbe\x00\x02").zero_bytes(8, 4)),
        (
            "luks2_secondary",
            _new_mask().exact_bytes(0, b"SKUL\xba\xbe\x00\x02").zero_bytes(8, 4),
        ),
        ("bitlocker_vol_bpb", _new_mask().exact_bytes(0, b"\xeb\x58\x90-FVE-FS-")),
        ("bitlocker_fve_meta", _new_mask().exact_bytes(0, b"-FVE-FS-").zero_bytes(10, 2)),
        ("bitlocker_ntfs_bpb", _new_mask().exact_bytes(0, b"\xeb\x52\x90-FVE-FS-")),
        ("apfs_filevault_nxsb", _new_mask().exact_bytes(32, b"NXSB\x00\x10\x00\x00")),
        ("freebsd_geli_hdr", _new_mask().exact_bytes(0, b"GEOM::ELI\x00\x00")),
    ]


def _stride_zero_mask(start_byte: int, stride: int, count: int) -> HeaderMask:
    builder = _new_mask()
    for byte_idx in range(start_byte, 64, stride):
        builder.zero_bytes(byte_idx, count)
    return builder


def _utf16_bmp_mask(little_endian: bool) -> HeaderMask:
    builder = _new_mask()
    for byte_idx in range(0, 64, 2):
        text_off = byte_idx if little_endian else byte_idx + 1
        zero_off = byte_idx + 1 if little_endian else byte_idx
        builder.set_bit(text_off, 7, 0).exact_bytes(zero_off, b"\x00")
    return builder


def _struct_invariant_entries() -> List[RawSpecEntry]:
    alpha_prose = _new_mask().ascii_msb_zero_range(0, 64)
    for byte_idx in range(0, 64, 2):
        alpha_prose.set_bit(byte_idx, 6, 1)

    printable_b5 = _new_mask().ascii_msb_zero_range(0, 64)
    for byte_idx in range(48):
        printable_b5.set_bit(byte_idx, 5, 1)

    numeric_digits = _new_mask()
    for byte_idx in range(64):
        numeric_digits.set_bit(byte_idx, 7, 0).set_bit(byte_idx, 6, 0)

    float32_norm = _new_mask()
    for byte_idx in range(0, 64, 4):
        hi_byte = byte_idx + 3
        float32_norm.set_bit(hi_byte, 6, 0).set_bit(hi_byte, 5, 1)
        float32_norm.set_bit(hi_byte, 4, 1).set_bit(hi_byte, 3, 1)

    record16 = _new_mask()
    for byte_idx in range(0, 64, 16):
        record16.zero_bytes(byte_idx + 2, 2).zero_bytes(byte_idx + 6, 2)

    all_zeros = _new_mask().zero_bytes(0, 64).w
    all_ones = _new_mask().exact_bytes(0, b"\xff" * 64).w

    raw_invariants = [
        ("inv_ascii_msb_zero_64", _new_mask().ascii_msb_zero_range(0, 64).w, (-43, 0)),
        ("inv_ascii_alpha_prose", alpha_prose.w, None),
        ("inv_ascii_printable_b5", printable_b5.w, None),
        ("inv_numeric_csv_digits", numeric_digits.w, None),
        ("inv_utf16le_bmp_text", _utf16_bmp_mask(little_endian=True).w, None),
        ("inv_utf16be_bmp_text", _utf16_bmp_mask(little_endian=False).w, None),
        ("inv_le32_uint_array", _stride_zero_mask(3, 4, 1).w, None),
        ("inv_le64_ptr_struct", _stride_zero_mask(5, 8, 3).w, None),
        ("inv_be32_uint_array", _stride_zero_mask(0, 4, 1).w, None),
        ("inv_qword_hi16_zero", _stride_zero_mask(6, 8, 2).w, None),
        ("inv_float32_norm_vec", float32_norm.w, (-43, 0)),
        ("inv_sparse_zero_struct", all_zeros.copy(), (-158, 1)),
        ("inv_sparse_ones_bitmap", all_ones.copy(), (-158, 1)),
        ("inv_record16_aligned", record16.w, None),
    ]
    entries = [
        (name, FAM_STRUCT_INV, weights, override)
        for name, weights, override in raw_invariants
    ]
    entries.append(("exact_all_zero_64b", FAM_ZERO_ERASED, all_zeros.copy(), (-507, 0)))
    entries.append(("exact_all_erased_64b", FAM_ZERO_ERASED, all_ones.copy(), (-507, 0)))
    return entries


def _compile_single_spec(sig_id: int, entry: RawSpecEntry) -> SignatureSpec:
    name, fam, weights, override = entry
    active_k = int(np.count_nonzero(weights))
    if override is not None:
        bias, shift = override
        acc_min = (1 << shift) - bias
        min_matches = (active_k + acc_min + 1) // 2
        denom = 1 << active_k
        tail_sum = sum(
            math.comb(active_k, matches)
            for matches in range(max(0, min_matches), active_k + 1)
        )
        fp_prob = tail_sum / denom
        tau = (active_k - acc_min) // 2
        exact_act = min(127, max(0, (active_k + bias) >> shift))
    else:
        bias, shift, tau, exact_act, fp_prob = _compute_threshold_params(weights)

    assert fp_prob < 1e-7, f"Sig {sig_id} ({name}) FP prob {fp_prob:.3e} >= 1e-7"
    return SignatureSpec(
        sig_id=sig_id,
        name=name,
        family=fam,
        weights=weights,
        active_bits=active_k,
        bias=bias,
        shift=shift,
        tau_bit_flips=tau,
        exact_activation=exact_act,
        csprng_fp_prob=fp_prob,
    )


def _build_all_128_specs() -> List[SignatureSpec]:
    family_groups = (
        (FAM_FS_META, _fs_meta_specs()),
        (FAM_DB, _db_specs()),
        (FAM_DOC_TEXT, _doc_text_specs()),
        (FAM_ARCHIVE, _archive_specs()),
        (FAM_MEDIA, _media_specs()),
        (FAM_EXEC, _exec_specs()),
        (FAM_DISK_CRYPTO, _disk_crypto_specs()),
    )
    entries: List[RawSpecEntry] = [
        (name, fam, builder.w.copy(), None)
        for fam, group in family_groups
        for name, builder in group
    ]
    entries.extend(_struct_invariant_entries())

    assert len(entries) == NUM_SIGNATURES, f"Expected {NUM_SIGNATURES}, got {len(entries)}"
    return [_compile_single_spec(sig_id, entry) for sig_id, entry in enumerate(entries)]


SIGNATURE_BANK: List[SignatureSpec] = _build_all_128_specs()
SIGNATURE_INDEX: dict[str, int] = {spec.name: spec.sig_id for spec in SIGNATURE_BANK}


def sig_id(name: str) -> int:
    """Return Layer-1 detector index [0..127] for a canonical signature name."""
    return SIGNATURE_INDEX[name]


def sig_ids(*names: str) -> List[int]:
    """Return Layer-1 detector indices for multiple canonical signature names."""
    return [SIGNATURE_INDEX[name] for name in names]


def header_bytes_to_bipolar(hdr: bytes) -> np.ndarray:
    """Convert 64-byte header into 512 bipolar {-1, +1} bits (MSB-first per byte)."""
    assert len(hdr) == HEADER_BYTES, f"Expected 64 bytes, got {len(hdr)}"
    arr = np.frombuffer(hdr, dtype=np.uint8)
    bits = np.unpackbits(arr, bitorder="big")
    return (bits.astype(np.int8) * 2) - 1


def bipolar_to_header_bytes(bipolar: np.ndarray) -> bytes:
    """Inverse of header_bytes_to_bipolar for 512 bipolar bits."""
    assert bipolar.shape == (HEADER_BITS,)
    bits = (bipolar > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="big").tobytes()


def generate_canonical_header(
    sig_id: int, rng: Optional[np.random.Generator] = None
) -> bytes:
    """Synthesize a valid 64-byte header matching detector sig_id."""
    spec = SIGNATURE_BANK[sig_id]
    if rng is None:
        rng = np.random.default_rng(10_000 + sig_id)

    zero_const_id = 126
    erased_const_id = 127
    if spec.family == FAM_DOC_TEXT:
        alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789_ /:=\n"
        ascii_pool = np.frombuffer(alphabet, dtype=np.uint8)
        raw = rng.choice(ascii_pool, size=HEADER_BYTES).astype(np.uint8)
    elif sig_id == zero_const_id:
        raw = np.zeros(HEADER_BYTES, dtype=np.uint8)
    elif sig_id == erased_const_id:
        raw = np.full(HEADER_BYTES, 0xFF, dtype=np.uint8)
    else:
        raw = rng.integers(0, 256, size=HEADER_BYTES, dtype=np.uint8)

    bipolar = header_bytes_to_bipolar(raw.tobytes())
    bipolar[spec.weights == 1] = 1
    bipolar[spec.weights == -1] = -1
    return bipolar_to_header_bytes(bipolar)
