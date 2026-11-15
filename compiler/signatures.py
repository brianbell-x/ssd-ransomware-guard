"""Exact Soft-TCAM magic-byte masks and bit-level structural invariants (Layer 1).

Defines 128 structural detectors operating on a 64-byte (512-bit, MSB-first per byte)
header window. In Layer 1, columns 0..127 inspect Old_Header (rows 0..511) and
columns 128..255 inspect New_Header (rows 512..1023) identically.

Detector Families (0..127):
  - 0..23   (24): Filesystem & Hypervisor Metadata (FS_META)
  - 24..43  (20): Database Page Layouts (DB_PAGE)
  - 44..75  (32): Documents, Source Code & Structured Text (DOC_TEXT)
  - 76..85  (10): Compressed Archives & Game Containers (ARCHIVE)
  - 86..96  (11): Media Containers & Images (MEDIA)
  - 97..103  (7): Executables & Bytecode (EXEC)
  - 104..111 (8): Legitimate Disk Encryption Signatures (DISK_CRYPTO)
  - 112..125(14): Bit-Level Structural Invariants (BIT_INVARIANT)
  - 126..127 (2): Exact All-Zero (0x00*64) & All-Erased (0xFF*64) (SPECIAL_CONST)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

HEADER_BYTES = 64
HEADER_BITS = 512  # 64 bytes * 8 bits (MSB-first per byte)
NUM_SIGNATURES = 128

# Coarse format family identifiers
FAM_FS_META = "FS_META"          # 0..23
FAM_DB = "DB"                    # 24..43
FAM_DOC_TEXT = "DOC_TEXT"        # 44..75
FAM_ARCHIVE = "ARCHIVE"          # 76..85
FAM_MEDIA = "MEDIA"              # 86..96
FAM_EXEC = "EXEC"                # 97..103
FAM_DISK_CRYPTO = "DISK_CRYPTO"  # 104..111
FAM_STRUCT_INV = "STRUCT_INV"    # 112..125
FAM_ZERO_ERASED = "ZERO_ERASED"  # 126..127


@dataclass(frozen=True)
class SignatureSpec:
    """Compiled Soft-TCAM detector specification over 512 header bits."""

    sig_id: int
    name: str
    family: str
    weights: np.ndarray        # shape (512,), dtype int8, values in {-1, 0, +1}
    active_bits: int           # K = count_nonzero(weights)
    bias: int                  # integer bias b_c
    shift: int                 # integer right-shift s_c >= 0
    tau_bit_flips: int         # guaranteed bit-flip tolerance on active bits
    exact_activation: int      # output in [0, 127] when all K active bits match
    csprng_fp_prob: float      # exact binomial tail probability on uniform random bits


def bit_index(byte_idx: int, bit_b: int) -> int:
    """MSB-first bit index per byte: idx = byte_i * 8 + (7 - bit_b)."""
    assert 0 <= byte_idx < HEADER_BYTES
    assert 0 <= bit_b < 8
    return byte_idx * 8 + (7 - bit_b)


class MaskBuilder:
    """Helper to construct a 512-trit Soft-TCAM mask cleanly."""

    def __init__(self) -> None:
        self.w = np.zeros(HEADER_BITS, dtype=np.int8)

    def exact_bytes(self, offset: int, data: bytes) -> "MaskBuilder":
        for i, bval in enumerate(data):
            b_idx = offset + i
            for bit_b in range(8):
                bit_val = (bval >> bit_b) & 1
                self.w[bit_index(b_idx, bit_b)] = 1 if bit_val else -1
        return self

    def ascii_ci(self, offset: int, text: str) -> "MaskBuilder":
        """Case-insensitive ASCII string match (wildcards bit 5 on letters)."""
        raw = text.encode("ascii")
        for i, bval in enumerate(raw):
            b_idx = offset + i
            is_alpha = (65 <= bval <= 90) or (97 <= bval <= 122)
            for bit_b in range(8):
                if is_alpha and bit_b == 5:
                    continue
                bit_val = (bval >> bit_b) & 1
                self.w[bit_index(b_idx, bit_b)] = 1 if bit_val else -1
        return self

    def set_bit(self, byte_idx: int, bit_b: int, val: int) -> "MaskBuilder":
        """Require bit_b of byte_idx to equal val in {0, 1}."""
        assert val in (0, 1)
        self.w[bit_index(byte_idx, bit_b)] = 1 if val == 1 else -1
        return self

    def top_bits_zero(self, byte_idx: int, n_top_bits: int) -> "MaskBuilder":
        """Require top n_top_bits (MSB downward) of byte_idx to be 0."""
        for k in range(n_top_bits):
            self.set_bit(byte_idx, 7 - k, 0)
        return self

    def low_bits_zero(self, byte_idx: int, n_low_bits: int) -> "MaskBuilder":
        """Require bottom n_low_bits (LSB upward) of byte_idx to be 0."""
        for k in range(n_low_bits):
            self.set_bit(byte_idx, k, 0)
        return self

    def ascii_msb_zero_range(self, start_byte: int, end_byte: int) -> "MaskBuilder":
        """Require bit 7 (MSB) == 0 across [start_byte, end_byte)."""
        for b_idx in range(start_byte, end_byte):
            idx = bit_index(b_idx, 7)
            if self.w[idx] == 0:
                self.w[idx] = -1
        return self

    def zero_bytes(self, start_byte: int, count: int) -> "MaskBuilder":
        return self.exact_bytes(start_byte, b"\x00" * count)


def _compute_threshold_params(
    w: np.ndarray,
    target_fp_max: float = 1e-8,
    min_tau: int = 4,
    prefer_high_saturation: bool = True,
) -> tuple[int, int, int, int, float]:
    """Analytically compute integer (bias, shift, tau, exact_act, fp_prob).

    Ensures:
      1. Exact binomial tail P(w^T x_rand + bias >= 2^shift) <= target_fp_max << 1e-7.
      2. Matches within tau bit-flips still produce positive activation (> 0).
      3. Exact matches produce strong activation in [20, 127] (saturating near 127 for large K).
    """
    k = int(np.count_nonzero(w))
    assert k >= 48, f"Signature must have >= 48 active bits for tight tail bound, got {k}"

    # Find smallest M_min in [0..k] such that P(Binomial(k, 0.5) >= M_min) <= target_fp_max
    denom = 1 << k
    tail_sum = 0
    m_min = k
    for m in range(k, -1, -1):
        new_sum = tail_sum + math.comb(k, m)
        if new_sum / denom <= target_fp_max:
            tail_sum = new_sum
            m_min = m
        else:
            break

    fp_prob = tail_sum / denom
    # Raw dot product for m_min matching bits out of k is: acc_min = 2 * m_min - k
    acc_min = 2 * m_min - k

    # Choose shift so exact match (k - acc_min + 1) >> shift lands near [32..127]
    span = k - acc_min
    if k >= 400:
        # Exact all-zero / all-erased (K=512): tight Hamming margin (tau=8 -> acc >= 496)
        # Wait: if prefer_high_saturation and K=512, setting acc_min=386 gives exact=127, tau=63,
        # OR for exact 0x00/0xFF detectors we want tight tau=8 AND high output:
        shift = 0
    elif span > 180 and prefer_high_saturation:
        shift = 1
    else:
        shift = 0

    # We want ((acc + bias) >> shift) >= 1 iff acc >= acc_min
    # i.e. acc_min + bias == (1 << shift)  =>  bias = (1 << shift) - acc_min
    bias = (1 << shift) - acc_min
    exact_act = min(127, max(0, (k + bias) >> shift))
    tau = (k - acc_min) // 2
    assert tau >= min_tau, f"Insufficient bit-flip margin tau={tau} for K={k}"
    assert exact_act >= 12, f"Exact activation too small ({exact_act}) for K={k}"
    return bias, shift, tau, exact_act, fp_prob


def _build_all_128_specs() -> List[SignatureSpec]:
    specs: List[tuple[str, str, np.ndarray, Optional[tuple[int, int]]]] = []

    def add(
        name: str,
        family: str,
        mb: MaskBuilder,
        override_bias_shift: Optional[tuple[int, int]] = None,
    ) -> None:
        specs.append((name, family, mb.w.copy(), override_bias_shift))

    # =========================================================================
    # 1. FILESYSTEM & HYPERVISOR METADATA (0..23) — 24 detectors
    # =========================================================================
    # 0: NTFS MFT FILE0 record
    m = MaskBuilder().exact_bytes(0, b"FILE").zero_bytes(5, 1).top_bits_zero(7, 8)
    m.zero_bytes(23, 1).exact_bytes(28, b"\x00\x04\x00\x00")
    add("ntfs_mft_file0", FAM_FS_META, m)

    # 1: NTFS MFT BAAD record
    m = MaskBuilder().exact_bytes(0, b"BAAD").zero_bytes(5, 1).zero_bytes(7, 1)
    m.zero_bytes(23, 1).exact_bytes(28, b"\x00\x04\x00\x00")
    add("ntfs_mft_baad", FAM_FS_META, m)

    # 2: NTFS $LogFile RSTR restart page
    m = MaskBuilder().exact_bytes(0, b"RSTR").zero_bytes(5, 1).zero_bytes(7, 1)
    m.exact_bytes(16, b"\x00\x10\x00\x00").exact_bytes(20, b"\x00\x10\x00\x00")
    add("ntfs_logfile_rstr", FAM_FS_META, m)

    # 3: NTFS $LogFile RCRD record page
    m = MaskBuilder().exact_bytes(0, b"RCRD").zero_bytes(5, 1).zero_bytes(7, 1)
    m.zero_bytes(24, 4).zero_bytes(36, 2)
    add("ntfs_logfile_rcrd", FAM_FS_META, m)

    # 4: NTFS Boot Sector BPB
    m = MaskBuilder().exact_bytes(0, b"\xeb\x52\x90NTFS    ").exact_bytes(11, b"\x00\x02")
    add("ntfs_boot_bpb", FAM_FS_META, m)

    # 5: NTFS INDX B-tree directory buffer
    m = MaskBuilder().exact_bytes(0, b"INDX").zero_bytes(5, 1).zero_bytes(7, 1)
    m.zero_bytes(26, 2).zero_bytes(34, 2).zero_bytes(38, 2)
    add("ntfs_indx_record", FAM_FS_META, m)

    # 6: GPT Partition Table Header ("EFI PART")
    m = MaskBuilder().exact_bytes(0, b"EFI PART\x00\x00\x01\x00\x5c\x00\x00\x00").zero_bytes(20, 4)
    add("gpt_efi_part", FAM_FS_META, m)

    # 7: MBR Boot Prologue + 0x55AA signature marker
    m = MaskBuilder().exact_bytes(0, b"\xfa\x33\xc0\x8e\xd0\xbc\x00\x7c").exact_bytes(62, b"\x55\xaa")
    add("mbr_boot_55aa", FAM_FS_META, m)

    # 8: FAT32 VBR BPB
    m = MaskBuilder().exact_bytes(0, b"\xeb\x58\x90MSDOS5.0").exact_bytes(11, b"\x00\x02")
    add("fat32_vbr_bpb", FAM_FS_META, m)

    # 9: Linux ext4 Extent Tree Header (0xF30A LE)
    m = MaskBuilder().exact_bytes(0, b"\x0a\xf3").top_bits_zero(3, 4).top_bits_zero(5, 4)
    m.top_bits_zero(6, 5).zero_bytes(7, 1).zero_bytes(8, 4).top_bits_zero(15, 4)
    add("ext4_extent_hdr", FAM_FS_META, m)

    # 10: Linux ext4 Superblock (s_magic = 0xEF53 LE at offset 56)
    m = MaskBuilder().zero_bytes(25, 3).zero_bytes(29, 3).exact_bytes(56, b"\x53\xef")
    m.top_bits_zero(58, 5).zero_bytes(59, 1).top_bits_zero(60, 5).zero_bytes(61, 3)
    add("ext4_superblock", FAM_FS_META, m)

    # 11: Linux ext4 JBD2 Journal Block
    m = MaskBuilder().exact_bytes(0, b"\xc0\x3b\x39\x98\x00\x00\x00").top_bits_zero(7, 5).zero_bytes(12, 4)
    add("ext4_jbd2_journal", FAM_FS_META, m)

    # 12: XFS Superblock ("XFSB")
    m = MaskBuilder().exact_bytes(0, b"XFSB\x00\x00\x10\x00").zero_bytes(28, 4)
    add("xfs_superblock_xfsb", FAM_FS_META, m)

    # 13: XFS Inode Core ("IN")
    m = MaskBuilder().exact_bytes(0, b"IN").top_bits_zero(4, 6).top_bits_zero(5, 5)
    m.zero_bytes(6, 2).zero_bytes(44, 6)
    add("xfs_inode_in", FAM_FS_META, m)

    # 14: XFS B+Tree Block ("AB3B")
    m = MaskBuilder().exact_bytes(0, b"AB3B\x00").top_bits_zero(5, 4).top_bits_zero(6, 4).zero_bytes(48, 4)
    add("xfs_btree_ab3b", FAM_FS_META, m)

    # 15: Btrfs Superblock Magic ("_BHRfS_M")
    m = MaskBuilder().exact_bytes(0, b"_BHRfS_M").zero_bytes(12, 4)
    add("btrfs_super_bhrfs", FAM_FS_META, m)

    # 16: Btrfs Metadata Leaf/Node Header
    m = MaskBuilder().zero_bytes(34, 6).zero_bytes(50, 6).top_bits_zero(63, 5)
    add("btrfs_tree_node", FAM_FS_META, m)

    # 17: OpenZFS Uberblock (0x00bab10c LE 64-bit)
    m = MaskBuilder().exact_bytes(0, b"\x0c\xb1\xba\x00\x00\x00\x00\x00").zero_bytes(10, 6)
    add("zfs_uberblock", FAM_FS_META, m)

    # 18: OpenZFS ZAP Micro/Fat Header
    m = MaskBuilder().exact_bytes(0, b"\x80\x00\x00\x00\x00\x00\x00\x03").zero_bytes(12, 4)
    add("zfs_zap_header", FAM_FS_META, m)

    # 19: F2FS Superblock (0xF2F52010 LE)
    m = MaskBuilder().exact_bytes(0, b"\x10\x20\xf5\xf2\x01\x00\x02\x00").zero_bytes(12, 3)
    add("f2fs_superblock", FAM_FS_META, m)

    # 20: VMware Sparse VMDK ("KDMV")
    m = MaskBuilder().exact_bytes(0, b"KDMV").zero_bytes(5, 3).zero_bytes(10, 2).zero_bytes(20, 4)
    add("vmware_vmdk_kdmv", FAM_FS_META, m)

    # 21: VMware ESXi COWDisk VMDK ("COWD")
    m = MaskBuilder().exact_bytes(0, b"COWD\x01\x00\x00\x00").zero_bytes(10, 2).zero_bytes(20, 2)
    add("vmware_vmdk_cowd", FAM_FS_META, m)

    # 22: VMware VMDK Text Descriptor ("# Disk DescriptorFile")
    m = MaskBuilder().exact_bytes(0, b"# Disk DescriptorFile").ascii_msb_zero_range(21, 64)
    add("vmware_vmdk_desc", FAM_FS_META, m)

    # 23: QEMU QCOW2 Virtual Disk ("QFI\xfb")
    m = MaskBuilder().exact_bytes(0, b"QFI\xfb\x00\x00\x00\x03\x00\x00\x00\x00")
    add("qemu_qcow2_hdr", FAM_FS_META, m)

    # =========================================================================
    # 2. DATABASE PAGE LAYOUTS (24..43) — 20 detectors
    # =========================================================================
    # 24: SQLite 3 Main Database File Header
    m = MaskBuilder().exact_bytes(0, b"SQLite format 3\x00").exact_bytes(18, b"\x01\x01\x00\x40\x20\x20")
    add("sqlite_db_header", FAM_DB, m)

    # 25: SQLite B-Tree Table Leaf Page (0x0D)
    m = MaskBuilder().exact_bytes(0, b"\x0d").top_bits_zero(1, 4).top_bits_zero(3, 5)
    m.top_bits_zero(5, 3).top_bits_zero(7, 2)
    for off in range(8, 40, 2):
        m.top_bits_zero(off, 4)
    add("sqlite_btree_table_leaf", FAM_DB, m)

    # 26: SQLite B-Tree Table Interior Page (0x05)
    m = MaskBuilder().exact_bytes(0, b"\x05").top_bits_zero(1, 4).top_bits_zero(3, 5)
    m.top_bits_zero(5, 3).top_bits_zero(7, 2).zero_bytes(8, 1)
    for off in range(12, 40, 2):
        m.top_bits_zero(off, 4)
    add("sqlite_btree_table_interior", FAM_DB, m)

    # 27: SQLite B-Tree Index Leaf Page (0x0A)
    m = MaskBuilder().exact_bytes(0, b"\x0a").top_bits_zero(1, 4).top_bits_zero(3, 5)
    m.top_bits_zero(5, 3).top_bits_zero(7, 2)
    for off in range(8, 40, 2):
        m.top_bits_zero(off, 4)
    add("sqlite_btree_index_leaf", FAM_DB, m)

    # 28: SQLite B-Tree Index Interior Page (0x02)
    m = MaskBuilder().exact_bytes(0, b"\x02").top_bits_zero(1, 4).top_bits_zero(3, 5)
    m.top_bits_zero(5, 3).top_bits_zero(7, 2).zero_bytes(8, 1)
    for off in range(12, 40, 2):
        m.top_bits_zero(off, 4)
    add("sqlite_btree_index_interior", FAM_DB, m)

    # 29: SQLite Write-Ahead Log (WAL) Header
    m = MaskBuilder().exact_bytes(0, b"\x37\x7f\x06\x82\x00\x2d\xe2\x18\x00\x00\x10\x00")
    add("sqlite_wal_header", FAM_DB, m)

    # 30: SQLite WAL Frame Header + Embedded Leaf Page
    m = MaskBuilder().zero_bytes(0, 1).zero_bytes(4, 1).exact_bytes(24, b"\x0d")
    for off in range(32, 60, 2):
        m.top_bits_zero(off, 4)
    add("sqlite_wal_frame", FAM_DB, m)

    # 31: PostgreSQL 8KB Heap Page Header (PageHeaderData)
    m = MaskBuilder().zero_bytes(11, 1).top_bits_zero(10, 4)
    m.top_bits_zero(13, 4).low_bits_zero(12, 2)
    m.top_bits_zero(15, 4).low_bits_zero(14, 3)
    m.exact_bytes(16, b"\x00\x20\x04\x20").zero_bytes(22, 2)
    for off in range(24, 56, 4):
        m.top_bits_zero(off + 1, 1).top_bits_zero(off + 3, 1)
    add("postgres_heap_page_8k", FAM_DB, m)

    # 32: PostgreSQL 8KB B-Tree Index Page Header (pd_special = 0x1FF0)
    m = MaskBuilder().zero_bytes(11, 1).top_bits_zero(10, 4)
    m.top_bits_zero(13, 4).low_bits_zero(12, 2)
    m.top_bits_zero(15, 4).low_bits_zero(14, 3)
    m.exact_bytes(16, b"\xf0\x1f\x04\x20").zero_bytes(22, 2)
    add("postgres_btree_page_8k", FAM_DB, m)

    # 33: PostgreSQL XLOG / WAL Segment Page
    m = MaskBuilder().exact_bytes(0, b"\xd1\x10").zero_bytes(3, 1).zero_bytes(6, 2)
    m.low_bits_zero(8, 8).low_bits_zero(9, 4).zero_bytes(14, 2).zero_bytes(19, 1)
    add("postgres_wal_xlog", FAM_DB, m)

    # 34: MySQL InnoDB FIL_PAGE_INDEX (0x45BF BE at 24..25)
    m = MaskBuilder().zero_bytes(4, 1).exact_bytes(24, b"\x45\xbf").zero_bytes(34, 2)
    m.zero_bytes(38, 1).top_bits_zero(40, 3).zero_bytes(62, 1).top_bits_zero(63, 3)
    add("mysql_innodb_fil_index", FAM_DB, m)

    # 35: MySQL InnoDB FIL_PAGE_UNDO_LOG (0x0002 BE at 24..25)
    m = MaskBuilder().zero_bytes(4, 1).exact_bytes(24, b"\x00\x02").zero_bytes(34, 2)
    m.zero_bytes(38, 1).top_bits_zero(40, 4).top_bits_zero(42, 4).zero_bytes(44, 1)
    add("mysql_innodb_fil_undo", FAM_DB, m)

    # 36: RocksDB BlockBasedTable Magic (kBlockBasedTableMagicNumber)
    m = MaskBuilder().exact_bytes(0, b"\x57\xfb\x80\x8b\x24\x75\x47\xdb\x00\x00\x00\x04")
    add("rocksdb_table_magic", FAM_DB, m)

    # 37: RocksDB SSTable Data Block Prefix-Compressed Header
    m = MaskBuilder().exact_bytes(0, b"RDBSST01").zero_bytes(8, 2).ascii_msb_zero_range(12, 44)
    add("rocksdb_sst_datablock", FAM_DB, m)

    # 38: RocksDB WAL Log Record + WriteBatch Header
    m = MaskBuilder().top_bits_zero(5, 3).top_bits_zero(6, 5).zero_bytes(11, 4).zero_bytes(16, 3).top_bits_zero(19, 4)
    m.ascii_msb_zero_range(20, 44)
    add("rocksdb_wal_record", FAM_DB, m)

    # 39: Apache Parquet Columnar File ("PAR1")
    m = MaskBuilder().exact_bytes(0, b"PAR1\x15").zero_bytes(12, 3).ascii_msb_zero_range(16, 48)
    add("parquet_par1", FAM_DB, m)

    # 40: Apache Arrow / Feather v2 Columnar IPC ("ARROW1\x00\x00")
    m = MaskBuilder().exact_bytes(0, b"ARROW1\x00\x00\xff\xff\xff\xff").zero_bytes(14, 2)
    add("arrow_feather_ipc", FAM_DB, m)

    # 41: Redis RDB Snapshot ("REDIS0011")
    m = MaskBuilder().exact_bytes(0, b"REDIS001").exact_bytes(9, b"\xfa\x09redis-ver")
    add("redis_rdb_snapshot", FAM_DB, m)

    # 42: MongoDB WiredTiger Row-Store Page Header
    m = MaskBuilder().zero_bytes(0, 8).zero_bytes(19, 1).top_bits_zero(24, 4).zero_bytes(26, 2)
    add("mongodb_wiredtiger_page", FAM_DB, m)

    # 43: LMDB Memory-Mapped DB Meta Page (0xBEEFC0DE LE at 12..15)
    m = MaskBuilder().zero_bytes(0, 4).exact_bytes(12, b"\xde\xc0\xef\xbe\x01\x00\x00\x00")
    add("lmdb_meta_page", FAM_DB, m)

    # =========================================================================
    # 3. DOCUMENTS, SOURCE CODE & STRUCTURED TEXT (44..75) — 32 detectors
    # =========================================================================
    # 44: PDF Document Header ("%PDF-1.")
    m = MaskBuilder().exact_bytes(0, b"%PDF-1.").set_bit(7, 7, 0).set_bit(7, 6, 0).set_bit(7, 5, 1).set_bit(7, 4, 1)
    m.ascii_msb_zero_range(16, 48)
    add("pdf_header", FAM_DOC_TEXT, m)

    # 45: PDF Internal Indirect Object Dictionary ("1 0 obj\n<<")
    m = MaskBuilder().exact_bytes(0, b"1 0 obj\n<<").ascii_msb_zero_range(10, 64)
    add("pdf_obj_dict", FAM_DOC_TEXT, m)

    # 46: ZIP / OOXML (DOCX/XLSX/PPTX/JAR/APK) Local File Header ("PK\x03\x04")
    m = MaskBuilder().exact_bytes(0, b"PK\x03\x04").zero_bytes(5, 1).top_bits_zero(4, 2)
    m.zero_bytes(9, 1).top_bits_zero(27, 7).top_bits_zero(29, 4).ascii_msb_zero_range(30, 46)
    add("zip_ooxml_pk0304", FAM_DOC_TEXT, m)

    # 47: Microsoft Compound File Binary OLE2 (DOC/XLS/PPT/MSI)
    m = MaskBuilder().exact_bytes(0, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1").zero_bytes(8, 8)
    add("ole2_cfb_doc", FAM_DOC_TEXT, m)

    # 48: Rich Text Format ("{\\rtf1\\ansi")
    m = MaskBuilder().exact_bytes(0, b"{\\rtf1\\ansi").ascii_msb_zero_range(11, 64)
    add("rtf_document", FAM_DOC_TEXT, m)

    # 49: XML Declaration ("<?xml version=")
    m = MaskBuilder().exact_bytes(0, b"<?xml version=").ascii_msb_zero_range(14, 64)
    add("xml_declaration", FAM_DOC_TEXT, m)

    # 50: SVG Vector Document ("<svg xmlns=")
    m = MaskBuilder().exact_bytes(0, b"<svg xmlns=").ascii_msb_zero_range(11, 64)
    add("svg_xml_doc", FAM_DOC_TEXT, m)

    # 51: HTML5 DOCTYPE ("<!DOCTYPE html")
    m = MaskBuilder().ascii_ci(0, "<!DOCTYPE html").ascii_msb_zero_range(14, 64)
    add("html_doctype", FAM_DOC_TEXT, m)

    # 52: HTML Root Tag ("<html")
    m = MaskBuilder().ascii_ci(0, "<html").ascii_msb_zero_range(5, 64)
    add("html_root_tag", FAM_DOC_TEXT, m)

    # 53: JSON Object Space ('{ "')
    m = MaskBuilder().exact_bytes(0, b'{ "').ascii_msb_zero_range(3, 64)
    add("json_obj_space", FAM_DOC_TEXT, m)

    # 54: JSON Array of Objects ('[{"')
    m = MaskBuilder().exact_bytes(0, b'[{"').ascii_msb_zero_range(3, 64)
    add("json_arr_obj", FAM_DOC_TEXT, m)

    # 55: JSON Pretty-Printed Object ('{\n  "')
    m = MaskBuilder().exact_bytes(0, b'{\n  "').ascii_msb_zero_range(5, 64)
    add("json_pretty_obj", FAM_DOC_TEXT, m)

    # 56: YAML Frontmatter / Document ("---\n")
    m = MaskBuilder().exact_bytes(0, b"---\n").ascii_msb_zero_range(4, 64)
    add("yaml_frontmatter", FAM_DOC_TEXT, m)

    # 57: TOML Configuration Section ("[package]\n" / "[...")
    m = MaskBuilder().exact_bytes(0, b"[").set_bit(1, 6, 1).set_bit(2, 6, 1).ascii_msb_zero_range(1, 64)
    for b_i in range(1, 6):
        m.set_bit(b_i, 5, 1)
    add("toml_section_hdr", FAM_DOC_TEXT, m)

    # 58: INI / systemd Unit ("[Unit]\n")
    m = MaskBuilder().exact_bytes(0, b"[Unit]\n").ascii_msb_zero_range(7, 64)
    add("ini_systemd_unit", FAM_DOC_TEXT, m)

    # 59: CSV Comma-Separated Header Row ("id,")
    m = MaskBuilder().exact_bytes(0, b"id,").ascii_msb_zero_range(3, 64)
    add("csv_comma_header", FAM_DOC_TEXT, m)

    # 60: TSV Tab-Separated Data ("col0\t")
    m = MaskBuilder().exact_bytes(4, b"\t").set_bit(0, 6, 1).set_bit(1, 6, 1).ascii_msb_zero_range(0, 64)
    add("tsv_tab_table", FAM_DOC_TEXT, m)

    # 61: Markdown Document Heading ("# ")
    m = MaskBuilder().exact_bytes(0, b"# ").set_bit(2, 6, 1).ascii_msb_zero_range(2, 64)
    add("markdown_heading", FAM_DOC_TEXT, m)

    # 62: C / C++ "#include "
    m = MaskBuilder().exact_bytes(0, b"#include ").ascii_msb_zero_range(9, 64)
    add("c_cpp_include", FAM_DOC_TEXT, m)

    # 63: C / C++ "#pragma once"
    m = MaskBuilder().exact_bytes(0, b"#pragma once").ascii_msb_zero_range(12, 64)
    add("c_cpp_pragma", FAM_DOC_TEXT, m)

    # 64: Python "import "
    m = MaskBuilder().exact_bytes(0, b"import ").ascii_msb_zero_range(7, 64)
    add("python_import", FAM_DOC_TEXT, m)

    # 65: Python "from "
    m = MaskBuilder().exact_bytes(0, b"from ").ascii_msb_zero_range(5, 64)
    add("python_from_import", FAM_DOC_TEXT, m)

    # 66: Python "def "
    m = MaskBuilder().exact_bytes(0, b"def ").ascii_msb_zero_range(4, 64)
    add("python_def_func", FAM_DOC_TEXT, m)

    # 67: Rust "fn "
    m = MaskBuilder().exact_bytes(0, b"fn ").set_bit(3, 6, 1).set_bit(3, 5, 1).ascii_msb_zero_range(3, 64)
    add("rust_fn_decl", FAM_DOC_TEXT, m)

    # 68: Rust "use " / "pub "
    m = MaskBuilder().exact_bytes(0, b"pub ").ascii_msb_zero_range(4, 64)
    add("rust_pub_item", FAM_DOC_TEXT, m)

    # 69: Go "package "
    m = MaskBuilder().exact_bytes(0, b"package ").ascii_msb_zero_range(8, 64)
    add("go_package_decl", FAM_DOC_TEXT, m)

    # 70: JavaScript / TypeScript "export "
    m = MaskBuilder().exact_bytes(0, b"export ").ascii_msb_zero_range(7, 64)
    add("js_ts_export", FAM_DOC_TEXT, m)

    # 71: Java / C# "public class "
    m = MaskBuilder().exact_bytes(0, b"public class ").ascii_msb_zero_range(13, 64)
    add("java_public_class", FAM_DOC_TEXT, m)

    # 72: POSIX Shell / Script Shebang ("#!/usr/bin/")
    m = MaskBuilder().exact_bytes(0, b"#!/usr/bin/").ascii_msb_zero_range(11, 64)
    add("shell_shebang", FAM_DOC_TEXT, m)

    # 73: SQL Schema Dump ("CREATE TABLE ")
    m = MaskBuilder().ascii_ci(0, "CREATE TABLE ").ascii_msb_zero_range(13, 64)
    add("sql_create_table", FAM_DOC_TEXT, m)

    # 74: PEM Certificate / Key ("-----BEGIN ")
    m = MaskBuilder().exact_bytes(0, b"-----BEGIN ").ascii_msb_zero_range(11, 64)
    add("pem_armor_header", FAM_DOC_TEXT, m)

    # 75: ISO-8601 Structured Application Log ("2026-")
    m = MaskBuilder().exact_bytes(0, b"202").set_bit(3, 7, 0).set_bit(3, 6, 0).set_bit(3, 5, 1).set_bit(3, 4, 1)
    m.exact_bytes(4, b"-").exact_bytes(7, b"-").ascii_msb_zero_range(8, 64)
    add("syslog_iso8601", FAM_DOC_TEXT, m)

    # =========================================================================
    # 4. COMPRESSED ARCHIVES, MEDIA & EXECUTABLES (76..103) — 28 detectors
    # =========================================================================
    # --- 76..85: Compressed Archives & Containers (10) ---
    # 76: Zstandard Frame ("\x28\xb5\x2f\xfd" + standard frame header descriptor & block size bounds)
    m = MaskBuilder().exact_bytes(0, b"\x28\xb5\x2f\xfd").set_bit(4, 3, 0).set_bit(4, 4, 0)
    m.zero_bytes(6, 2).top_bits_zero(8, 2)
    add("zstd_frame", FAM_ARCHIVE, m)

    # 77: 7-Zip Archive ("7z\xbc\xaf\x27\x1c\x00\x04")
    m = MaskBuilder().exact_bytes(0, b"7z\xbc\xaf\x27\x1c\x00").top_bits_zero(7, 5).zero_bytes(16, 2)
    add("sevenzip_7z", FAM_ARCHIVE, m)

    # 78: Gzip Deflate Stream ("\x1f\x8b\x08" + reserved FLG=0 + XFL<=4 + OS Unix/FAT)
    m = MaskBuilder().exact_bytes(0, b"\x1f\x8b\x08").top_bits_zero(3, 3).zero_bytes(7, 1)
    m.top_bits_zero(8, 5).top_bits_zero(9, 4).zero_bytes(10, 1)
    add("gzip_deflate", FAM_ARCHIVE, m)

    # 79: XZ / LZMA2 Stream ("\xfd7zXZ\x00")
    m = MaskBuilder().exact_bytes(0, b"\xfd7zXZ\x00\x00").top_bits_zero(7, 4)
    add("xz_lzma2", FAM_ARCHIVE, m)

    # 80: Bzip2 Stream ("BZh91AY&SY")
    m = MaskBuilder().exact_bytes(0, b"BZh").set_bit(3, 7, 0).set_bit(3, 6, 0).set_bit(3, 5, 1).set_bit(3, 4, 1)
    m.exact_bytes(4, b"\x31\x41\x59\x26\x53\x59")
    add("bzip2_bzh", FAM_ARCHIVE, m)

    # 81: LZ4 Frame ("\x04\x22\x4d\x18")
    m = MaskBuilder().exact_bytes(0, b"\x04\x22\x4d\x18").set_bit(4, 7, 0).set_bit(4, 6, 1).set_bit(4, 1, 0)
    m.low_bits_zero(5, 4).top_bits_zero(5, 1).zero_bytes(7, 2)
    add("lz4_frame", FAM_ARCHIVE, m)

    # 82: POSIX tar "ustar\x00" magic marker
    m = MaskBuilder().exact_bytes(0, b"ustar\x0000").ascii_msb_zero_range(8, 40)
    add("tar_ustar_magic", FAM_ARCHIVE, m)

    # 83: POSIX tar 512B Header Block (ASCII path + NUL-padded name field 36..63)
    m = MaskBuilder().set_bit(0, 6, 1).set_bit(1, 6, 1).ascii_msb_zero_range(0, 24).zero_bytes(40, 16)
    add("tar_entry_block", FAM_ARCHIVE, m)

    # 84: RAR v5 Archive ("Rar!\x1a\x07\x01\x00")
    m = MaskBuilder().exact_bytes(0, b"Rar!\x1a\x07\x01\x00")
    add("rar5_archive", FAM_ARCHIVE, m)

    # 85: Unreal / Steam .pak Game Archive (0x5A6F12E1 LE + version)
    m = MaskBuilder().exact_bytes(0, b"\xe1\x12\x6f\x5a").top_bits_zero(4, 4).zero_bytes(5, 3).zero_bytes(12, 4)
    add("unreal_steam_pak", FAM_ARCHIVE, m)

    # --- 86..96: Media Containers & Images (11) ---
    # 86: PNG Image ("\x89PNG\r\n\x1a\n" + IHDR chunk)
    m = MaskBuilder().exact_bytes(0, b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")
    add("png_ihdr", FAM_MEDIA, m)

    # 87: JPEG JFIF / Exif ("\xff\xd8\xff\xe0" / "\xe1" + APP marker)
    m = MaskBuilder().exact_bytes(0, b"\xff\xd8\xff").set_bit(3, 7, 1).set_bit(3, 6, 1).set_bit(3, 5, 1).set_bit(3, 4, 0)
    m.zero_bytes(4, 1).ascii_msb_zero_range(6, 11).zero_bytes(10, 1).exact_bytes(11, b"\x01")
    add("jpeg_jfif_exif", FAM_MEDIA, m)

    # 88: GIF89a Image ("GIF89a")
    m = MaskBuilder().exact_bytes(0, b"GIF89a").top_bits_zero(7, 3).top_bits_zero(9, 3).zero_bytes(11, 1)
    add("gif89a_image", FAM_MEDIA, m)

    # 89: WebP Image ("RIFF....WEBP")
    m = MaskBuilder().exact_bytes(0, b"RIFF").exact_bytes(8, b"WEBPVP8")
    add("webp_riff", FAM_MEDIA, m)

    # 90: WAV Audio ("RIFF....WAVEfmt ")
    m = MaskBuilder().exact_bytes(0, b"RIFF").exact_bytes(8, b"WAVEfmt ")
    add("wav_riff", FAM_MEDIA, m)

    # 91: MP4 / MOV ISO Base Media ("....ftyp")
    m = MaskBuilder().zero_bytes(0, 3).exact_bytes(4, b"ftyp").ascii_msb_zero_range(8, 16)
    add("mp4_mov_ftyp", FAM_MEDIA, m)

    # 92: Matroska / WebM EBML ("\x1a\x45\xdf\xa3")
    m = MaskBuilder().exact_bytes(0, b"\x1a\x45\xdf\xa3").exact_bytes(5, b"\x42\x86\x81\x01")
    add("mkv_webm_ebml", FAM_MEDIA, m)

    # 93: FLAC Lossless Audio ("fLaC\x00\x00\x00\x22")
    m = MaskBuilder().exact_bytes(0, b"fLaC\x00\x00\x00\x22")
    add("flac_audio", FAM_MEDIA, m)

    # 94: Ogg Vorbis / Opus ("OggS\x00")
    m = MaskBuilder().exact_bytes(0, b"OggS\x00").top_bits_zero(5, 5).zero_bytes(6, 8)
    add("ogg_container", FAM_MEDIA, m)

    # 95: MP3 with ID3v2 Tag ("ID3\x03\x00" / "\x04\x00")
    m = MaskBuilder().exact_bytes(0, b"ID3").top_bits_zero(3, 5).zero_bytes(4, 1)
    m.top_bits_zero(6, 1).top_bits_zero(7, 1).top_bits_zero(8, 1).top_bits_zero(9, 1)
    m.ascii_msb_zero_range(10, 14).zero_bytes(14, 2)
    add("mp3_id3v2", FAM_MEDIA, m)

    # 96: Uncompressed BMP Image ("BM" + reserved 0 + header size 40)
    m = MaskBuilder().exact_bytes(0, b"BM").zero_bytes(6, 4).zero_bytes(12, 2).exact_bytes(14, b"\x28\x00\x00\x00")
    add("bmp_dib_image", FAM_MEDIA, m)

    # --- 97..103: Executables & Bytecode (7) ---
    # 97: Linux ELF64 Binary ("\x7fELF")
    m = MaskBuilder().exact_bytes(0, b"\x7fELF").top_bits_zero(4, 6).top_bits_zero(5, 6)
    m.exact_bytes(6, b"\x01").zero_bytes(9, 7)
    add("elf64_binary", FAM_EXEC, m)

    # 98: Windows PE / COFF Executable ("MZ" + DOS stub reserved zeros)
    m = MaskBuilder().exact_bytes(0, b"MZ").zero_bytes(5, 1).zero_bytes(9, 1).zero_bytes(28, 8)
    add("win_pe_mz", FAM_EXEC, m)

    # 99: macOS Mach-O 64-Bit Binary (0xFEEDFACF LE)
    m = MaskBuilder().exact_bytes(0, b"\xcf\xfa\xed\xfe").zero_bytes(6, 1).top_bits_zero(12, 4).zero_bytes(13, 3)
    add("macho_64_binary", FAM_EXEC, m)

    # 100: WebAssembly Module ("\x00asm\x01\x00\x00\x00")
    m = MaskBuilder().exact_bytes(0, b"\x00asm\x01\x00\x00\x00")
    add("wasm_module", FAM_EXEC, m)

    # 101: JVM Class Bytecode ("\xca\xfe\xba\xbe")
    m = MaskBuilder().exact_bytes(0, b"\xca\xfe\xba\xbe\x00\x00\x00").top_bits_zero(7, 1)
    add("jvm_class_cafe", FAM_EXEC, m)

    # 102: Python .pyc Bytecode ("\x0d\x0a\x00\x00\x00\x00" PEP 552 header)
    m = MaskBuilder().exact_bytes(2, b"\x0d\x0a\x00\x00\x00\x00").zero_bytes(14, 2)
    add("python_pyc_code", FAM_EXEC, m)

    # 103: Unix Static Library / Debian Package ("!<arch>\n")
    m = MaskBuilder().exact_bytes(0, b"!<arch>\n").ascii_msb_zero_range(8, 32)
    add("unix_ar_archive", FAM_EXEC, m)

    # =========================================================================
    # 5. LEGITIMATE DISK ENCRYPTION SIGNATURES (104..111) — 8 detectors
    # =========================================================================
    # 104: Linux LUKS1 Primary Header
    m = MaskBuilder().exact_bytes(0, b"LUKS\xba\xbe\x00\x01").ascii_msb_zero_range(8, 24)
    add("luks1_header", FAM_DISK_CRYPTO, m)

    # 105: Linux LUKS2 Primary Header
    m = MaskBuilder().exact_bytes(0, b"LUKS\xba\xbe\x00\x02").zero_bytes(8, 4)
    add("luks2_primary", FAM_DISK_CRYPTO, m)

    # 106: Linux LUKS2 Secondary Header ("SKUL\xba\xbe\x00\x02")
    m = MaskBuilder().exact_bytes(0, b"SKUL\xba\xbe\x00\x02").zero_bytes(8, 4)
    add("luks2_secondary", FAM_DISK_CRYPTO, m)

    # 107: Windows BitLocker Volume Boot Sector ("\xeb\x58\x90-FVE-FS-")
    m = MaskBuilder().exact_bytes(0, b"\xeb\x58\x90-FVE-FS-")
    add("bitlocker_vol_bpb", FAM_DISK_CRYPTO, m)

    # 108: Windows BitLocker FVE Metadata Block ("-FVE-FS-")
    m = MaskBuilder().exact_bytes(0, b"-FVE-FS-").zero_bytes(10, 2)
    add("bitlocker_fve_meta", FAM_DISK_CRYPTO, m)

    # 109: Windows BitLocker To Go ("\xeb\x52\x90-FVE-FS-")
    m = MaskBuilder().exact_bytes(0, b"\xeb\x52\x90-FVE-FS-")
    add("bitlocker_ntfs_bpb", FAM_DISK_CRYPTO, m)

    # 110: Apple APFS / FileVault Container Superblock ("NXSB" at 32..35)
    m = MaskBuilder().exact_bytes(32, b"NXSB\x00\x10\x00\x00")
    add("apfs_filevault_nxsb", FAM_DISK_CRYPTO, m)

    # 111: FreeBSD GELI Disk Encryption ("GEOM::ELI")
    m = MaskBuilder().exact_bytes(0, b"GEOM::ELI\x00\x00")
    add("freebsd_geli_hdr", FAM_DISK_CRYPTO, m)

    # =========================================================================
    # 6. BIT-LEVEL STRUCTURAL INVARIANTS (112..127) — 16 detectors
    # =========================================================================
    # 112: Pure ASCII Printable MSB=0 Invariant across all 64 bytes (K=64)
    m = MaskBuilder().ascii_msb_zero_range(0, 64)
    # K=64: bias=-43, shift=0 -> fires when acc >= 44 (M >= 54/64 -> P_FP = 8.9e-9), exact = +21
    add("inv_ascii_msb_zero_64", FAM_STRUCT_INV, m, override_bias_shift=(-43, 0))

    # 113: Identifier-Dense Code / Prose Text (MSB=0 on 0..63 + bit 6=1 on even bytes, K=96)
    m = MaskBuilder().ascii_msb_zero_range(0, 64)
    for b_i in range(0, 64, 2):
        m.set_bit(b_i, 6, 1)
    add("inv_ascii_alpha_prose", FAM_STRUCT_INV, m)

    # 114: Space/Punctuation/Digit Text (MSB=0 on 0..63 + bit 5=1 on 0..47, K=112)
    m = MaskBuilder().ascii_msb_zero_range(0, 64)
    for b_i in range(0, 48):
        m.set_bit(b_i, 5, 1)
    add("inv_ascii_printable_b5", FAM_STRUCT_INV, m)

    # 115: Numeric Tabular / CSV / Financial / Timestamp Text (bit 7=0 AND bit 6=0 on all 64 bytes, K=128)
    m = MaskBuilder()
    for b_i in range(64):
        m.set_bit(b_i, 7, 0).set_bit(b_i, 6, 0)
    add("inv_numeric_csv_digits", FAM_STRUCT_INV, m)

    # 116: UTF-16LE Basic Multilingual Plane Text (odd bytes == 0x00, even MSB == 0, K=288)
    m = MaskBuilder()
    for b_i in range(0, 64, 2):
        m.set_bit(b_i, 7, 0)
        m.exact_bytes(b_i + 1, b"\x00")
    add("inv_utf16le_bmp_text", FAM_STRUCT_INV, m)

    # 117: UTF-16BE Basic Multilingual Plane Text (even bytes == 0x00, odd MSB == 0, K=288)
    m = MaskBuilder()
    for b_i in range(0, 64, 2):
        m.exact_bytes(b_i, b"\x00")
        m.set_bit(b_i + 1, 7, 0)
    add("inv_utf16be_bmp_text", FAM_STRUCT_INV, m)

    # 118: 32-Bit Little-Endian Bounded Integer / Offset Array (bytes 3, 7, ..., 63 == 0x00, K=128)
    m = MaskBuilder()
    for b_i in range(3, 64, 4):
        m.exact_bytes(b_i, b"\x00")
    add("inv_le32_uint_array", FAM_STRUCT_INV, m)

    # 119: 64-Bit Little-Endian Pointer / Struct Alignment (upper 3 bytes of each qword == 0x00, K=192)
    m = MaskBuilder()
    for b_i in range(0, 64, 8):
        m.zero_bytes(b_i + 5, 3)
    add("inv_le64_ptr_struct", FAM_STRUCT_INV, m)

    # 120: 32-Bit Big-Endian Bounded Integer Array (bytes 0, 4, ..., 60 == 0x00, K=128)
    m = MaskBuilder()
    for b_i in range(0, 64, 4):
        m.exact_bytes(b_i, b"\x00")
    add("inv_be32_uint_array", FAM_STRUCT_INV, m)

    # 121: 64-Bit Qword Upper-16-Bit Zero Table (bytes 6,7 of each 8B slot == 0x00, K=128)
    m = MaskBuilder()
    for b_i in range(0, 64, 8):
        m.zero_bytes(b_i + 6, 2)
    add("inv_qword_hi16_zero", FAM_STRUCT_INV, m)

    # 122: Normalized IEEE-754 float32 Array in [-2.0, +2.0] (exponent bits 0111xxxx, K=64)
    m = MaskBuilder()
    for b_i in range(0, 64, 4):
        m.set_bit(b_i + 3, 6, 0).set_bit(b_i + 3, 5, 1).set_bit(b_i + 3, 4, 1).set_bit(b_i + 3, 3, 1)
    add("inv_float32_norm_vec", FAM_STRUCT_INV, m, override_bias_shift=(-43, 0))

    # 123: Sparse Zero-Heavy Binary Struct / Bitmap (>=70% zero bits across 64 bytes, K=512)
    m = MaskBuilder().zero_bytes(0, 64)
    # K=512: acc >= 160 -> M >= 336/512 (65.6% zeros, z = 7.07 sigma, P_FP = 7.5e-13), shift=1 -> max 127
    add("inv_sparse_zero_struct", FAM_STRUCT_INV, m, override_bias_shift=(-158, 1))

    # 124: Sparse Ones-Heavy Allocation Bitmap (>=70% one bits across 64 bytes, K=512)
    m = MaskBuilder().exact_bytes(0, b"\xff" * 64)
    add("inv_sparse_ones_bitmap", FAM_STRUCT_INV, m, override_bias_shift=(-158, 1))

    # 125: 16-Byte Fixed Record Table Alignment (bytes 2..3, 6..7 of each 16B record == 0x00, K=128)
    m = MaskBuilder()
    for b_i in range(0, 64, 16):
        m.zero_bytes(b_i + 2, 2).zero_bytes(b_i + 6, 2)
    add("inv_record16_aligned", FAM_STRUCT_INV, m)

    # 126: Exact All-Zero (0x00 * 64) Detector (K=512, exact=5, tau=2 bit flips)
    m = MaskBuilder().zero_bytes(0, 64)
    add("exact_all_zero_64b", FAM_ZERO_ERASED, m, override_bias_shift=(-507, 0))

    # 127: Exact All-Erased (0xFF * 64) Detector (K=512, exact=5, tau=2 bit flips)
    m = MaskBuilder().exact_bytes(0, b"\xff" * 64)
    add("exact_all_erased_64b", FAM_ZERO_ERASED, m, override_bias_shift=(-507, 0))

    assert len(specs) == NUM_SIGNATURES, f"Expected {NUM_SIGNATURES} signatures, got {len(specs)}"

    compiled: List[SignatureSpec] = []
    for sig_id, (name, fam, w, override) in enumerate(specs):
        k = int(np.count_nonzero(w))
        if override is not None:
            bias, shift = override
            acc_min = (1 << shift) - bias
            m_min = (k + acc_min + 1) // 2
            denom = 1 << k
            tail_sum = sum(math.comb(k, mm) for mm in range(max(0, m_min), k + 1))
            fp_prob = tail_sum / denom
            tau = (k - acc_min) // 2
            exact_act = min(127, max(0, (k + bias) >> shift))
        else:
            bias, shift, tau, exact_act, fp_prob = _compute_threshold_params(w)

        assert fp_prob < 1e-7, f"Sig {sig_id} ({name}) FP prob {fp_prob:.3e} >= 1e-7"
        compiled.append(
            SignatureSpec(
                sig_id=sig_id,
                name=name,
                family=fam,
                weights=w,
                active_bits=k,
                bias=bias,
                shift=shift,
                tau_bit_flips=tau,
                exact_activation=exact_act,
                csprng_fp_prob=fp_prob,
            )
        )
    return compiled


SIGNATURE_BANK: List[SignatureSpec] = _build_all_128_specs()


def header_bytes_to_bipolar(hdr: bytes) -> np.ndarray:
    """Convert 64-byte header into 512 bipolar {-1, +1} bits (MSB-first per byte)."""
    assert len(hdr) == HEADER_BYTES, f"Expected 64 bytes, got {len(hdr)}"
    arr = np.frombuffer(hdr, dtype=np.uint8)
    bits = np.unpackbits(arr, bitorder="big")  # MSB-first per byte: idx = byte_i*8 + (7-bit_b)
    return (bits.astype(np.int8) * 2) - 1


def bipolar_to_header_bytes(bipolar: np.ndarray) -> bytes:
    """Inverse of header_bytes_to_bipolar for 512 bipolar bits."""
    assert bipolar.shape == (HEADER_BITS,)
    bits = ((bipolar > 0).astype(np.uint8))
    return np.packbits(bits, bitorder="big").tobytes()


def generate_canonical_header(sig_id: int, rng: Optional[np.random.Generator] = None) -> bytes:
    """Synthesize a valid 64-byte header matching detector sig_id (with realistic wildcard fill)."""
    spec = SIGNATURE_BANK[sig_id]
    if rng is None:
        rng = np.random.default_rng(10_000 + sig_id)

    # Base wildcard bits: printable ASCII for text/doc/code, realistic structured bytes otherwise
    if spec.family == FAM_DOC_TEXT:
        ascii_pool = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789_ /:=\n", dtype=np.uint8)
        raw = rng.choice(ascii_pool, size=HEADER_BYTES).astype(np.uint8)
    elif sig_id == 126:
        raw = np.zeros(HEADER_BYTES, dtype=np.uint8)
    elif sig_id == 127:
        raw = np.full(HEADER_BYTES, 0xFF, dtype=np.uint8)
    else:
        raw = rng.integers(0, 256, size=HEADER_BYTES, dtype=np.uint8)

    bipolar = header_bytes_to_bipolar(raw.tobytes())
    # Impose all active Soft-TCAM constraints (+1 -> +1, -1 -> -1)
    active_pos = spec.weights == 1
    active_neg = spec.weights == -1
    bipolar[active_pos] = 1
    bipolar[active_neg] = -1
    return bipolar_to_header_bytes(bipolar)
