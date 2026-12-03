"""Copy-on-Write Flash Translation Layer and dirty-drive NAND simulator.

Models out-of-place NAND page writes, cold-first garbage collection, per-LBA
wrapping allocation epochs, 85%-utilization dirty-drive preconditioning,
shadow-pinned L2P rollback, and supercapacitor power-loss recovery.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES, encode_io_event
from compiler.signatures import HEADER_BYTES, generate_canonical_header

UNMAPPED_PPN = -1
PLP_MAGIC = b"SSDPLP02"
UINT32_MASK = 0xFFFFFFFF
HALF_U32_SPAN = 0x80000000
ERASED_CELL_U8 = 0xFF
ERASED_PAGE_BYTES = b"\xff" * PAGE_BYTES
CARRY_BYTE_LEN = 16
PLP_HEADER_LEN = 40
PLP_MIN_FRAME_LEN = 44
PLP_MAX_FRAME_LEN = 2 * 1024 * 1024
WORM_PAGES_PER_SEC = 1280.0
WORM_LOW_OP_FLOOR = 0.05
GC_PREFER_RECLAIM = 4
GC_AGE_SHIFT = 9

SIG_NTFS_MFT = 0
SIG_MBR = 2
SIG_GPT_HDR = 6
SIG_GPT_PART = 7
SIG_EXT4_SB = 9
SIG_EXT4_EXT = 10
SIG_XFS_SB = 12

SIG_VMDK_SPARSE = 20
SIG_VMDK_DESC = 22
SIG_SQLITE_HDR = 24
SIG_SQLITE_LEAF = 25
SIG_SQLITE_INT = 26
SIG_SQLITE_IDX = 27

SIG_PG_HEAP = 31
SIG_PG_BTREE = 32
SIG_PG_WAL = 33
SIG_ROCKS_DATA = 36
SIG_ROCKS_FOOT = 37

SIG_PDF_DOC = 44
SIG_ZIP_DOCX = 46
SIG_OLE2_DOC = 47
SIG_JSON_OBJ = 53
SIG_JSON_ARR = 54
SIG_CSV_UTF8 = 59
SIG_TSV_TAB = 60

SIG_C_SRC = 62
SIG_PY_SRC = 64
SIG_RUST_SRC = 65
SIG_GO_SRC = 67
SIG_JS_SRC = 69
SIG_SYSLOG = 75

SIG_UNREAL_PAK = 85
SIG_PNG_IMG = 86
SIG_JPEG_IMG = 87
SIG_ELF64_BIN = 97
SIG_PE_MZ_BIN = 98
SIG_ASCII_TEXT = 112

FS_META_SIGS = (
    SIG_NTFS_MFT,
    SIG_MBR,
    SIG_GPT_HDR,
    SIG_GPT_PART,
    SIG_EXT4_SB,
    SIG_EXT4_EXT,
    SIG_XFS_SB,
)
VMDK_VM_SIGS = (SIG_VMDK_SPARSE, SIG_VMDK_DESC, SIG_NTFS_MFT, SIG_SQLITE_HDR, SIG_EXT4_SB)
SQLITE_SIGS = (SIG_SQLITE_HDR, SIG_SQLITE_LEAF, SIG_SQLITE_INT, SIG_SQLITE_IDX)
POSTGRES_SIGS = (SIG_PG_HEAP, SIG_PG_BTREE, SIG_PG_WAL)
ROCKSDB_SIGS = (SIG_ROCKS_DATA, SIG_ROCKS_FOOT)
PDF_SIGS = (SIG_PDF_DOC,)
OFFICE_SIGS = (SIG_ZIP_DOCX, SIG_OLE2_DOC)
SOURCE_SIGS = (SIG_C_SRC, SIG_PY_SRC, SIG_RUST_SRC, SIG_GO_SRC, SIG_JS_SRC)
JSON_CSV_SIGS = (SIG_JSON_OBJ, SIG_JSON_ARR, SIG_CSV_UTF8, SIG_TSV_TAB)
APP_LOG_SIGS = (SIG_SYSLOG,)
STEAM_PAK_SIGS = (SIG_UNREAL_PAK,)
MEDIA_EXEC_SIGS = (SIG_PNG_IMG, SIG_JPEG_IMG, SIG_ELF64_BIN, SIG_PE_MZ_BIN)
SCRATCH_FILL_SIGS = (
    SIG_EXT4_SB,
    SIG_SQLITE_LEAF,
    SIG_JSON_OBJ,
    SIG_SYSLOG,
    SIG_ASCII_TEXT,
)
CHURN_STEP_SIGS = (SIG_SQLITE_LEAF, SIG_JSON_OBJ, SIG_SYSLOG)


def wrap_leq_u32(lhs: int, rhs: int) -> bool:
    """Modular 32-bit epoch comparison: True iff lhs <= rhs in wrapping uint32 space."""
    return ((int(rhs) - int(lhs)) & UINT32_MASK) < HALF_U32_SPAN


@dataclass
class FileExtentRecord:
    """Metadata and cryptographic ground-truth digest for a logical file on the drive."""

    file_id: str
    category: str
    sig_id: int
    start_lba: int
    num_pages: int
    baseline_sha256: str

    @property
    def lbas(self) -> range:
        return range(self.start_lba, self.start_lba + self.num_pages)


@dataclass
class FTLStats:
    """Cumulative storage-physics telemetry counters."""

    host_reads: int = 0
    host_writes: int = 0
    host_trims: int = 0
    host_write_zeroes: int = 0
    host_formats: int = 0
    spoofed_destructive_cmds: int = 0
    throttled_writes: int = 0
    throttle_delay_ms: float = 0.0
    gc_block_erases: int = 0
    gc_page_relocations: int = 0


@dataclass(frozen=True)
class _LayoutCategorySpec:
    category: str
    file_count: int
    pages_per_file: int
    sig_choices: Tuple[int, ...]
    high_entropy: bool
    track_manifest: bool


class CoWFTLDrive:
    """Enterprise Copy-on-Write NVMe SSD FTL & Physical NAND Simulator."""

    _SCALAR_ATTRS = (
        "num_lbas",
        "op_ratio",
        "pages_per_block",
        "num_blocks",
        "num_phys_pages",
        "protected_epoch",
        "current_untrusted_epoch",
        "quiescent_guard_windows",
        "snapshot_active",
        "worm_locked",
        "active_host_block",
        "active_gc_block",
        "io_tick",
        "gc_low_watermark_blocks",
    )

    _ARRAY_ATTRS = (
        "nand_pages",
        "l2p",
        "pre_window_l2p",
        "allocation_epoch",
        "pre_window_epoch",
        "snapshot_epoch",
        "snapshot_l2p",
        "ppn_lba_owner",
        "ppn_written",
        "ppn_live",
        "ppn_pinned",
        "ppn_cold_guard",
        "ppn_stale_tick",
        "block_write_ptr",
        "block_reclaimable_count",
    )

    def __init__(
        self,
        num_lbas: int = 64_000,
        op_ratio: float = 0.25,
        pages_per_block: int = 64,
    ) -> None:
        assert num_lbas > 0 and (num_lbas % pages_per_block) == 0
        self.num_lbas = int(num_lbas)
        self.op_ratio = float(op_ratio)
        self.pages_per_block = int(pages_per_block)

        raw_pages = round(self.num_lbas * (1.0 + self.op_ratio))
        self.num_blocks = (raw_pages + self.pages_per_block - 1) // self.pages_per_block
        self.num_phys_pages = self.num_blocks * self.pages_per_block

        self.nand_pages = np.full(
            (self.num_phys_pages, PAGE_BYTES), ERASED_CELL_U8, dtype=np.uint8
        )
        self.l2p = np.full(self.num_lbas, UNMAPPED_PPN, dtype=np.int32)
        self.pre_window_l2p = np.full(self.num_lbas, UNMAPPED_PPN, dtype=np.int32)
        self.current_window_old_ppns: set[int] = set()

        self.allocation_epoch = np.zeros(self.num_lbas, dtype=np.uint32)
        self.pre_window_epoch = np.zeros(self.num_lbas, dtype=np.uint32)
        self.snapshot_epoch = np.zeros(self.num_lbas, dtype=np.uint32)
        self.protected_epoch: int = 0
        self.current_untrusted_epoch: int = 1

        self.quiescent_guard_windows: int = 16
        self.cold_delta_ring: List[Dict[int, Tuple[int, int]]] = []

        self.snapshot_active: bool = False
        self.worm_locked: bool = False
        self.snapshot_l2p = np.full(self.num_lbas, UNMAPPED_PPN, dtype=np.int32)

        self.ppn_lba_owner = np.full(self.num_phys_pages, UNMAPPED_PPN, dtype=np.int32)
        self.ppn_written = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_live = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_pinned = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_cold_guard = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_stale_tick = np.zeros(self.num_phys_pages, dtype=np.int64)

        self.block_write_ptr = np.zeros(self.num_blocks, dtype=np.int32)
        self.block_reclaimable_count = np.zeros(self.num_blocks, dtype=np.int32)
        self.free_blocks: List[int] = list(range(self.num_blocks - 1, -1, -1))
        self.active_host_block: int = self.free_blocks.pop()
        self.active_gc_block: int = self.free_blocks.pop()

        self.io_tick: int = 1
        self.gc_low_watermark_blocks: int = max(8, self.num_blocks // 50)
        self.files: Dict[str, FileExtentRecord] = {}
        self.stats = FTLStats()

    def clone(self) -> CoWFTLDrive:
        """Fast deep copy of a pre-aged dirty drive (~60ms) for deterministic runs."""
        cloned = CoWFTLDrive.__new__(CoWFTLDrive)
        for attr in self._SCALAR_ATTRS:
            setattr(cloned, attr, getattr(self, attr))
        for attr in self._ARRAY_ATTRS:
            setattr(cloned, attr, getattr(self, attr).copy())

        cloned.current_window_old_ppns = set(self.current_window_old_ppns)
        cloned.cold_delta_ring = [dict(win_map) for win_map in self.cold_delta_ring]
        cloned.free_blocks = list(self.free_blocks)
        cloned.files = {
            fid: FileExtentRecord(
                file_id=rec.file_id,
                category=rec.category,
                sig_id=rec.sig_id,
                start_lba=rec.start_lba,
                num_pages=rec.num_pages,
                baseline_sha256=rec.baseline_sha256,
            )
            for fid, rec in self.files.items()
        }
        cloned.stats = FTLStats()
        return cloned

    @property
    def free_physical_pages(self) -> int:
        """Count of unwritten physical pages + reclaimable unpinned stale pages."""
        unwritten_in_free = len(self.free_blocks) * self.pages_per_block
        rem_host = self.pages_per_block - int(self.block_write_ptr[self.active_host_block])
        rem_gc = self.pages_per_block - int(self.block_write_ptr[self.active_gc_block])
        reclaimable_stale = int(np.sum(self.block_reclaimable_count))
        return unwritten_in_free + rem_host + rem_gc + reclaimable_stale

    @property
    def op_free_fraction_total(self) -> float:
        """Available physical pages as a fraction of total physical NAND capacity."""
        return self.free_physical_pages / float(self.num_phys_pages)

    @property
    def op_headroom_pct(self) -> float:
        """Over-Provisioning Headroom (OPH %) relative to pre-attack physical pool."""
        pinned_or_live = int(np.count_nonzero(self.ppn_pinned))
        if pinned_or_live == 0:
            pinned_or_live = int(np.count_nonzero(self.ppn_live))
        baseline_pool = max(1, self.num_phys_pages - pinned_or_live)
        return min(100.0, 100.0 * self.free_physical_pages / float(baseline_pool))

    def is_lba_cold_protected(self, lba: int, use_live: bool = False) -> bool:
        """True iff `lba` was mapped at window start with epoch <= protected_epoch."""
        if use_live:
            ppn = int(self.l2p[lba])
            epoch_val = int(self.allocation_epoch[lba])
        else:
            ppn = int(self.pre_window_l2p[lba])
            epoch_val = int(self.pre_window_epoch[lba])

        if ppn < 0:
            return False
        return wrap_leq_u32(epoch_val, self.protected_epoch)

    def _sync_reclaim_counts(self) -> None:
        reclaim_mask = (
            self.ppn_written
            & (~self.ppn_live)
            & (~self.ppn_pinned)
            & (~self.ppn_cold_guard)
        )
        reshaped = reclaim_mask.reshape(self.num_blocks, self.pages_per_block)
        self.block_reclaimable_count[:] = np.sum(reshaped, axis=1, dtype=np.int32)

    def _refresh_cold_guard_mask(self) -> None:
        self.ppn_cold_guard.fill(False)
        guarded = [
            orig_ppn
            for win_delta in self.cold_delta_ring
            for orig_ppn, _orig_ep in win_delta.values()
            if orig_ppn >= 0
        ]
        if guarded:
            self.ppn_cold_guard[guarded] = True
        self._sync_reclaim_counts()

    def _sync_pre_window_tables(self) -> None:
        np.copyto(self.pre_window_l2p, self.l2p)
        np.copyto(self.pre_window_epoch, self.allocation_epoch)

    def _rotate_epoch_boundary(
        self, next_epoch: int, stamp_mapped: bool = False
    ) -> None:
        masked = int(next_epoch) & UINT32_MASK
        if stamp_mapped:
            self.allocation_epoch[self.l2p >= 0] = np.uint32(masked)
        self.protected_epoch = masked
        self.current_untrusted_epoch = (masked + 1) & UINT32_MASK
        self._sync_pre_window_tables()
        self.cold_delta_ring.clear()
        self._refresh_cold_guard_mask()

    def seal_protected_epoch(self) -> None:
        """Stamp mapped LBAs into `protected_epoch` and open untrusted epoch."""
        self._rotate_epoch_boundary(self.protected_epoch, stamp_mapped=True)

    def advance_authenticated_checkpoint(self) -> None:
        """Advance `protected_epoch` to `current_untrusted_epoch` modulo 2^32."""
        if self.snapshot_active or self.worm_locked:
            raise RuntimeError(
                "Cannot advance authenticated checkpoint while snapshot/WORM is active!"
            )
        self._rotate_epoch_boundary(self.current_untrusted_epoch)

    def begin_io_window(self) -> None:
        """Record rolling pre-window L2P & epoch state before a 128-event batch."""
        self._sync_pre_window_tables()
        self.current_window_old_ppns.clear()
        if self.snapshot_active:
            return

        self.cold_delta_ring.append({})
        if len(self.cold_delta_ring) <= self.quiescent_guard_windows:
            return

        evicted = self.cold_delta_ring.pop(0)
        if evicted:
            self._refresh_cold_guard_mask()

    def _overlay_cold_delta_ring(self) -> None:
        for win_delta in reversed(self.cold_delta_ring):
            self._apply_single_cold_delta(win_delta)

    def _apply_single_cold_delta(
        self, win_delta: Dict[int, Tuple[int, int]]
    ) -> None:
        for delta_lba, (orig_ppn, orig_ep) in win_delta.items():
            if orig_ppn >= 0 and self.ppn_written[orig_ppn]:
                self.snapshot_l2p[delta_lba] = orig_ppn
                self.snapshot_epoch[delta_lba] = np.uint32(orig_ep & UINT32_MASK)

    def pin_shadow_snapshot(
        self, use_pre_window: bool = True, lock_worm: bool = False
    ) -> None:
        """Pin `snapshot_L2P` & `snapshot_epoch` as `GC_EXEMPT`."""
        if not self.snapshot_active:
            src_l2p = self.pre_window_l2p if use_pre_window else self.l2p
            src_ep = self.pre_window_epoch if use_pre_window else self.allocation_epoch
            np.copyto(self.snapshot_l2p, src_l2p)
            np.copyto(self.snapshot_epoch, src_ep)

            if use_pre_window and self.cold_delta_ring:
                self._overlay_cold_delta_ring()

            self.ppn_pinned.fill(False)
            valid_ppns = self.snapshot_l2p[self.snapshot_l2p >= 0]
            assert bool(np.all(self.ppn_written[valid_ppns])), (
                "CRITICAL FTL INVARIANT VIOLATION: Pinned page was already erased!"
            )
            self.ppn_pinned[valid_ppns] = True
            self._sync_reclaim_counts()
            self.snapshot_active = True

        if lock_worm:
            self.worm_locked = True

    def release_shadow_snapshot(self) -> None:
        """Release `GC_EXEMPT` pins when returning from YELLOW -> GREEN."""
        if self.worm_locked:
            raise RuntimeError(
                "Cannot release hardware WORM-locked RED snapshot without auth rollback!"
            )
        if not self.snapshot_active:
            return

        self.snapshot_active = False
        self.snapshot_l2p.fill(UNMAPPED_PPN)
        self.snapshot_epoch.fill(0)
        self.ppn_pinned.fill(False)
        self._sync_reclaim_counts()

    def release_snapshot_keep_live(self) -> None:
        """Host-confirmed dismissal of a quarantine: adopt the current map, drop the pre-image.

        Added for the in-place-compression false positive: when the operator confirms that
        the suspicious burst was a legitimate job (``zstd --rm``, ``borg restore``, a VM
        snapshot commit), the drive must resume normal I/O and keep what the host wrote
        instead of reverting it. An unconfirmed RED still rolls back.
        """
        if not (self.snapshot_active or self.worm_locked):
            raise RuntimeError("No snapshot/WORM quarantine active to release!")

        self.snapshot_active = False
        self.worm_locked = False
        self.snapshot_l2p.fill(UNMAPPED_PPN)
        self.snapshot_epoch.fill(0)
        self.ppn_pinned.fill(False)
        np.copyto(self.pre_window_l2p, self.l2p)
        np.copyto(self.pre_window_epoch, self.allocation_epoch)
        self.cold_delta_ring.clear()
        self._sync_reclaim_counts()
        self._refresh_cold_guard_mask()

    def _pop_next_host_block(self) -> int:
        if len(self.free_blocks) <= self.gc_low_watermark_blocks:
            self.run_cold_first_gc(max_blocks=4)
        if not self.free_blocks:
            self.run_cold_first_gc(max_blocks=8)
        if not self.free_blocks:
            raise RuntimeError("Physical NAND capacity exhausted (0 free blocks)!")
        return self.free_blocks.pop()

    def _next_ppn_in_block(self, blk_idx: int) -> int:
        offset = int(self.block_write_ptr[blk_idx])
        self.block_write_ptr[blk_idx] = offset + 1
        return blk_idx * self.pages_per_block + offset

    def _alloc_from_active(self, is_gc: bool) -> int:
        blk_idx = self.active_gc_block if is_gc else self.active_host_block
        while self.block_write_ptr[blk_idx] >= self.pages_per_block:
            if is_gc:
                if not self.free_blocks:
                    raise RuntimeError("GC reserve block exhausted!")
                blk_idx = self.free_blocks.pop()
                self.active_gc_block = blk_idx
            else:
                blk_idx = self._pop_next_host_block()
                self.active_host_block = blk_idx
        return self._next_ppn_in_block(blk_idx)

    def _alloc_host_ppn(self) -> int:
        return self._alloc_from_active(is_gc=False)

    def _alloc_gc_ppn(self) -> int:
        return self._alloc_from_active(is_gc=True)

    def _candidate_gc_blocks(
        self, protected_blocks: set[int], min_reclaim: int
    ) -> List[int]:
        is_full = self.block_write_ptr == self.pages_per_block
        cand_mask = is_full & (self.block_reclaimable_count >= min_reclaim)
        return [
            blk
            for blk in np.flatnonzero(cand_mask).tolist()
            if blk not in protected_blocks
        ]

    def _score_gc_block(self, blk_idx: int) -> Tuple[int, int]:
        start_ppn = blk_idx * self.pages_per_block
        end_ppn = start_ppn + self.pages_per_block
        rec_mask = (
            self.ppn_written[start_ppn:end_ppn]
            & (~self.ppn_live[start_ppn:end_ppn])
            & (~self.ppn_pinned[start_ppn:end_ppn])
            & (~self.ppn_cold_guard[start_ppn:end_ppn])
        )
        ticks = self.ppn_stale_tick[start_ppn:end_ppn][rec_mask]
        oldest_tick = int(np.min(ticks)) if ticks.size > 0 else self.io_tick
        rec_cnt = int(self.block_reclaimable_count[blk_idx])
        return (oldest_tick >> GC_AGE_SHIFT, -rec_cnt)

    def _select_gc_victim(self, protected_blocks: set[int]) -> int:
        candidates = self._candidate_gc_blocks(protected_blocks, GC_PREFER_RECLAIM)
        if not candidates:
            candidates = self._candidate_gc_blocks(protected_blocks, 1)
        if not candidates:
            return -1

        best_blk = -1
        best_key = (1 << 62, 0)
        for blk_idx in candidates:
            score_key = self._score_gc_block(blk_idx)
            if score_key < best_key:
                best_key = score_key
                best_blk = blk_idx
        return best_blk

    def _remap_cold_ring_ppn(self, lba: int, old_ppn: int, new_ppn: int) -> None:
        for win_delta in self.cold_delta_ring:
            cur_entry = win_delta.get(lba)
            if cur_entry is not None and cur_entry[0] == old_ppn:
                win_delta[lba] = (new_ppn, cur_entry[1])

    def _relocate_gc_page(self, old_ppn: int) -> bool:
        live = bool(self.ppn_live[old_ppn])
        pinned = bool(self.ppn_pinned[old_ppn])
        cold_guard = bool(self.ppn_cold_guard[old_ppn])
        if not (live or pinned or cold_guard):
            return False

        lba = int(self.ppn_lba_owner[old_ppn])
        assert lba >= 0
        new_ppn = self._alloc_gc_ppn()
        np.copyto(self.nand_pages[new_ppn], self.nand_pages[old_ppn])
        self.ppn_written[new_ppn] = True
        self.ppn_lba_owner[new_ppn] = lba
        self.ppn_live[new_ppn] = live
        self.ppn_pinned[new_ppn] = pinned
        self.ppn_cold_guard[new_ppn] = cold_guard
        self.ppn_stale_tick[new_ppn] = 0

        if live and self.l2p[lba] == old_ppn:
            self.l2p[lba] = new_ppn
        if self.pre_window_l2p[lba] == old_ppn:
            self.pre_window_l2p[lba] = new_ppn
        if pinned and self.snapshot_active and self.snapshot_l2p[lba] == old_ppn:
            self.snapshot_l2p[lba] = new_ppn
        if cold_guard:
            self._remap_cold_ring_ppn(lba, old_ppn, new_ppn)

        self.stats.gc_page_relocations += 1
        return True

    def _erase_victim_block(self, blk_idx: int) -> None:
        start_ppn = blk_idx * self.pages_per_block
        end_ppn = start_ppn + self.pages_per_block
        self.nand_pages[start_ppn:end_ppn, :] = ERASED_CELL_U8
        self.ppn_written[start_ppn:end_ppn] = False
        self.ppn_live[start_ppn:end_ppn] = False
        self.ppn_pinned[start_ppn:end_ppn] = False
        self.ppn_cold_guard[start_ppn:end_ppn] = False
        self.ppn_lba_owner[start_ppn:end_ppn] = UNMAPPED_PPN
        self.ppn_stale_tick[start_ppn:end_ppn] = 0
        self.block_write_ptr[blk_idx] = 0
        self.block_reclaimable_count[blk_idx] = 0
        self.free_blocks.append(blk_idx)
        self.stats.gc_block_erases += 1

    def _reclaim_victim_block(self, victim_blk: int) -> int:
        start_ppn = victim_blk * self.pages_per_block
        end_ppn = start_ppn + self.pages_per_block
        reclaimed = 0
        for old_ppn in range(start_ppn, end_ppn):
            if not self._relocate_gc_page(old_ppn):
                reclaimed += 1
        self._erase_victim_block(victim_blk)
        return reclaimed

    def run_cold_first_gc(self, max_blocks: int = 2) -> int:
        """Reclaim up to `max_blocks` erase blocks using Cold-First victim selection."""
        protected_blocks = {self.active_host_block, self.active_gc_block}
        for win_ppn in self.current_window_old_ppns:
            protected_blocks.add(win_ppn // self.pages_per_block)

        reclaimed_pages = 0
        for _ in range(max_blocks):
            victim_blk = self._select_gc_victim(protected_blocks)
            if victim_blk < 0:
                break
            reclaimed_pages += self._reclaim_victim_block(victim_blk)

        return reclaimed_pages

    def read_lba_bytes(self, lba: int) -> bytes:
        ppn = int(self.l2p[lba])
        if ppn < 0:
            return ERASED_PAGE_BYTES
        return self.nand_pages[ppn].tobytes()

    def _save_cold_origin(self, lba: int, old_ppn: int, track: bool) -> None:
        if old_ppn < 0 or self.snapshot_active or not track:
            return
        old_ep = int(self.allocation_epoch[lba])
        if not wrap_leq_u32(old_ep, self.protected_epoch):
            return

        if not self.cold_delta_ring:
            self.cold_delta_ring.append({})
        cur_map = self.cold_delta_ring[-1]
        if lba not in cur_map:
            cur_map[lba] = (old_ppn, old_ep)
            self.ppn_cold_guard[old_ppn] = True

    def _retire_old_ppn(self, old_ppn: int) -> None:
        if old_ppn < 0:
            return
        self.ppn_live[old_ppn] = False
        self.ppn_stale_tick[old_ppn] = self.io_tick
        self.current_window_old_ppns.add(old_ppn)
        if not (self.ppn_pinned[old_ppn] or self.ppn_cold_guard[old_ppn]):
            blk_idx = old_ppn // self.pages_per_block
            self.block_reclaimable_count[blk_idx] += 1

    def _commit_lba_write(
        self,
        lba: int,
        old_ppn: int,
        old_unmapped: bool,
        page_buf: np.ndarray,
        track: bool,
    ) -> None:
        self._save_cold_origin(lba, old_ppn, track)
        new_ppn = self._alloc_host_ppn()
        self.nand_pages[new_ppn, :] = page_buf
        self.ppn_written[new_ppn] = True
        self.ppn_live[new_ppn] = True
        self.ppn_lba_owner[new_ppn] = lba
        self.ppn_stale_tick[new_ppn] = 0

        self._retire_old_ppn(old_ppn)
        self.l2p[lba] = new_ppn
        if old_unmapped:
            self.allocation_epoch[lba] = np.uint32(
                self.current_untrusted_epoch & UINT32_MASK
            )

    def _should_spoof_worm_write(self, worm_locked: bool) -> bool:
        if not worm_locked:
            return False
        self.stats.throttled_writes += 1
        self.stats.throttle_delay_ms += 1000.0 / WORM_PAGES_PER_SEC
        if self.op_free_fraction_total >= WORM_LOW_OP_FLOOR:
            return False
        self.stats.spoofed_destructive_cmds += 1
        return True

    def _unmap_all_lbas(self, track: bool) -> None:
        for lba_idx in range(self.num_lbas):
            cur_ppn = int(self.l2p[lba_idx])
            if cur_ppn < 0:
                continue
            self._save_cold_origin(lba_idx, cur_ppn, track)
            self._retire_old_ppn(cur_ppn)
            self.l2p[lba_idx] = UNMAPPED_PPN

    def _apply_host_mutation(
        self,
        opcode: NVMeOpcode,
        lba: int,
        old_ppn: int,
        old_unmapped: bool,
        payload_4k: Optional[bytes],
        worm_locked: bool,
        track: bool,
    ) -> None:
        if opcode == NVMeOpcode.WRITE:
            assert payload_4k is not None and len(payload_4k) == PAGE_BYTES
            self.stats.host_writes += 1
            if self._should_spoof_worm_write(worm_locked):
                return
            page_arr = np.frombuffer(payload_4k, dtype=np.uint8)
            self._commit_lba_write(lba, old_ppn, old_unmapped, page_arr, track)
            return

        if opcode == NVMeOpcode.TRIM_DEALLOCATE:
            self.stats.host_trims += 1
            if worm_locked:
                self.stats.spoofed_destructive_cmds += 1
                return
            if old_ppn >= 0:
                self._save_cold_origin(lba, old_ppn, track)
                self._retire_old_ppn(old_ppn)
                self.l2p[lba] = UNMAPPED_PPN
            return

        if opcode == NVMeOpcode.WRITE_ZEROES:
            self.stats.host_write_zeroes += 1
            if worm_locked:
                self.stats.spoofed_destructive_cmds += 1
                return
            zero_buf = np.zeros(PAGE_BYTES, dtype=np.uint8)
            self._commit_lba_write(lba, old_ppn, old_unmapped, zero_buf, track)
            return

        if opcode == NVMeOpcode.FORMAT_SANITIZE:
            self.stats.host_formats += 1
            if worm_locked or self.snapshot_active:
                self.stats.spoofed_destructive_cmds += 1
                return
            self._unmap_all_lbas(track)
            return

        raise ValueError(f"Unsupported opcode {opcode}")

    def execute_host_io(
        self,
        opcode: NVMeOpcode,
        lba: int = 0,
        payload_4k: Optional[bytes] = None,
        worm_locked: bool = False,
        record_telemetry: bool = True,
    ) -> Optional[np.ndarray]:
        """Execute one NVMe command on the CoW FTL and optionally return x_t (1060,)."""
        self.io_tick += 1
        if opcode == NVMeOpcode.IDLE_NOOP:
            return encode_io_event(NVMeOpcode.IDLE_NOOP) if record_telemetry else None

        assert 0 <= lba < self.num_lbas
        old_ppn = int(self.l2p[lba])
        old_unmapped = old_ppn < 0
        old_bytes = None if old_unmapped else self.nand_pages[old_ppn].tobytes()
        is_cold = (not old_unmapped) and self.is_lba_cold_protected(lba)

        x_feat: Optional[np.ndarray] = None
        if record_telemetry:
            x_feat = encode_io_event(
                opcode=opcode,
                lba=lba,
                old_page_4k=old_bytes,
                new_page_4k=payload_4k,
                old_is_unmapped=old_unmapped,
                is_cold_protected=is_cold,
            )

        if opcode == NVMeOpcode.READ:
            self.stats.host_reads += 1
            return x_feat

        self._apply_host_mutation(
            opcode, lba, old_ppn, old_unmapped, payload_4k, worm_locked, record_telemetry
        )
        return x_feat

    def compute_file_sha256(
        self, rec: FileExtentRecord, use_snapshot: bool = False
    ) -> str:
        """Compute exact SHA-256 over all 4KB NAND pages of `rec`."""
        digest = hashlib.sha256()
        table = self.snapshot_l2p if use_snapshot else self.l2p
        for lba in rec.lbas:
            ppn = int(table[lba])
            if ppn < 0:
                digest.update(ERASED_PAGE_BYTES)
            else:
                digest.update(self.nand_pages[ppn].tobytes())
        return digest.hexdigest()

    def authenticated_rollback(self) -> Tuple[int, int, int]:
        """Atomically restore `L2P = snapshot_L2P` and verify file SHA-256 digests."""
        if not self.snapshot_active:
            raise RuntimeError("No active shadow-pinned snapshot_L2P to roll back to!")

        for lba in range(self.num_lbas):
            cur_ppn = int(self.l2p[lba])
            snap_ppn = int(self.snapshot_l2p[lba])
            if cur_ppn == snap_ppn:
                continue
            if cur_ppn >= 0 and not self.ppn_pinned[cur_ppn]:
                self.ppn_live[cur_ppn] = False
                self.ppn_stale_tick[cur_ppn] = self.io_tick
            if snap_ppn >= 0:
                self.ppn_live[snap_ppn] = True

        np.copyto(self.l2p, self.snapshot_l2p)
        np.copyto(self.pre_window_l2p, self.snapshot_l2p)
        np.copyto(self.allocation_epoch, self.snapshot_epoch)
        np.copyto(self.pre_window_epoch, self.snapshot_epoch)
        self.worm_locked = False
        self.snapshot_active = False
        self.ppn_pinned.fill(False)
        self.cold_delta_ring.clear()
        self._refresh_cold_guard_mask()

        verified = 0
        total = len(self.files)
        ubl_bytes = 0
        for rec in self.files.values():
            if self.compute_file_sha256(rec, use_snapshot=False) == rec.baseline_sha256:
                verified += 1
            else:
                ubl_bytes += rec.num_pages * PAGE_BYTES

        return verified, total, ubl_bytes

    def serialize_plp_differential_snapshot(
        self, state_code: int, carry: np.ndarray
    ) -> bytes:
        """Serialize pinned `snapshot_L2P` & `snapshot_epoch` diff into PLP frame."""
        assert self.snapshot_active, "PLP differential flush requires active snapshot_L2P"
        diff_mask = (self.l2p != self.snapshot_l2p) | (
            self.allocation_epoch != self.snapshot_epoch
        )
        diff_lbas = np.flatnonzero(diff_mask)
        num_diff = int(diff_lbas.size)

        carry_bytes = np.asarray(carry, dtype=np.int8).tobytes()
        assert len(carry_bytes) == CARRY_BYTE_LEN

        header = struct.pack(
            "<8sBBHI16sII",
            PLP_MAGIC,
            state_code,
            int(self.worm_locked),
            0,
            num_diff,
            carry_bytes,
            int(self.protected_epoch) & UINT32_MASK,
            int(self.current_untrusted_epoch) & UINT32_MASK,
        )
        if num_diff > 0:
            triples = np.empty((num_diff, 3), dtype=np.int32)
            triples[:, 0] = diff_lbas.astype(np.int32)
            triples[:, 1] = self.snapshot_l2p[diff_lbas]
            triples[:, 2] = self.snapshot_epoch[diff_lbas].view(np.int32)
            body = triples.tobytes()
        else:
            body = b""

        crc = zlib.crc32(header + body) & UINT32_MASK
        return header + body + struct.pack("<I", crc)

    def simulate_power_yank_and_plp_recovery(
        self, plp_blob: bytes
    ) -> Tuple[int, np.ndarray, int, int, int]:
        """Simulate PCIe power loss, rebuild from `plp_blob`, and verify rollback."""
        assert PLP_MIN_FRAME_LEN <= len(plp_blob) < PLP_MAX_FRAME_LEN, (
            f"PLP flush size {len(plp_blob)} exceeded 2 MB supercap budget!"
        )
        expected_crc = struct.unpack("<I", plp_blob[-4:])[0]
        actual_crc = zlib.crc32(plp_blob[:-4]) & UINT32_MASK
        assert expected_crc == actual_crc, "PLP supercap frame CRC32 mismatch!"

        (
            magic,
            state_code,
            worm_flag,
            _reserved,
            num_diff,
            carry_bytes,
            prot_ep,
            untrust_ep,
        ) = struct.unpack("<8sBBHI16sII", plp_blob[:PLP_HEADER_LEN])
        assert magic == PLP_MAGIC
        restored_carry = np.frombuffer(carry_bytes, dtype=np.int8).copy()

        self.snapshot_l2p.fill(UNMAPPED_PPN)
        self.snapshot_epoch.fill(0)
        self.ppn_pinned.fill(False)
        self.snapshot_active = False
        self.worm_locked = False

        self.protected_epoch = int(prot_ep) & UINT32_MASK
        self.current_untrusted_epoch = int(untrust_ep) & UINT32_MASK
        rebuilt_snap = self.l2p.copy()
        rebuilt_epoch = self.allocation_epoch.copy()
        if num_diff > 0:
            diff_bytes = plp_blob[PLP_HEADER_LEN:-4]
            triples = np.frombuffer(diff_bytes, dtype=np.int32).reshape(num_diff, 3)
            rebuilt_snap[triples[:, 0]] = triples[:, 1]
            rebuilt_epoch[triples[:, 0]] = triples[:, 2].astype(np.uint32)

        np.copyto(self.snapshot_l2p, rebuilt_snap)
        np.copyto(self.snapshot_epoch, rebuilt_epoch)
        valid_ppns = self.snapshot_l2p[self.snapshot_l2p >= 0]
        assert bool(np.all(self.ppn_written[valid_ppns])), (
            "Pinned NAND page missing after PLP reboot!"
        )
        self.ppn_pinned[valid_ppns] = True
        self.snapshot_active = True
        self.worm_locked = bool(worm_flag)
        self._sync_reclaim_counts()

        verified, total, ubl = self.authenticated_rollback()
        return int(state_code), restored_carry, verified, total, ubl


def make_structured_page_bytes(
    sig_id: int,
    rng: np.random.Generator,
    high_entropy_body: bool = False,
) -> bytes:
    """Construct a byte-accurate 4KB page with Layer-1 header `sig_id`."""
    hdr = generate_canonical_header(sig_id, rng=rng)
    body_len = PAGE_BYTES - HEADER_BYTES
    if high_entropy_body:
        tail = rng.integers(0, 256, size=body_len, dtype=np.uint8).tobytes()
        return hdr + tail

    vocab = (
        b"SELECT id, account, balance, updated_at FROM ledger_accounts "
        b"WHERE active = 1;\n"
        b"\x00\x00\x00\x01\x00\x00\x04\x00\x00\x00\x00\x20"
        b"RECORD_CELL_PAYLOAD_ALPHA_BETA_0042\x00\x00\x00\x00"
    )
    reps = body_len // len(vocab) + 2
    buf = bytearray((vocab * reps)[:body_len])
    offsets = rng.integers(0, len(buf), size=48)
    vals = rng.integers(32, 126, size=48, dtype=np.uint8)
    for off, val in zip(offsets, vals, strict=True):
        buf[int(off)] = int(val)
    return hdr + bytes(buf)


def _build_layout_plan(scale: float) -> Tuple[_LayoutCategorySpec, ...]:
    def scaled(base_count: int) -> int:
        return max(1, round(base_count * scale))

    return (
        _LayoutCategorySpec("fs_meta", scaled(32), 8, FS_META_SIGS, False, True),
        _LayoutCategorySpec("vmdk_vm", scaled(24), 32, VMDK_VM_SIGS, False, True),
        _LayoutCategorySpec("sqlite_db", scaled(120), 32, SQLITE_SIGS, False, True),
        _LayoutCategorySpec("postgres_db", scaled(160), 32, POSTGRES_SIGS, False, True),
        _LayoutCategorySpec("rocksdb_sst", scaled(96), 32, ROCKSDB_SIGS, True, False),
        _LayoutCategorySpec("pdf_docs", scaled(250), 16, PDF_SIGS, False, True),
        _LayoutCategorySpec("office_docs", scaled(200), 16, OFFICE_SIGS, False, True),
        _LayoutCategorySpec("source_code", scaled(300), 12, SOURCE_SIGS, False, True),
        _LayoutCategorySpec("json_csv", scaled(200), 12, JSON_CSV_SIGS, False, True),
        _LayoutCategorySpec("app_logs", scaled(80), 16, APP_LOG_SIGS, False, False),
        _LayoutCategorySpec("steam_pak", scaled(64), 64, STEAM_PAK_SIGS, True, True),
        _LayoutCategorySpec("media_exec", scaled(150), 32, MEDIA_EXEC_SIGS, True, True),
    )


def _select_extent_page_sig(
    category: str,
    sig_choices: Sequence[int],
    primary_sig: int,
    file_idx: int,
    page_off: int,
) -> int:
    if category == "sqlite_db":
        if page_off == 0:
            return SIG_SQLITE_HDR
        rem = (file_idx + page_off) % (len(sig_choices) - 1)
        return int(sig_choices[1 + rem])

    if category == "vmdk_vm":
        if page_off == 0:
            return SIG_VMDK_SPARSE
        if page_off == 1:
            return SIG_VMDK_DESC
        return int(sig_choices[2 + (page_off % 3)])

    return primary_sig


def _write_category_extents(
    drive: CoWFTLDrive,
    spec: _LayoutCategorySpec,
    cursor_lba: int,
    target_used_lbas: int,
    rng: np.random.Generator,
    template_cache: Dict[Tuple[int, bool, int], bytes],
) -> int:
    for file_idx in range(spec.file_count):
        if cursor_lba + spec.pages_per_file > target_used_lbas:
            break
        start_lba = cursor_lba
        primary_sig = int(spec.sig_choices[file_idx % len(spec.sig_choices)])

        for page_off in range(spec.pages_per_file):
            page_sig = _select_extent_page_sig(
                spec.category, spec.sig_choices, primary_sig, file_idx, page_off
            )
            cache_key = (page_sig, spec.high_entropy, (file_idx * 7 + page_off) % 32)
            if cache_key not in template_cache:
                template_cache[cache_key] = make_structured_page_bytes(
                    page_sig, rng, high_entropy_body=spec.high_entropy
                )
            drive.execute_host_io(
                NVMeOpcode.WRITE,
                lba=start_lba + page_off,
                payload_4k=template_cache[cache_key],
                record_telemetry=False,
            )

        cursor_lba += spec.pages_per_file
        if not spec.track_manifest:
            continue

        file_id = f"{spec.category}_{file_idx:04d}"
        rec = FileExtentRecord(
            file_id=file_id,
            category=spec.category,
            sig_id=primary_sig,
            start_lba=start_lba,
            num_pages=spec.pages_per_file,
            baseline_sha256="",
        )
        rec.baseline_sha256 = drive.compute_file_sha256(rec)
        drive.files[file_id] = rec

    return cursor_lba


def precondition_dirty_drive(
    num_lbas: int = 64_000,
    op_ratio: float = 0.25,
    pages_per_block: int = 64,
    seed: int = 2026_0850,
) -> CoWFTLDrive:
    """Pre-age drive to 85.0% logical utilization + realistic untrimmed churn."""
    rng = np.random.default_rng(seed)
    drive = CoWFTLDrive(
        num_lbas=num_lbas, op_ratio=op_ratio, pages_per_block=pages_per_block
    )
    target_used_lbas = round(0.85 * num_lbas)
    scale = num_lbas / 64_000.0
    template_cache: Dict[Tuple[int, bool, int], bytes] = {}

    def fetch_template(sig_id: int, high_ent: bool, var_idx: int) -> bytes:
        cache_key = (sig_id, high_ent, var_idx % 32)
        if cache_key not in template_cache:
            template_cache[cache_key] = make_structured_page_bytes(
                sig_id, rng, high_entropy_body=high_ent
            )
        return template_cache[cache_key]

    cursor_lba = 0
    for spec in _build_layout_plan(scale):
        cursor_lba = _write_category_extents(
            drive, spec, cursor_lba, target_used_lbas, rng, template_cache
        )

    scratch_start = cursor_lba
    while cursor_lba < target_used_lbas:
        sig_id = int(rng.choice(SCRATCH_FILL_SIGS))
        page_buf = fetch_template(sig_id, False, cursor_lba)
        drive.execute_host_io(
            NVMeOpcode.WRITE,
            lba=cursor_lba,
            payload_4k=page_buf,
            record_telemetry=False,
        )
        cursor_lba += 1
    scratch_end = cursor_lba

    churn_count = max(512, round(24_200 * scale))
    if scratch_end > scratch_start:
        churn_lbas = rng.integers(scratch_start, scratch_end, size=churn_count)
        for step_idx, churn_lba in enumerate(churn_lbas):
            sig_id = int(rng.choice(CHURN_STEP_SIGS))
            page_buf = fetch_template(sig_id, False, step_idx)
            drive.execute_host_io(
                NVMeOpcode.WRITE,
                lba=int(churn_lba),
                payload_4k=page_buf,
                record_telemetry=False,
            )
            if (step_idx % 128) == 0:
                drive.begin_io_window()

    drive.seal_protected_epoch()
    drive.begin_io_window()
    drive.stats = FTLStats()
    return drive
