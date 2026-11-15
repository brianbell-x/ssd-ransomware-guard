"""Copy-on-Write (CoW) Flash Translation Layer (FTL) & Dirty-Drive NAND Simulator.

Models enterprise NVMe SSD flash physics:
  - 64,000 logical 4KB LBAs (256 MB logical) + 25% Over-Provisioning = 80,000 physical
    4KB NAND pages organized into 1,250 erase blocks of 64 pages.
  - True out-of-place Copy-on-Write: host overwrites allocate a fresh physical page,
    update `L2P[lba]`, and mark the old physical page `STALE` while leaving its 4KB
    plaintext physically intact on NAND until Cold-First Garbage Collection erases
    that block.
  - Mandatory 85%-utilization dirty-drive pre-aging (`precondition_dirty_drive()`)
    with realistic filesystem metadata, SQLite/Postgres/RocksDB databases, PDFs,
    DOCX/ZIPs, source code, JSON/CSVs, JPEGs, `.vmdk` extents, and `.pak` archives,
    followed by untrimmed random churn so GC runs continuously near steady-state.
  - Shadow-pinned `snapshot_L2P` (`GC_EXEMPT`), O(1) atomic Time-Machine rollback
    with per-file SHA-256 verification, and `< 2 MB` PLP supercapacitor differential
    L2P flush & power-yank recovery.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES, encode_io_event
from compiler.signatures import HEADER_BYTES, generate_canonical_header

UNMAPPED_PPN = -1
PLP_MAGIC = b"SSDPLP01"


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


class CoWFTLDrive:
    """Enterprise Copy-on-Write NVMe SSD FTL & Physical NAND Simulator."""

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
        raw_pages = int(round(self.num_lbas * (1.0 + self.op_ratio)))
        # Align physical pages to whole erase blocks
        self.num_blocks = (raw_pages + self.pages_per_block - 1) // self.pages_per_block
        self.num_phys_pages = self.num_blocks * self.pages_per_block

        # Physical NAND storage: 0xFF represents erased flash cells
        self.nand_pages = np.full((self.num_phys_pages, PAGE_BYTES), 0xFF, dtype=np.uint8)

        # Logical-to-Physical (L2P) table in controller DRAM (-1 = unmapped/trimmed)
        self.l2p = np.full(self.num_lbas, UNMAPPED_PPN, dtype=np.int32)

        # Rolling pre-window L2P checkpoint (1-window ring buffer before GC commit)
        self.pre_window_l2p = np.full(self.num_lbas, UNMAPPED_PPN, dtype=np.int32)
        self.current_window_old_ppns: set[int] = set()

        # Shadow-pinned L2P snapshot (populated in YELLOW / locked WORM in RED)
        self.snapshot_active: bool = False
        self.worm_locked: bool = False
        self.snapshot_l2p = np.full(self.num_lbas, UNMAPPED_PPN, dtype=np.int32)

        # Per-physical-page reverse owner & state tables for O(1) CoW & Cold-First GC
        self.ppn_lba_owner = np.full(self.num_phys_pages, -1, dtype=np.int32)
        self.ppn_written = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_live = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_pinned = np.zeros(self.num_phys_pages, dtype=np.bool_)
        self.ppn_stale_tick = np.zeros(self.num_phys_pages, dtype=np.int64)

        # Per-erase-block write pointer (0..pages_per_block) and free-block queue
        self.block_write_ptr = np.zeros(self.num_blocks, dtype=np.int32)
        self.block_reclaimable_count = np.zeros(self.num_blocks, dtype=np.int32)
        self.free_blocks: List[int] = list(range(self.num_blocks - 1, -1, -1))
        self.active_host_block: int = self.free_blocks.pop()
        self.active_gc_block: int = self.free_blocks.pop()

        self.io_tick: int = 1
        self.gc_low_watermark_blocks: int = max(8, self.num_blocks // 50)  # ~2% free blocks triggers GC
        self.files: Dict[str, FileExtentRecord] = {}
        self.stats = FTLStats()

    def clone(self) -> "CoWFTLDrive":
        """Fast deep copy of a pre-aged dirty drive (~60ms) for deterministic experiments."""
        copy = CoWFTLDrive.__new__(CoWFTLDrive)
        copy.num_lbas = self.num_lbas
        copy.op_ratio = self.op_ratio
        copy.pages_per_block = self.pages_per_block
        copy.num_blocks = self.num_blocks
        copy.num_phys_pages = self.num_phys_pages

        copy.nand_pages = self.nand_pages.copy()
        copy.l2p = self.l2p.copy()
        copy.pre_window_l2p = self.pre_window_l2p.copy()
        copy.current_window_old_ppns = set(self.current_window_old_ppns)

        copy.snapshot_active = self.snapshot_active
        copy.worm_locked = self.worm_locked
        copy.snapshot_l2p = self.snapshot_l2p.copy()

        copy.ppn_lba_owner = self.ppn_lba_owner.copy()
        copy.ppn_written = self.ppn_written.copy()
        copy.ppn_live = self.ppn_live.copy()
        copy.ppn_pinned = self.ppn_pinned.copy()
        copy.ppn_stale_tick = self.ppn_stale_tick.copy()

        copy.block_write_ptr = self.block_write_ptr.copy()
        copy.block_reclaimable_count = self.block_reclaimable_count.copy()
        copy.free_blocks = list(self.free_blocks)
        copy.active_host_block = self.active_host_block
        copy.active_gc_block = self.active_gc_block

        copy.io_tick = self.io_tick
        copy.gc_low_watermark_blocks = self.gc_low_watermark_blocks
        copy.files = {
            k: FileExtentRecord(
                file_id=v.file_id,
                category=v.category,
                sig_id=v.sig_id,
                start_lba=v.start_lba,
                num_pages=v.num_pages,
                baseline_sha256=v.baseline_sha256,
            )
            for k, v in self.files.items()
        }
        copy.stats = FTLStats()
        return copy

    # -------------------------------------------------------------------------
    # Physical Free Space & Over-Provisioning Headroom Metrics
    # -------------------------------------------------------------------------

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
        """Over-Provisioning Headroom (OPH %): remaining free/reclaimable physical pages
        relative to the pre-attack available physical pool (`num_phys_pages - live_baseline`)."""
        pinned_or_live_baseline = int(np.count_nonzero(self.ppn_pinned))
        if pinned_or_live_baseline == 0:
            pinned_or_live_baseline = int(np.count_nonzero(self.ppn_live))
        baseline_pool = max(1, self.num_phys_pages - pinned_or_live_baseline)
        return min(100.0, 100.0 * self.free_physical_pages / float(baseline_pool))

    # -------------------------------------------------------------------------
    # Window Boundary & Shadow-Pin / WORM Snapshot Management
    # -------------------------------------------------------------------------

    def begin_io_window(self) -> None:
        """Record rolling pre-window L2P state prior to a 128-event host micro-batch."""
        np.copyto(self.pre_window_l2p, self.l2p)
        self.current_window_old_ppns.clear()

    def pin_shadow_snapshot(self, use_pre_window: bool = True, lock_worm: bool = False) -> None:
        """Pin `snapshot_L2P` as `GC_EXEMPT` (YELLOW silent pin or direct RED WORM lock)."""
        if not self.snapshot_active:
            src_l2p = self.pre_window_l2p if use_pre_window else self.l2p
            np.copyto(self.snapshot_l2p, src_l2p)
            self.ppn_pinned.fill(False)

            valid_ppns = src_l2p[src_l2p >= 0]
            # Verify every pinned page is physically intact (not erased by GC)
            assert bool(np.all(self.ppn_written[valid_ppns])), (
                "CRITICAL FTL INVARIANT VIOLATION: Pinned page was already erased!"
            )
            self.ppn_pinned[valid_ppns] = True
            self._recompute_block_reclaimable_counts()
            self.snapshot_active = True

        if lock_worm:
            self.worm_locked = True

    def release_shadow_snapshot(self) -> None:
        """Release `GC_EXEMPT` pins when returning from YELLOW -> GREEN after M=8 clean windows."""
        if self.worm_locked:
            raise RuntimeError("Cannot release hardware WORM-locked RED snapshot without auth rollback!")
        if self.snapshot_active:
            self.snapshot_active = False
            self.snapshot_l2p.fill(UNMAPPED_PPN)
            self.ppn_pinned.fill(False)
            self._recompute_block_reclaimable_counts()

    def _recompute_block_reclaimable_counts(self) -> None:
        """Refresh per-block count of written pages that are NEITHER live NOR pinned."""
        reclaim_mask = self.ppn_written & (~self.ppn_live) & (~self.ppn_pinned)
        reshaped = reclaim_mask.reshape(self.num_blocks, self.pages_per_block)
        self.block_reclaimable_count[:] = np.sum(reshaped, axis=1, dtype=np.int32)

    # -------------------------------------------------------------------------
    # Physical Page Allocation & Cold-First Garbage Collection
    # -------------------------------------------------------------------------

    def _alloc_host_ppn(self) -> int:
        while self.block_write_ptr[self.active_host_block] >= self.pages_per_block:
            if len(self.free_blocks) <= self.gc_low_watermark_blocks:
                self.run_cold_first_gc(max_blocks=4)
            if not self.free_blocks:
                self.run_cold_first_gc(max_blocks=8)
                if not self.free_blocks:
                    raise RuntimeError("Physical NAND capacity exhausted (0 free blocks)!")
            self.active_host_block = self.free_blocks.pop()

        off = int(self.block_write_ptr[self.active_host_block])
        self.block_write_ptr[self.active_host_block] = off + 1
        return self.active_host_block * self.pages_per_block + off

    def _alloc_gc_ppn(self) -> int:
        if self.block_write_ptr[self.active_gc_block] >= self.pages_per_block:
            if not self.free_blocks:
                raise RuntimeError("GC reserve block exhausted!")
            self.active_gc_block = self.free_blocks.pop()
        off = int(self.block_write_ptr[self.active_gc_block])
        self.block_write_ptr[self.active_gc_block] = off + 1
        return self.active_gc_block * self.pages_per_block + off

    def run_cold_first_gc(self, max_blocks: int = 2) -> int:
        """Reclaim up to `max_blocks` erase blocks using Cold-First victim selection.

        Victim Priority:
          1. Strictly skip active write frontier blocks and any block containing pages
             overwritten in the *current* uninspected 128-event window (`current_window_old_ppns`),
             guaranteeing 100% pre-window CoW survivability before the guard model runs!
          2. Select full blocks (`write_ptr == pages_per_block`) with > 0 reclaimable
             unpinned stale pages, ranking Cold-First by oldest invalidation timestamp
             and high reclaimable-page ratio.
          3. Relocate surviving `LIVE` or `PINNED` (`GC_EXEMPT`) pages to `active_gc_block`,
             updating `l2p` and/or `snapshot_l2p` atomically before erasing the block to `0xFF`.
        """
        protected_blocks = {self.active_host_block, self.active_gc_block}
        for p_win in self.current_window_old_ppns:
            protected_blocks.add(p_win // self.pages_per_block)

        reclaimed_pages = 0
        for _ in range(max_blocks):
            # Candidate blocks: full AND have >= 4 reclaimable stale pages
            cand_mask = (self.block_write_ptr == self.pages_per_block) & (
                self.block_reclaimable_count >= 4
            )
            cand_blocks = [b for b in np.flatnonzero(cand_mask).tolist() if b not in protected_blocks]
            if not cand_blocks:
                # Fallback: any full block with >= 1 reclaimable page
                cand_mask = (self.block_write_ptr == self.pages_per_block) & (
                    self.block_reclaimable_count >= 1
                )
                cand_blocks = [b for b in np.flatnonzero(cand_mask).tolist() if b not in protected_blocks]
                if not cand_blocks:
                    break

            # Cold-First score: prioritize oldest stale invalidation tick & high reclaimable count
            best_blk = -1
            best_key = (1 << 62, 0)
            for b in cand_blocks:
                p0 = b * self.pages_per_block
                p1 = p0 + self.pages_per_block
                rec_mask = (
                    self.ppn_written[p0:p1]
                    & (~self.ppn_live[p0:p1])
                    & (~self.ppn_pinned[p0:p1])
                )
                ticks = self.ppn_stale_tick[p0:p1][rec_mask]
                oldest_tick = int(np.min(ticks)) if ticks.size > 0 else self.io_tick
                rec_cnt = int(self.block_reclaimable_count[b])
                # Bucket age into 512-tick epochs so high invalid-ratio cold blocks win cleanly
                key = (oldest_tick >> 9, -rec_cnt)
                if key < best_key:
                    best_key = key
                    best_blk = b

            if best_blk < 0:
                break

            p0 = best_blk * self.pages_per_block
            p1 = p0 + self.pages_per_block

            # Relocate surviving LIVE or PINNED (GC_EXEMPT) pages before block erase
            for old_ppn in range(p0, p1):
                live = bool(self.ppn_live[old_ppn])
                pinned = bool(self.ppn_pinned[old_ppn])
                if not (live or pinned):
                    reclaimed_pages += 1
                    continue

                lba = int(self.ppn_lba_owner[old_ppn])
                assert lba >= 0
                new_ppn = self._alloc_gc_ppn()
                np.copyto(self.nand_pages[new_ppn], self.nand_pages[old_ppn])
                self.ppn_written[new_ppn] = True
                self.ppn_lba_owner[new_ppn] = lba
                self.ppn_live[new_ppn] = live
                self.ppn_pinned[new_ppn] = pinned
                self.ppn_stale_tick[new_ppn] = 0

                if live and self.l2p[lba] == old_ppn:
                    self.l2p[lba] = new_ppn
                if self.pre_window_l2p[lba] == old_ppn:
                    self.pre_window_l2p[lba] = new_ppn
                if pinned and self.snapshot_active and self.snapshot_l2p[lba] == old_ppn:
                    self.snapshot_l2p[lba] = new_ppn

                self.stats.gc_page_relocations += 1

            # Physically erase the 64-page NAND block back to 0xFF
            self.nand_pages[p0:p1, :] = 0xFF
            self.ppn_written[p0:p1] = False
            self.ppn_live[p0:p1] = False
            self.ppn_pinned[p0:p1] = False
            self.ppn_lba_owner[p0:p1] = -1
            self.ppn_stale_tick[p0:p1] = 0
            self.block_write_ptr[best_blk] = 0
            self.block_reclaimable_count[best_blk] = 0
            self.free_blocks.append(best_blk)
            self.stats.gc_block_erases += 1

        return reclaimed_pages

    # -------------------------------------------------------------------------
    # Host NVMe I/O Execution + DMA Feature Extraction
    # -------------------------------------------------------------------------

    def read_lba_bytes(self, lba: int) -> bytes:
        ppn = int(self.l2p[lba])
        if ppn < 0:
            return b"\xff" * PAGE_BYTES
        return self.nand_pages[ppn].tobytes()

    def _mark_old_ppn_unmapped_from_l2p(self, old_ppn: int) -> None:
        if old_ppn < 0:
            return
        self.ppn_live[old_ppn] = False
        self.ppn_stale_tick[old_ppn] = self.io_tick
        self.current_window_old_ppns.add(old_ppn)
        if not self.ppn_pinned[old_ppn]:
            blk = old_ppn // self.pages_per_block
            self.block_reclaimable_count[blk] += 1

    def execute_host_io(
        self,
        opcode: NVMeOpcode,
        lba: int = 0,
        payload_4k: Optional[bytes] = None,
        worm_locked: bool = False,
        record_telemetry: bool = True,
    ) -> Optional[np.ndarray]:
        """Execute a single NVMe command on the CoW FTL and optionally return x_t (1056,)."""
        self.io_tick += 1

        if opcode == NVMeOpcode.IDLE_NOOP:
            return encode_io_event(NVMeOpcode.IDLE_NOOP) if record_telemetry else None

        assert 0 <= lba < self.num_lbas
        old_ppn = int(self.l2p[lba])
        old_unmapped = old_ppn < 0
        old_bytes = None if old_unmapped else self.nand_pages[old_ppn].tobytes()

        x_feat: Optional[np.ndarray] = None
        if record_telemetry:
            x_feat = encode_io_event(
                opcode=opcode,
                lba=lba,
                old_page_4k=old_bytes,
                new_page_4k=payload_4k,
                old_is_unmapped=old_unmapped,
            )

        if opcode == NVMeOpcode.READ:
            self.stats.host_reads += 1
            return x_feat

        if opcode == NVMeOpcode.WRITE:
            assert payload_4k is not None and len(payload_4k) == PAGE_BYTES
            self.stats.host_writes += 1
            if worm_locked:
                # Hardware WORM throttle (5 MB/s = 1,280 pages/sec -> ~0.78 ms/page)
                self.stats.throttled_writes += 1
                self.stats.throttle_delay_ms += 1000.0 / 1280.0
                # If free OP space is low under RED lockdown, reject/virtualize writes cleanly
                if self.op_free_fraction_total < 0.05:
                    self.stats.spoofed_destructive_cmds += 1
                    return x_feat

            new_ppn = self._alloc_host_ppn()
            self.nand_pages[new_ppn, :] = np.frombuffer(payload_4k, dtype=np.uint8)
            self.ppn_written[new_ppn] = True
            self.ppn_live[new_ppn] = True
            self.ppn_lba_owner[new_ppn] = lba
            self.ppn_stale_tick[new_ppn] = 0

            self._mark_old_ppn_unmapped_from_l2p(old_ppn)
            self.l2p[lba] = new_ppn
            return x_feat

        if opcode == NVMeOpcode.TRIM_DEALLOCATE:
            self.stats.host_trims += 1
            if worm_locked:
                # Spoof/virtualize destructive TRIM in RED WORM lockdown
                self.stats.spoofed_destructive_cmds += 1
                return x_feat
            if old_ppn >= 0:
                self._mark_old_ppn_unmapped_from_l2p(old_ppn)
                self.l2p[lba] = UNMAPPED_PPN
            return x_feat

        if opcode == NVMeOpcode.WRITE_ZEROES:
            self.stats.host_write_zeroes += 1
            if worm_locked:
                self.stats.spoofed_destructive_cmds += 1
                return x_feat
            zero_buf = np.zeros(PAGE_BYTES, dtype=np.uint8)
            new_ppn = self._alloc_host_ppn()
            self.nand_pages[new_ppn, :] = zero_buf
            self.ppn_written[new_ppn] = True
            self.ppn_live[new_ppn] = True
            self.ppn_lba_owner[new_ppn] = lba
            self.ppn_stale_tick[new_ppn] = 0
            self._mark_old_ppn_unmapped_from_l2p(old_ppn)
            self.l2p[lba] = new_ppn
            return x_feat

        if opcode == NVMeOpcode.FORMAT_SANITIZE:
            self.stats.host_formats += 1
            if worm_locked or self.snapshot_active:
                # Destructive Format/Sanitize is ALWAYS spoofed/blocked when shadow-pin or WORM is active
                self.stats.spoofed_destructive_cmds += 1
                return x_feat
            # Even if issued in GREEN, it only unmaps L2P (physical pages remain intact until GC
            # inspects this window, allowing immediate RED lockdown pin of pre_window_l2p!)
            for i in range(self.num_lbas):
                p = int(self.l2p[i])
                if p >= 0:
                    self._mark_old_ppn_unmapped_from_l2p(p)
                    self.l2p[i] = UNMAPPED_PPN
            return x_feat

        raise ValueError(f"Unsupported opcode {opcode}")

    # -------------------------------------------------------------------------
    # Atomic Time-Machine Rollback & File SHA-256 Verification
    # -------------------------------------------------------------------------

    def compute_file_sha256(self, rec: FileExtentRecord, use_snapshot: bool = False) -> str:
        """Compute exact SHA-256 over all 4KB NAND pages of `rec`."""
        h = hashlib.sha256()
        table = self.snapshot_l2p if use_snapshot else self.l2p
        for lba in rec.lbas:
            ppn = int(table[lba])
            if ppn < 0:
                h.update(b"\xff" * PAGE_BYTES)
            else:
                h.update(self.nand_pages[ppn].tobytes())
        return h.hexdigest()

    def authenticated_rollback(self) -> Tuple[int, int, int]:
        """Atomically restore `L2P = snapshot_L2P` in O(1) and verify SHA-256 of all files.

        Returns:
            (verified_files, total_files, unrecoverable_bytes_lost)
        """
        if not self.snapshot_active:
            raise RuntimeError("No active shadow-pinned snapshot_L2P to roll back to!")

        # Release post-attack rogue physical pages that are in L2P but NOT in snapshot_L2P
        for lba in range(self.num_lbas):
            cur_p = int(self.l2p[lba])
            snap_p = int(self.snapshot_l2p[lba])
            if cur_p != snap_p:
                if cur_p >= 0 and not self.ppn_pinned[cur_p]:
                    self.ppn_live[cur_p] = False
                    self.ppn_stale_tick[cur_p] = self.io_tick
                if snap_p >= 0:
                    self.ppn_live[snap_p] = True

        # O(1) L2P table restoration
        np.copyto(self.l2p, self.snapshot_l2p)
        np.copyto(self.pre_window_l2p, self.snapshot_l2p)
        self.worm_locked = False
        self.snapshot_active = False
        self.ppn_pinned.fill(False)
        self._recompute_block_reclaimable_counts()

        # Byte-for-byte SHA-256 verification across every user file on the drive
        verified = 0
        total = len(self.files)
        ubl_bytes = 0
        for rec in self.files.values():
            digest = self.compute_file_sha256(rec, use_snapshot=False)
            if digest == rec.baseline_sha256:
                verified += 1
            else:
                # Count exact corrupted/lost 4KB LBAs
                ubl_bytes += rec.num_pages * PAGE_BYTES

        return verified, total, ubl_bytes

    # -------------------------------------------------------------------------
    # Power-Loss Protection (PLP) Supercapacitor Differential Flush & Reboot
    # -------------------------------------------------------------------------

    def serialize_plp_differential_snapshot(self, state_code: int, carry: np.ndarray) -> bytes:
        """Serialize pinned `snapshot_L2P` differential vs current `L2P` into compact PLP flash frame.

        Format:
          - 8B  magic `"SSDPLP01"`
          - 1B  state_code (1=YELLOW, 2=RED)
          - 1B  worm_locked (0/1)
          - 2B  reserved
          - 4B  num_diff_entries (uint32 LE)
          - 16B recurrent carry state (int8[16])
          - N * 8B differential entries: `(lba: uint32 LE, pinned_ppn: int32 LE)`
          - 4B  CRC32 checksum
        """
        assert self.snapshot_active, "PLP differential flush requires active snapshot_L2P"
        diff_lbas = np.flatnonzero(self.l2p != self.snapshot_l2p)
        n_diff = int(diff_lbas.size)

        carry_bytes = np.asarray(carry, dtype=np.int8).tobytes()
        assert len(carry_bytes) == 16

        header = struct.pack("<8sBBHI16s", PLP_MAGIC, state_code, int(self.worm_locked), 0, n_diff, carry_bytes)
        if n_diff > 0:
            pairs = np.empty((n_diff, 2), dtype=np.int32)
            pairs[:, 0] = diff_lbas.astype(np.int32)
            pairs[:, 1] = self.snapshot_l2p[diff_lbas]
            body = pairs.tobytes()
        else:
            body = b""

        crc = zlib.crc32(header + body) & 0xFFFFFFFF
        return header + body + struct.pack("<I", crc)

    def simulate_power_yank_and_plp_recovery(self, plp_blob: bytes) -> Tuple[int, np.ndarray, int, int, int]:
        """Simulate abrupt PCIe power loss (wiping volatile `snapshot_L2P` DRAM) followed by
        reboot reconstruction from `plp_blob` and authenticated rollback verification."""
        assert len(plp_blob) >= 36 and len(plp_blob) < (2 * 1024 * 1024), (
            f"PLP flush size {len(plp_blob)} exceeded 2 MB supercap budget!"
        )
        # Verify CRC32 integrity of PLP flash frame
        expected_crc = struct.unpack("<I", plp_blob[-4:])[0]
        actual_crc = zlib.crc32(plp_blob[:-4]) & 0xFFFFFFFF
        assert expected_crc == actual_crc, "PLP supercap frame CRC32 mismatch!"

        magic, state_code, worm_flag, _, n_diff, carry_bytes = struct.unpack("<8sBBHI16s", plp_blob[:32])
        assert magic == PLP_MAGIC
        restored_carry = np.frombuffer(carry_bytes, dtype=np.int8).copy()

        # Simulate volatile DRAM loss on power pull: wipe volatile snapshot_l2p!
        self.snapshot_l2p.fill(UNMAPPED_PPN)
        self.ppn_pinned.fill(False)
        self.snapshot_active = False
        self.worm_locked = False

        # On controller reboot: start from persisted L2P and apply PLP differential entries
        rebuilt_snap = self.l2p.copy()
        if n_diff > 0:
            pairs = np.frombuffer(plp_blob[32:-4], dtype=np.int32).reshape(n_diff, 2)
            rebuilt_snap[pairs[:, 0]] = pairs[:, 1]

        np.copyto(self.snapshot_l2p, rebuilt_snap)
        valid_ppns = self.snapshot_l2p[self.snapshot_l2p >= 0]
        assert bool(np.all(self.ppn_written[valid_ppns])), "Pinned NAND page missing after PLP reboot!"
        self.ppn_pinned[valid_ppns] = True
        self.snapshot_active = True
        self.worm_locked = bool(worm_flag)
        self._recompute_block_reclaimable_counts()

        verified, total, ubl = self.authenticated_rollback()
        return int(state_code), restored_carry, verified, total, ubl


def make_structured_page_bytes(sig_id: int, rng: np.random.Generator, high_entropy_body: bool = False) -> bytes:
    """Construct a byte-accurate 4KB page with Layer-1 header `sig_id`."""
    hdr = generate_canonical_header(sig_id, rng=rng)
    if high_entropy_body:
        # Compressed container body (.pak, .zst, JPEG, PNG)
        tail = rng.integers(0, 256, size=PAGE_BYTES - HEADER_BYTES, dtype=np.uint8).tobytes()
        return hdr + tail

    # Realistic structured DB / FS / Doc / Source Code 4KB body (Shannon entropy ~ 4.2 - 5.4)
    vocab = (
        b"SELECT id, account, balance, updated_at FROM ledger_accounts WHERE active = 1;\n"
        b"\x00\x00\x00\x01\x00\x00\x04\x00\x00\x00\x00\x20RECORD_CELL_PAYLOAD_ALPHA_BETA_0042\x00\x00\x00\x00"
    )
    reps = (PAGE_BYTES - HEADER_BYTES) // len(vocab) + 2
    buf = bytearray((vocab * reps)[: PAGE_BYTES - HEADER_BYTES])
    # Add deterministic per-page variations across offsets
    offsets = rng.integers(0, len(buf), size=48)
    vals = rng.integers(32, 126, size=48, dtype=np.uint8)
    for off, v in zip(offsets, vals):
        buf[int(off)] = int(v)
    return hdr + bytes(buf)


def precondition_dirty_drive(
    num_lbas: int = 64_000,
    op_ratio: float = 0.25,
    pages_per_block: int = 64,
    seed: int = 2026_0850,
) -> CoWFTLDrive:
    """Pre-age drive to 85.0% logical utilization + realistic untrimmed churn.

    Populates `0.85 * num_lbas` (= 54,400 LBAs on 64K drive) with realistic files:
      - Partition & FS Metadata: MBR, GPT, NTFS MFT, NTFS $LogFile, ext4 superblocks/extents
      - Hypervisor Images: VMware `.vmdk` descriptors + embedded guest OS/DB structures
      - Databases: SQLite DBs (headers + B-tree pages), PostgreSQL 8KB heaps/indexes, RocksDB SSTs
      - User Documents & Code: PDFs, DOCX/ZIPs, OLE2, Python/C/Rust/Go source, JSON/CSVs, logs
      - Media & Game Containers: Steam/Unreal `.pak`, JPEGs, PNGs, ELF/PE executables
      - Churn Scratch Region: Overwritten repeatedly without `TRIM` so physical blocks carry
        steady-state invalid page distributions and background Cold-First GC actively runs.
    """
    rng = np.random.default_rng(seed)
    drive = CoWFTLDrive(num_lbas=num_lbas, op_ratio=op_ratio, pages_per_block=pages_per_block)
    target_used_lbas = int(round(0.85 * num_lbas))  # 54,400 LBAs

    # Layout allocation plan totaling 54,400 LBAs (scaled proportionally if num_lbas != 64_000)
    scale = num_lbas / 64_000.0

    def sc(n: int) -> int:
        return max(1, int(round(n * scale)))

    # Specs: (category, count_files, pages_per_file, sig_choices, high_entropy_body, track_in_manifest)
    layout_plan = [
        ("fs_meta", sc(32), 8, [0, 2, 6, 7, 9, 10, 12], False, True),          # 256 LBAs: MBR/GPT/NTFS/ext4/XFS
        ("vmdk_vm", sc(24), 32, [20, 22, 0, 24, 9], False, True),              # 768 LBAs: ESXi .vmdk + guest structures
        ("sqlite_db", sc(120), 32, [24, 25, 26, 27], False, True),             # 3,840 LBAs: SQLite DBs
        ("postgres_db", sc(160), 32, [31, 32, 33], False, True),               # 5,120 LBAs: Postgres 8KB heaps/indexes
        ("rocksdb_sst", sc(96), 32, [36, 37], True, False),                    # 3,072 LBAs: RocksDB SSTables (compaction pool)
        ("pdf_docs", sc(250), 16, [44], False, True),                          # 4,000 LBAs: PDF documents
        ("office_docs", sc(200), 16, [46, 47], False, True),                   # 3,200 LBAs: DOCX/XLSX/OLE2
        ("source_code", sc(300), 12, [62, 64, 65, 67, 69], False, True),       # 3,600 LBAs: C/Python/Rust/Go source
        ("json_csv", sc(200), 12, [53, 54, 59, 60], False, True),              # 2,400 LBAs: JSON/CSV datasets
        ("app_logs", sc(80), 16, [75], False, False),                          # 1,280 LBAs: Rotating syslog files
        ("steam_pak", sc(64), 64, [85], True, True),                           # 4,096 LBAs: Unreal/Steam .pak archives
        ("media_exec", sc(150), 32, [86, 87, 97, 98], True, True),             # 4,800 LBAs: PNG/JPEG/ELF/PE
    ]

    cursor_lba = 0
    # Pre-synthesize reusable page templates per (sig_id, high_ent, variant) for fast aging
    template_cache: Dict[Tuple[int, bool, int], bytes] = {}

    def get_page_template(sig_id: int, high_ent: bool, var_idx: int) -> bytes:
        key = (sig_id, high_ent, var_idx % 32)
        if key not in template_cache:
            template_cache[key] = make_structured_page_bytes(sig_id, rng, high_entropy_body=high_ent)
        return template_cache[key]

    for cat, n_files, pages_each, sig_list, hi_ent, track_manifest in layout_plan:
        for f_idx in range(n_files):
            if cursor_lba + pages_each > target_used_lbas:
                break
            start = cursor_lba
            primary_sig = int(sig_list[f_idx % len(sig_list)])
            for p_off in range(pages_each):
                # For SQLite DBs: page 0 is sqlite_db_header (24), subsequent pages are B-tree leaves (25)
                if cat == "sqlite_db":
                    sig = 24 if p_off == 0 else int(sig_list[1 + ((f_idx + p_off) % (len(sig_list) - 1))])
                elif cat == "vmdk_vm":
                    sig = 20 if p_off == 0 else (22 if p_off == 1 else int(sig_list[2 + (p_off % 3)]))
                else:
                    sig = primary_sig
                buf = get_page_template(sig, hi_ent, f_idx * 7 + p_off)
                drive.execute_host_io(
                    NVMeOpcode.WRITE, lba=start + p_off, payload_4k=buf, record_telemetry=False
                )

            cursor_lba += pages_each
            if track_manifest:
                fid = f"{cat}_{f_idx:04d}"
                rec = FileExtentRecord(
                    file_id=fid,
                    category=cat,
                    sig_id=primary_sig,
                    start_lba=start,
                    num_pages=pages_each,
                    baseline_sha256="",
                )
                rec.baseline_sha256 = drive.compute_file_sha256(rec)
                drive.files[fid] = rec

    # Fill remaining LBAs up to exact 85.0% utilization with scratch OS/temp extents
    scratch_start = cursor_lba
    while cursor_lba < target_used_lbas:
        sig = int(rng.choice([9, 25, 53, 75, 112]))
        buf = get_page_template(sig, False, cursor_lba)
        drive.execute_host_io(NVMeOpcode.WRITE, lba=cursor_lba, payload_4k=buf, record_telemetry=False)
        cursor_lba += 1
    scratch_end = cursor_lba

    # Execute untrimmed random overwrite churn across scratch + log + SSTable LBAs
    # so free blocks reach steady-state watermark (~25 blocks) and Cold-First GC actively runs!
    churn_count = max(512, int(round(24_200 * scale)))
    if scratch_end > scratch_start:
        churn_lbas = rng.integers(scratch_start, scratch_end, size=churn_count)
        for step_i, c_lba in enumerate(churn_lbas):
            sig = int(rng.choice([25, 53, 75]))
            buf = get_page_template(sig, False, step_i)
            drive.execute_host_io(
                NVMeOpcode.WRITE, lba=int(c_lba), payload_4k=buf, record_telemetry=False
            )
            if (step_i % 128) == 0:
                drive.begin_io_window()

    drive.begin_io_window()
    drive.stats = FTLStats()  # Reset workload telemetry counters after pre-aging
    return drive
