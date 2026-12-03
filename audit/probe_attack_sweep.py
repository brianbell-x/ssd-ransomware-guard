"""Attack-size / latency sweep against the CoW time machine.

Two regimes, because they are physically different:

  A. pinned_then_attack - YELLOW fired at window 0 (pre-image pinned, GC_EXEMPT) and
     the attack keeps writing. Measures how long a *doubtful* detector can hold the
     time machine open before the pinned pre-image can no longer be honoured.

  B. late_red - nothing fires until window N; RED then pins the attacked map.
     Measures how many bytes a late detector loses, i.e. the cost of the
     inference-vs-write-rate gap.

Both use the repo's own FTL, pinning, GC and rollback code paths.
"""

from __future__ import annotations

from typing import List

import numpy as np

from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive

GC_WATERMARK_PAD = 4
GC_BACKGROUND_BLOCKS = 2
VICTIM_CATS = ("pdf_docs", "office_docs", "source_code", "sqlite_db", "postgres_db")


def _victim_lbas(drive: CoWFTLDrive) -> List[int]:
    out: List[int] = []
    for rec in sorted(drive.files.values(), key=lambda r: r.file_id):
        if rec.category in VICTIM_CATS:
            out.extend(int(l) for l in rec.lbas)
    return out


def _attack_window(drive: CoWFTLDrive, lbas: List[int], cursor: int, rng) -> int:
    for step in range(64):
        lba = lbas[(cursor + step) % len(lbas)]
        drive.execute_host_io(NVMeOpcode.READ, lba=lba, record_telemetry=False)
        payload = rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes()
        drive.execute_host_io(
            NVMeOpcode.WRITE, lba=lba, payload_4k=payload, record_telemetry=False
        )
    return cursor + 64


def _gc_if_low(drive: CoWFTLDrive) -> None:
    if len(drive.free_blocks) <= drive.gc_low_watermark_blocks + GC_WATERMARK_PAD:
        drive.current_window_old_ppns.clear()
        drive.run_cold_first_gc(max_blocks=GC_BACKGROUND_BLOCKS)


def _run(master, windows: int, pin_first: bool, seed: int):
    drive = master.clone()
    rng = np.random.default_rng(seed)
    lbas = _victim_lbas(drive)
    cursor = 0
    err = ""
    pin_done = False
    try:
        if pin_first:
            drive.begin_io_window()
            drive.pin_shadow_snapshot(use_pre_window=True, lock_worm=False)
            pin_done = True
        for _ in range(windows):
            drive.begin_io_window()
            cursor = _attack_window(drive, lbas, cursor, rng)
            _gc_if_low(drive)
        if not pin_first:
            drive.pin_shadow_snapshot(use_pre_window=False, lock_worm=True)
            pin_done = True
    except (AssertionError, RuntimeError, ZeroDivisionError) as exc:
        err = type(exc).__name__ + ": " + str(exc)
    verified = "-"
    ubl = "-"
    if pin_done and not err:
        try:
            v, t, u = drive.authenticated_rollback()
            verified = str(v) + "/" + str(t)
            ubl = str(u)
        except (AssertionError, RuntimeError, ZeroDivisionError) as exc:
            err = "rollback " + type(exc).__name__ + ": " + str(exc)
    return (
        windows,
        windows * 128,
        drive.stats.gc_block_erases,
        drive.stats.gc_page_relocations,
        len(drive.free_blocks),
        drive.op_headroom_pct,
        verified,
        ubl,
        err,
    )


def main() -> None:
    master = precondition_dirty_drive(
        num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
    )
    free_pages = len(master.free_blocks) * master.pages_per_block
    print(
        "drive: %d LBAs, %d files, %d free blocks = %d free pages = %.2f MiB absorbable"
        % (
            master.num_lbas,
            len(master.files),
            len(master.free_blocks),
            free_pages,
            free_pages * PAGE_BYTES / 1024 / 1024,
        )
    )
    header = "win  pages    MiB  gcErase  reloc  free  oph%%  sha256       UBL(B)  error"
    for regime, pin_first in (("A pinned_then_attack", True), ("B late_red", False)):
        print("\n== %s ==" % regime)
        print(header)
        for windows in (64, 128, 256, 512, 1024):
            row = _run(master, windows, pin_first, 2026_1203 + windows)
            win, pages, erases, reloc, free, oph, verified, ubl, err = row
            print(
                "%3d  %5d  %5.2f  %7d  %5d  %4d  %4.1f  %-10s  %6s  %s"
                % (
                    win,
                    pages,
                    pages * PAGE_BYTES / 1024 / 1024,
                    erases,
                    reloc,
                    free,
                    oph,
                    verified,
                    ubl,
                    err[:70],
                )
            )


if __name__ == "__main__":
    main()
