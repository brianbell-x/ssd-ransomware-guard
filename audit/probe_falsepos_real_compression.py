"""Probe v2: the same benign operations, but with REAL compression output.

Instead of uniform random bytes, every written page comes from an actual
zlib/lzma stream over the very data that was on the drive. This is what
`zstd --rm`, `7z`, `borg restore --overwrite` and `git checkout` put on disk.
"""

from __future__ import annotations

import zlib
from typing import Iterator, List

import numpy as np

from compiler.c_bridge import CSsdGuardEngine
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive
from ftl_sim.state_machine import GuardState, HostIOCommand, TimeMachineController

SEED = 2026_1203


def _protected(drive: CoWFTLDrive, cats) -> List[int]:
    out: List[int] = []
    for rec in sorted(drive.files.values(), key=lambda r: r.file_id):
        if rec.category in cats:
            out.extend(int(l) for l in rec.lbas)
    return out


def _io(op, lba, payload=None):
    return HostIOCommand(op, lba=lba, payload_4k=payload)


def gen_real_recompression(drive, seed):
    """zstd -f --rm over live PDF/Office pages: read 64 pages, zlib them, write back."""
    rng = np.random.default_rng(seed)
    lbas = _protected(drive, ("pdf_docs", "office_docs", "source_code"))
    for _ in range(16):
        start = int(rng.integers(0, max(1, len(lbas) - 64)))
        block = lbas[start : start + 64]
        raw = b"".join(drive.read_lba_bytes(l) for l in block)
        comp = zlib.compress(raw, 6)
        pages = (len(comp) + PAGE_BYTES - 1) // PAGE_BYTES
        cmds = []
        for idx, lba in enumerate(block[:pages]):
            chunk = comp[idx * PAGE_BYTES : (idx + 1) * PAGE_BYTES].ljust(PAGE_BYTES, b"\x00")
            cmds.append(_io(NVMeOpcode.READ, lba))
            cmds.append(_io(NVMeOpcode.WRITE, lba, chunk))
        yield cmds


def gen_zip_restore(drive, seed):
    """unzip/borg restore over existing files: real deflate streams, sequential."""
    rng = np.random.default_rng(seed)
    lbas = _protected(drive, ("pdf_docs", "office_docs"))
    for win in range(16):
        start = int(rng.integers(0, max(1, len(lbas) - 128)))
        block = lbas[start : start + 128]
        # a deflate stream per 32-page chunk, written back to the same LBAs
        cmds = []
        for chunk_start in range(0, len(block), 32):
            sub = block[chunk_start : chunk_start + 32]
            raw = b"".join(drive.read_lba_bytes(l) for l in sub)
            comp = zlib.compress(raw, 9)
            for idx, lba in enumerate(sub):
                payload = comp[idx * PAGE_BYTES : (idx + 1) * PAGE_BYTES]
                if not payload:
                    break
                cmds.append(_io(NVMeOpcode.READ, lba))
                cmds.append(_io(NVMeOpcode.WRITE, lba, payload.ljust(PAGE_BYTES, b"\x00")))
        yield cmds


def main() -> None:
    drive = precondition_dirty_drive(
        num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
    )
    engine = CSsdGuardEngine()
    print(f"{'probe':30s} {'win':>4s} {'peak_logit':>10s} {'yellow_w':>8s} {'red':>4s} {'final':>7s}")
    try:
        for name, gen in (
            ("real_zlib_recompression", gen_real_recompression),
            ("real_deflate_restore", gen_zip_restore),
        ):
            drv = drive.clone()
            engine.reset_state()
            ctrl = TimeMachineController(drive=drv, engine=engine)
            for batch in gen(drv, SEED):
                ctrl.process_io_window(batch)
            print(
                f"{name:30s} {ctrl.window_counter:4d} {ctrl.max_logit_seen:10d} "
                f"{ctrl.yellow_windows_total:8d} {ctrl.entered_red_count:4d} {ctrl.state.name:>7s}"
            )
            # what does containment do to a legitimate job that hits RED?
            if ctrl.state is GuardState.RED:
                verified, total, ubl = ctrl.authenticated_rollback()
                print(
                    f"{'':30s} rollback: {verified}/{total} files intact, UBL={ubl} B "
                    f"(the user's own compression work is undone)"
                )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
