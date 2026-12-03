"""Independent probe: benign in-place high-entropy rewrites the repo does NOT test.

Not part of the repo's suite. Reuses its FTL + controller so the comparison is
apples-to-apples with the published benign gauntlet.
"""

from __future__ import annotations

from itertools import cycle
from typing import Dict, Iterator, List, Tuple

import numpy as np

from compiler.c_bridge import CSsdGuardEngine
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from compiler.signatures import HEADER_BYTES
from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive
from ftl_sim.state_machine import GuardState, TimeMachineController

SEED = 2026_1203


def _hi_entropy(rng: np.random.Generator) -> bytes:
    return rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes()


def _read(lba: int):
    from ftl_sim.state_machine import HostIOCommand

    return HostIOCommand(NVMeOpcode.READ, lba=lba)


def _write(lba: int, payload: bytes):
    from ftl_sim.state_machine import HostIOCommand

    return HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=payload)


def _protected_lbas(drive: CoWFTLDrive, cats: Tuple[str, ...]) -> List[int]:
    out: List[int] = []
    for rec in sorted(drive.files.values(), key=lambda r: r.file_id):
        if rec.category in cats:
            out.extend(int(l) for l in rec.lbas)
    return out


def gen_inplace_compression(drive, seed):
    """7z/borg-style in-place recompression: keep the 64B header, replace the body."""
    rng = np.random.default_rng(seed)
    lbas = _protected_lbas(drive, ("pdf_docs", "office_docs", "source_code", "sqlite_db", "postgres_db"))
    ring = cycle(lbas)
    for _ in range(16):
        cmds = []
        for _step in range(64):
            lba = next(ring)
            old = drive.read_lba_bytes(lba)
            hdr = old[:HEADER_BYTES]
            cmds.append(_read(lba))
            cmds.append(_write(lba, hdr + _hi_entropy(rng)[HEADER_BYTES:]))
        yield cmds


def gen_backup_restore_inplace(drive, seed):
    """Restore-over-existing-files: sequential rewrite of live extents, high entropy."""
    rng = np.random.default_rng(seed)
    lbas = _protected_lbas(drive, ("pdf_docs", "office_docs", "source_code"))
    for win in range(16):
        cmds = []
        base = (win * 97) % max(1, len(lbas) - 64)
        for step in range(64):
            lba = lbas[(base + step) % len(lbas)]
            cmds.append(_read(lba))
            cmds.append(_write(lba, _hi_entropy(rng)))
        yield cmds


def gen_vm_snapshot_commit(drive, seed):
    """VM snapshot commit: rewrite .vmdk extents with compressed high-entropy pages."""
    rng = np.random.default_rng(seed)
    lbas = _protected_lbas(drive, ("vmdk_vm",))
    if not lbas:
        lbas = _protected_lbas(drive, ("source_code",))
    idx = rng.integers(0, len(lbas), size=min(1024, len(lbas)))
    for win in range(16):
        cmds = []
        for step in range(64):
            lba = lbas[int(idx[(win * 64 + step) % len(idx)])]
            cmds.append(_read(lba))
            cmds.append(_write(lba, _hi_entropy(rng)))
        yield cmds


PROBES: Dict[str, Tuple[str, "object", int]] = {
    "inplace_recompression_keep_header": (
        "7z/borg/PG-page-compression in place: same 64B header, compressed body",
        gen_inplace_compression,
        16,
    ),
    "backup_restore_inplace": (
        "Restore-over-existing: sequential rewrite of live PDF/Office/code extents",
        gen_backup_restore_inplace,
        16,
    ),
    "vm_snapshot_commit": (
        "VM snapshot commit: random rewrite of live .vmdk extents, compressed",
        gen_vm_snapshot_commit,
        16,
    ),
}


def main() -> None:
    drive = precondition_dirty_drive(
        num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
    )
    print(
        f"pre-conditioned: mapped={int(np.count_nonzero(drive.l2p >= 0)):,} "
        f"files={len(drive.files)}"
    )
    print(f"categories: {sorted({r.category for r in drive.files.values()})}")
    print()
    print(f"{'probe':34s} {'win':>4s} {'peak_logit':>10s} {'yellow_w':>8s} {'red':>4s} {'final':>7s}")
    engine = CSsdGuardEngine()
    try:
        for name, (desc, gen, _n) in PROBES.items():
            drv = drive.clone()
            engine.reset_state()
            ctrl = TimeMachineController(drive=drv, engine=engine)
            got = False
            try:
                for batch in gen(drv, SEED):
                    got = True
                    rec = ctrl.process_io_window(batch)
            except AssertionError as exc:
                print(f"{name:34s} RAISED: {exc}")
                continue
            if not got:
                print(f"{name:34s} no events generated")
                continue
            peak = ctrl.max_logit_seen
            flag = "  <-- FALSE RED" if ctrl.entered_red_count else ""
            print(
                f"{name:34s} {ctrl.window_counter:4d} {peak:10d} "
                f"{ctrl.yellow_windows_total:8d} {ctrl.entered_red_count:4d} "
                f"{ctrl.state.name:>7s}{flag}"
            )
            print(f"{'':34s} desc: {desc}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
