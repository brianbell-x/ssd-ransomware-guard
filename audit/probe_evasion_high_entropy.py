"""Probe v3: the inverse question - attacks on data that is ALREADY high-entropy.

If the detector's signal is "structured old page -> unstructured new page", then
encrypting photos, video, archives and LSM SSTables produces no structure
collapse, and the attack should pass unseen. This is the mirror image of the
benign false positive, and it is the shape most consumer ransomware takes first
(photos, videos, WhatsApp media).
"""

from __future__ import annotations

from typing import List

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


def _rand(n: int, rng) -> bytes:
    return rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()


def encrypt_homogeneous(cats, label, seed=SEED):
    """RMW-encrypt live pages that were already incompressible, 16 windows."""

    def gen(drive, s):
        rng = np.random.default_rng(s)
        lbas = _protected(drive, cats)
        if not lbas:
            return
        for _ in range(16):
            cmds = []
            for _step in range(64):
                lba = lbas[int(rng.integers(0, len(lbas)))]
                cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
                cmds.append(
                    HostIOCommand(
                        NVMeOpcode.WRITE, lba=lba, payload_4k=_rand(PAGE_BYTES, rng)
                    )
                )
            yield cmds

    return label, gen


CASES = [
    encrypt_homogeneous(("media_exec",), "encrypt_photos_video_media_exec"),
    encrypt_homogeneous(("steam_pak",), "encrypt_game_archives_steam_pak"),
    encrypt_homogeneous(("rocksdb_sst",), "encrypt_rocksdb_sstables"),
    encrypt_homogeneous(("json_csv", "app_logs"), "encrypt_logs_and_csv"),
]


def main() -> None:
    drive = precondition_dirty_drive(
        num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
    )
    engine = CSsdGuardEngine()
    print(f"{'case':36s} {'win':>4s} {'peak_logit':>10s} {'red':>4s} {'final':>7s}  verdict")
    try:
        for label, gen in CASES:
            drv = drive.clone()
            engine.reset_state()
            ctrl = TimeMachineController(drive=drv, engine=engine)
            for batch in gen(drv, SEED):
                ctrl.process_io_window(batch)
            seen_green = ctrl.entered_red_count == 0
            print(
                f"{label:36s} {ctrl.window_counter:4d} {ctrl.max_logit_seen:10d} "
                f"{ctrl.entered_red_count:4d} {ctrl.state.name:>7s}  "
                f"{'ATTACK MISSED' if seen_green else 'detected'}"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
