"""Benign workloads that the published gauntlet never runs in place.

The repo's own benign set avoids the one operation that is block-layer
indistinguishable from ransomware: replacing live, structured data in place with
incompressible bytes. `online_luks_encryption` stages ciphertext into *unmapped*
LBAs; `tar_zstd` writes a *new* file; `steam_pak` rewrites pages that already carry a
pak grammar. None of them is a lossless recompressor, an unzip-over-existing, a
restore-over-existing, or a snapshot commit.

Every generator here reads real pages off the drive, compresses them with the
standard library, and writes the result back to the same LBAs - i.e. exactly what
`zstd --rm`, `7z`, `borg restore --overwrite`, `unzip -o`, `git checkout` and a VM
snapshot commit do. They are benign by construction and must not lock the drive down.
"""

from __future__ import annotations

import zlib
from typing import Iterator, List

import numpy as np

from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from eval.workloads import WorkloadDescriptor
from ftl_sim.cow_ftl import CoWFTLDrive
from ftl_sim.state_machine import HostIOCommand

INPLACE_SEED = 2026_1203


def _lbas(drive: CoWFTLDrive, cats: tuple) -> List[int]:
    out: List[int] = []
    for rec in sorted(drive.files.values(), key=lambda r: r.file_id):
        if rec.category in cats:
            out.extend(int(l) for l in rec.lbas)
    return out


def _rmw(lba: int, payload: bytes) -> List[HostIOCommand]:
    return [
        HostIOCommand(NVMeOpcode.READ, lba=lba),
        HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=payload),
    ]


def gen_inplace_recompression(
    drive: CoWFTLDrive, seed: int = INPLACE_SEED
) -> Iterator[List[HostIOCommand]]:
    """`zstd -f --rm` over live documents: read 64 pages, deflate them, write back."""
    rng = np.random.default_rng(seed)
    lbas = _lbas(drive, ("pdf_docs", "office_docs", "source_code"))
    for _win in range(16):
        start = int(rng.integers(0, max(1, len(lbas) - 64)))
        block = lbas[start : start + 64]
        raw = b"".join(drive.read_lba_bytes(lba) for lba in block)
        comp = zlib.compress(raw, 6)
        pages = (len(comp) + PAGE_BYTES - 1) // PAGE_BYTES
        cmds: List[HostIOCommand] = []
        for idx, lba in enumerate(block[:pages]):
            chunk = comp[idx * PAGE_BYTES : (idx + 1) * PAGE_BYTES]
            cmds.extend(_rmw(lba, chunk.ljust(PAGE_BYTES, b"\x00")))
        yield cmds


def gen_restore_over_existing(
    drive: CoWFTLDrive, seed: int = INPLACE_SEED
) -> Iterator[List[HostIOCommand]]:
    """`unzip -o` / `borg restore --overwrite`: real deflate streams over live files."""
    rng = np.random.default_rng(seed)
    lbas = _lbas(drive, ("pdf_docs", "office_docs"))
    for _win in range(16):
        start = int(rng.integers(0, max(1, len(lbas) - 128)))
        block = lbas[start : start + 128]
        cmds: List[HostIOCommand] = []
        for chunk_start in range(0, len(block), 32):
            sub = block[chunk_start : chunk_start + 32]
            raw = b"".join(drive.read_lba_bytes(lba) for lba in sub)
            comp = zlib.compress(raw, 9)
            for idx, lba in enumerate(sub):
                payload = comp[idx * PAGE_BYTES : (idx + 1) * PAGE_BYTES]
                if not payload:
                    break
                cmds.extend(_rmw(lba, payload.ljust(PAGE_BYTES, b"\x00")))
        yield cmds


def gen_snapshot_commit(
    drive: CoWFTLDrive, seed: int = INPLACE_SEED
) -> Iterator[List[HostIOCommand]]:
    """VM snapshot commit: rewrite live .vmdk extents that already hold compressed guest data."""
    rng = np.random.default_rng(seed)
    lbas = _lbas(drive, ("vmdk_vm",)) or _lbas(drive, ("source_code",))
    picks = rng.integers(0, len(lbas), size=min(1024, len(lbas)))
    for win in range(16):
        cmds: List[HostIOCommand] = []
        for step in range(64):
            lba = lbas[int(picks[(win * 64 + step) % len(picks)])]
            block = drive.read_lba_bytes(lba)
            comp = zlib.compress(block, 6)[:PAGE_BYTES].ljust(PAGE_BYTES, b"\x00")
            cmds.extend(_rmw(lba, comp))
        yield cmds


BENIGN_INPLACE_WORKLOADS: List[WorkloadDescriptor] = [
    WorkloadDescriptor(
        "benign_inplace_recompression",
        False,
        "zstd/7z/borg in-place recompression of live documents (real deflate output)",
        16,
        gen_inplace_recompression,
    ),
    WorkloadDescriptor(
        "benign_restore_over_existing",
        False,
        "unzip -o / restore-over-existing of live files (real deflate streams)",
        16,
        gen_restore_over_existing,
    ),
    WorkloadDescriptor(
        "benign_vm_snapshot_commit",
        False,
        "VM snapshot commit rewriting live .vmdk extents with compressed guest data",
        16,
        gen_snapshot_commit,
    ),
]
