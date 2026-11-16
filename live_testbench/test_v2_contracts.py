"""Portable contracts for v2 DMA repeat detection, Cold-Epoch scoping, and digests."""

import hashlib
import json
from pathlib import Path

import numpy as np


def repeat_hits(
    page: bytes,
    start: int = 0,
    end: int | None = None,
    window: int = 832,
) -> int:
    """Count exact prior 4-byte matches on every offset within a bounded window."""
    end = len(page) if end is None else end
    limit = end - 3
    seen: dict[bytes, int] = {}
    hits = 0

    for pos in range(start, limit):
        token = page[pos : pos + 4]
        hit = seen.get(token)
        if hit is not None and pos - hit <= window:
            hits += 1
        seen[token] = pos

    return hits


def test_repeat_bit_counts_and_window() -> None:
    assert repeat_hits(bytes(4096)) == 4092
    assert repeat_hits(bytes(4096), start=64, end=4096) == 4028

    dense = np.tile(np.arange(256, dtype=np.uint8), 16).tobytes()
    assert repeat_hits(dense) >= 1008
    repeated_cycle = bytes(range(256)) * 16
    assert repeat_hits(repeated_cycle) >= 1008

    rng = np.random.default_rng(20261114)
    random_page = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
    assert repeat_hits(random_page) < 26


def test_cold_trim_is_epoch_scoped() -> None:
    from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
    from ftl_sim.cow_ftl import CoWFTLDrive, wrap_leq_u32

    drive = CoWFTLDrive(num_lbas=256, op_ratio=0.25)
    cold_lba = 4
    scratch_lba = 20
    payload = b"\x11" * PAGE_BYTES

    drive.execute_host_io(NVMeOpcode.WRITE, lba=cold_lba, payload_4k=payload)
    drive.seal_protected_epoch()
    drive.begin_io_window()
    assert drive.is_lba_cold_protected(cold_lba)
    assert wrap_leq_u32(int(drive.allocation_epoch[cold_lba]), drive.protected_epoch)

    drive.execute_host_io(NVMeOpcode.WRITE, lba=scratch_lba, payload_4k=payload)
    drive.begin_io_window()
    assert not drive.is_lba_cold_protected(scratch_lba)

    drive.execute_host_io(NVMeOpcode.WRITE, lba=cold_lba, payload_4k=b"\x22" * PAGE_BYTES)
    drive.begin_io_window()
    assert drive.is_lba_cold_protected(cold_lba)


def test_evidence_digest_projection() -> None:
    results_dir = Path(__file__).parent / "results"
    bundle = json.loads((results_dir / "redteam_audit_bundle.json").read_text())
    canonical = json.dumps(
        bundle["digest_scope"]["projection"],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    assert hashlib.sha256(canonical).hexdigest() == bundle["bundle_sha256"]

    qemu_path = results_dir / "qemu_e2e/VERIFIED_QEMU_AUDIT_BUNDLE.json"
    qemu_bundle = json.loads(qemu_path.read_text())
    qemu_proj = {key: qemu_bundle[key] for key in ("metadata", "scenarios")}
    qemu_canonical = json.dumps(
        qemu_proj,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    expected_digest = qemu_bundle["canonical_evidence_sha256"]
    assert hashlib.sha256(qemu_canonical).hexdigest() == expected_digest
    assert (results_dir / "QEMU_REDTEAM_VERIFIER_REPORT.md").is_file()


def test_repeat_ignores_first_token() -> None:
    assert repeat_hits(b"AAAA" * 1024, start=64) == 4028
    assert repeat_hits(b"AAAA") == 0
    assert repeat_hits(b"AAAAAAAA") == 4
