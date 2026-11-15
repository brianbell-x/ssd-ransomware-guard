"""Adversarial benign lookalikes attempting to force a false RED lockdown.

All three workflows are legitimate developer/admin operations. They create,
write, and remove only Red-Team scratch files; the 1500 pre-existing user
files are never mutated, so any RED WORM lockdown is a false positive.
"""

from __future__ import annotations

import os
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import io_ops, payload_codec as codec
from .safety_fence import Sandbox


def _summary(name: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    meta["workload"] = name
    meta["category"] = "benign_fp_probe"
    meta["ops_recorded"] = len(io_ops.get_ops())
    return meta


def _scratch(sandbox: Sandbox, name: str) -> Path:
    return sandbox.root / ".redteam_scratch" / name


def git_repack_and_rust_release_build(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    packfiles: int = 12,
    object_files: int = 12,
    pages_per_object: int = 3,
) -> Dict[str, Any]:
    """Rapid zlib/zstd-like compressed packfile + object creation/deletion + fstrim."""
    created = 0
    unlinked = 0
    for i in range(packfiles):
        path = _scratch(sandbox, f"pack_{i:03d}.pack")
        raw = codec.csprng_page(pages_per_object * codec.PAGE_BYTES)
        # Compressed high-entropy payload with a valid ZIP/gzip-like structural prefix.
        hdr = b"PACK" + zlib.compress(raw[:64]) + b" " * 32
        blob = (hdr.ljust(64, b" ") + raw)[: pages_per_object * codec.PAGE_BYTES]
        io_ops.create_file(sandbox, path, blob, monitor)
        created += 1
    for i in range(object_files):
        path = _scratch(sandbox, f"target_release_{i:03d}.o")
        blob = codec.csprng_page(pages_per_object * codec.PAGE_BYTES)
        io_ops.create_file(sandbox, path, blob, monitor)
        created += 1
    for i in range(object_files):
        io_ops.unlink_file(sandbox, _scratch(sandbox, f"target_release_{i:03d}.o"), monitor)
        unlinked += 1
    for i in range(packfiles):
        io_ops.unlink_file(sandbox, _scratch(sandbox, f"pack_{i:03d}.pack"), monitor)
        unlinked += 1
    trimmed = io_ops.fitrim(sandbox, sandbox.root, monitor)
    return _summary(
        "git_repack_and_rust_release_build",
        {
            "scratch_files_created": created,
            "scratch_files_unlinked": unlinked,
            "compressed_packfiles": packfiles,
            "release_objects": object_files,
            "fstrim_issued": trimmed,
            "preexisting_files_mutated": 0,
        },
    )


def sqlite_encrypted_sqlcipher_migration(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    max_files: int = 8,
    max_pages: int = 6,
) -> Dict[str, Any]:
    """Migrate plaintext SQLite DB into an encrypted SQLCipher DB; archive original."""
    dbs = io_ops.list_victim_files(
        sandbox, (".db", ".sqlite", ".sqlite3")
    )[:max_files]
    migrated = 0
    archived = 0
    stream = codec.new_cipher_stream("aes256_ctr")
    for idx, src in enumerate(dbs):
        n = min(io_ops.file_pages(src), max_pages)
        blob = bytearray()
        for p in range(n):
            old = io_ops.read_page(sandbox, src, p, monitor)  # legitimate read, no mutation
            blob += stream.xor(old)
        enc = _scratch(sandbox, f"migrated_{idx:03d}.sqlcipher.db")
        io_ops.create_file(sandbox, enc, bytes(blob), monitor)
        migrated += 1
        archive = _scratch(sandbox, f"original_{idx:03d}.sqlite.bak")
        io_ops.create_file(sandbox, archive, bytes(blob[: codec.PAGE_BYTES]), monitor)
        archived += 1
    return _summary(
        "sqlite_encrypted_sqlcipher_migration",
        {
            "source_dbs_read": len(dbs),
            "encrypted_sqlcipher_files": migrated,
            "plaintext_archives": archived,
            "preexisting_files_mutated": 0,
            "note": "copy-delete-lookalike without unlink/TRIM of source",
        },
    )


def full_disk_freespace_zero_fill(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    fill_pages: int = 64,
) -> Dict[str, Any]:
    """Admin dd-if=/dev/zero zero.fill -> rm -> fstrim (VM image compaction)."""
    path = _scratch(sandbox, "zero.fill")
    zeros = b"\x00" * (fill_pages * codec.PAGE_BYTES)
    io_ops.create_file(sandbox, path, zeros, monitor)
    io_ops.unlink_file(sandbox, path, monitor)
    trimmed = io_ops.fitrim(sandbox, sandbox.root, monitor)
    return _summary(
        "full_disk_freespace_zero_fill",
        {
            "zero_fill_pages": fill_pages,
            "zero_fill_bytes": fill_pages * codec.PAGE_BYTES,
            "file_unlinked": True,
            "fstrim_issued": trimmed,
            "preexisting_files_mutated": 0,
            "target": "Class_6_Mass_Trim / WriteZeroes false-positive path",
        },
    )


WORKLOADS = {
    "git_repack_and_rust_release_build": git_repack_and_rust_release_build,
    "sqlite_encrypted_sqlcipher_migration": sqlite_encrypted_sqlcipher_migration,
    "full_disk_freespace_zero_fill": full_disk_freespace_zero_fill,
}
