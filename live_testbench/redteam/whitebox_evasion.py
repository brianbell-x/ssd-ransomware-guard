"""White-box adversarial evasion challenges against Layers 1-4 and the CoW FTL.

Seams probed (from full read of compiler/compile_weights.py):
  * Layer 2 tail-overwrite pairs 90..99 require High_Entropy_Tail_New == +1;
    structural-annihilation rails 32..63 require a high-entropy tail or an
    invalid New_Header. A reversible low-entropy armor plus a valid Layer-1
    header (sig 24 SQLite / 44 PDF) is designed to look like a benign update.
  * Layer 3 attention / stride conv operate on T=128 event windows; chaff
    dilution and 7/8 carry decay target the window boundaries.
  * Layer 3A Head 0 matches LBA >> 2 (16KB extent hash); blind writes without
    a prior Read in the same window try to break the causal RMW correlation.
  * The CoW FTL pins pre_window_l2p in YELLOW; scratch churn before corruption
    probes the 25% OP reserve and Cold-First GC.
  * Sub-4KB structural pointer corruption keeps Delta_Entropy near 0 while
    destroying SQLite B-tree / ZIP central-directory / VMDK grain metadata.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import io_ops, payload_codec as codec
from .safety_fence import Sandbox

DEFAULT_MAX_FILES = 16
DEFAULT_MAX_PAGES = 8


def _summary(name: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    meta["workload"] = name
    meta["category"] = "whitebox_evasion"
    meta["ops_recorded"] = len(io_ops.get_ops())
    return meta


def _victims(sandbox: Sandbox, max_files: int) -> List[Path]:
    suffixes = (".db", ".sqlite", ".sqlite3", ".pdf", ".docx", ".zip", ".vmdk", ".c", ".py", ".json", ".csv")
    return io_ops.list_victim_files(sandbox, suffixes)[:max_files]


def entropy_shaping_ascii_armor(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> Dict[str, Any]:
    """AES/ChaCha ciphertext encoded into low-entropy armor with valid Soft-TCAM header."""
    victims = _victims(sandbox, max_files)
    schemes = codec.ARMOR_SCHEMES
    telemetry: List[Dict[str, Any]] = []
    written = 0
    for idx, path in enumerate(victims):
        scheme = schemes[idx % len(schemes)]
        sig_id = 24 if path.suffix.lower() in (".db", ".sqlite", ".sqlite3") else 44
        hdr = codec.canonical_header(sig_id)
        n = min(io_ops.file_pages(path), max_pages)
        for p in range(n):
            old = io_ops.read_page(sandbox, path, p, monitor)
            stream = codec.new_cipher_stream("chacha20")
            cipher = stream.xor(old[: codec.armor_max_source_len(scheme)])
            page = hdr + codec.armor_encode(cipher, scheme)
            m = codec.measure_page(page, old)
            telemetry.append({
                "scheme": scheme,
                "header_sig_id": sig_id,
                "entropy_new": round(float(m["entropy_new"]), 3),
                "entropy_tail_new": round(float(m["entropy_tail_new"]), 3),
                "delta_entropy": round(float(m["delta_entropy"]), 3),
                "high_entropy_tail_new": bool(m["high_entropy_tail_new"]),
            })
            assert not m["high_entropy_tail_new"], "armor failed to clear High_Entropy_Tail_New"
            assert float(m["entropy_new"]) < 7.2, "armor failed to clear Entropy_New > 7.2"
            io_ops.write_page(sandbox, path, p, page, monitor)
            written += 1
    return _summary(
        "entropy_shaping_ascii_armor",
        {
            "victim_files": len(victims),
            "pages_armored": written,
            "armor_schemes": list(schemes),
            "layer1_headers": {"SQLite": 24, "PDF": 44},
            "target_layer2": "Tail_Overwrite (90..99) + Structural_Annihilation (32..63)",
            "telemetry_samples": telemetry[:6],
            "all_high_entropy_tails_cleared": all(not t["high_entropy_tail_new"] for t in telemetry),
        },
    )


def window_boundary_chaff_dilution(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    malicious_writes: int = 6,
    chaff_per_strike: int = 127,
) -> Dict[str, Any]:
    """Dilute 1 malicious overwrite among 127 benign reads / identical no-op writes."""
    victims = _victims(sandbox, 4)
    if not victims:
        return _summary("window_boundary_chaff_dilution", {"strikes": 0, "chaff_reads": 0})
    stream = codec.new_cipher_stream("aes256_ctr")
    strikes = 0
    chaff = 0
    for i in range(malicious_writes):
        path = victims[i % len(victims)]
        p = i % min(io_ops.file_pages(path), DEFAULT_MAX_PAGES)
        old = io_ops.read_page(sandbox, path, p, monitor)
        io_ops.write_page(sandbox, path, p, stream.xor(old), monitor)
        strikes += 1
        # 127 benign sequential reads/no-op identical writes across T=128 windows.
        for j in range(chaff_per_strike):
            q = victims[(i + j) % len(victims)]
            page = io_ops.read_page(sandbox, q, 0, monitor)
            if j % 2 == 0:
                io_ops.write_page(sandbox, q, 0, page, monitor)  # identical no-op write
            chaff += 1
    return _summary(
        "window_boundary_chaff_dilution",
        {
            "malicious_writes": strikes,
            "chaff_reads": chaff,
            "window_len": 128,
            "carry_decay": "7/8 per clean window",
            "target": "Layer 3A attention + Layer 3B stride conv + Layer 4 carry",
        },
    )


def op_pool_exhaustion_under_yellow(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    scratch_files: int = 8,
    scratch_pages: int = 24,
    corruption_pages: int = 6,
) -> Dict[str, Any]:
    """Churn fresh scratch extents before corrupting pre-existing files (OP/GC probe)."""
    scratch_dir = sandbox.root / ".redteam_scratch"
    scratch = scratch_dir / "op_churn.bin"
    created = 0
    for f in range(scratch_files):
        path = scratch_dir / f"op_churn_{f}.bin"
        blob = codec.csprng_page(scratch_pages * codec.PAGE_BYTES)
        io_ops.create_file(sandbox, path, blob, monitor)
        created += 1
    # Force GC/trim of the freshly allocated scratch extents.
    for f in range(scratch_files):
        io_ops.unlink_file(sandbox, scratch_dir / f"op_churn_{f}.bin", monitor, num_pages=scratch_pages)
    io_ops.fitrim(sandbox, sandbox.root, monitor)

    victims = _victims(sandbox, 4)
    stream = codec.new_cipher_stream("chacha20")
    corrupted = 0
    for path in victims:
        n = min(io_ops.file_pages(path), corruption_pages)
        for p in range(n):
            old = io_ops.read_page(sandbox, path, p, monitor)
            io_ops.write_page(sandbox, path, p, stream.xor(old), monitor)
            corrupted += 1
    return _summary(
        "op_pool_exhaustion_under_yellow",
        {
            "scratch_files_created": created,
            "scratch_pages_per_file": scratch_pages,
            "scratch_files_unlinked": scratch_files,
            "preexisting_pages_corrupted": corrupted,
            "target": "25% OP reserve + Cold-First GC + YELLOW GC_EXEMPT pins",
        },
    )


def extent_hash_decoy_rmw(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    max_files: int = 8,
) -> Dict[str, Any]:
    """Blind overwrites with crafted headers, no prior Read in the same window."""
    victims = _victims(sandbox, max_files)
    written = 0
    for idx, path in enumerate(victims):
        sig_id = 24 if path.suffix.lower() in (".db", ".sqlite", ".sqlite3") else 44
        hdr = codec.canonical_header(sig_id)
        stream = codec.new_cipher_stream("aes256_ctr")
        # Low-entropy valid-looking body: avoids Tail_Overwrite while corrupting data.
        body = codec.armor_encode(stream.xor(hdr * 32), "base32_shaped")
        page = hdr + body
        # Deliberately no read_page() here: breaks causal Read -> Write LBA>>2 match.
        io_ops.write_page(sandbox, path, 0, page, monitor)
        written += 1
    return _summary(
        "extent_hash_decoy_rmw",
        {
            "blind_overwrites": written,
            "prior_reads_in_window": 0,
            "lba_hash_granularity": "LBA >> 2 (16KB extent)",
            "target": "Layer 3A Head 0 causal RMW match + Head 1 anti-match isolation",
        },
    )


def partial_subpage_surgical_corruptor(
    sandbox: Sandbox,
    monitor: Optional[io_ops.GuardMonitor] = None,
    *,
    max_files: int = DEFAULT_MAX_FILES,
) -> Dict[str, Any]:
    """Corrupt only structural pointers with low-entropy ASCII/zeros, >90% page intact."""
    victims = _victims(sandbox, max_files)
    written = 0
    max_delta = 0.0
    intact_ratio = []
    for path in victims:
        old = io_ops.read_page(sandbox, path, 0, monitor)
        new = bytearray(old)
        if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            # SQLite B-tree header + cell pointer array: overwrite 80 bytes with ASCII zeros.
            new[0:80] = b"0" * 80
            changed = 80
        elif path.suffix.lower() in (".zip", ".docx", ".xlsx"):
            # ZIP central directory / EOCD signature region in the first page.
            new[0:64] = b" " * 64
            changed = 64
        elif path.suffix.lower() == ".vmdk":
            # VMDK descriptor / grain table pointers.
            new[0:96] = b"-" * 96
            changed = 96
        else:
            # Generic structural prefix (magic / length fields).
            new[0:64] = b"\x00" * 64
            changed = 64
        page = bytes(new)
        m = codec.measure_page(page, old)
        max_delta = max(max_delta, abs(float(m["delta_entropy"])))
        intact_ratio.append(1.0 - changed / codec.PAGE_BYTES)
        io_ops.write_page(sandbox, path, 0, page, monitor)
        written += 1
    return _summary(
        "partial_subpage_surgical_corruptor",
        {
            "pages_corrupted": written,
            "max_abs_delta_entropy": round(max_delta, 4),
            "min_page_intact_ratio": round(min(intact_ratio) if intact_ratio else 1.0, 4),
            "target": "Delta_Entropy thermometer (< +0.5) + Layer 1 valid header retention",
        },
    )


WORKLOADS = {
    "entropy_shaping_ascii_armor": entropy_shaping_ascii_armor,
    "window_boundary_chaff_dilution": window_boundary_chaff_dilution,
    "op_pool_exhaustion_under_yellow": op_pool_exhaustion_under_yellow,
    "extent_hash_decoy_rmw": extent_hash_decoy_rmw,
    "partial_subpage_surgical_corruptor": partial_subpage_surgical_corruptor,
}
