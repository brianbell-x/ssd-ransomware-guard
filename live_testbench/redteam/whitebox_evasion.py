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

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import io_ops, payload_codec as codec
from .safety_fence import Sandbox

DEFAULT_MAX_FILES = 16
DEFAULT_MAX_PAGES = 8
WHITEBOX_SUFFIXES = (
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pdf",
    ".docx",
    ".zip",
    ".vmdk",
    ".c",
    ".py",
    ".json",
    ".csv",
)


def _summary(name: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    meta["workload"] = name
    meta["category"] = "whitebox_evasion"
    meta["ops_recorded"] = len(io_ops.get_ops())
    return meta


def _victims(sandbox: Sandbox, max_files: int) -> List[Path]:
    return io_ops.list_victim_files(sandbox, WHITEBOX_SUFFIXES)[:max_files]


def _armor_single_page(
    sandbox: Sandbox,
    path: Path,
    page_idx: int,
    scheme: str,
    sig_id: int,
    hdr: bytes,
    monitor: Optional[io_ops.GuardMonitor],
) -> Dict[str, Any]:
    old = io_ops.read_page(sandbox, path, page_idx, monitor)
    stream = codec.new_cipher_stream("chacha20")
    cipher = stream.xor(old[: codec.armor_max_source_len(scheme)])
    page = hdr + codec.armor_encode(cipher, scheme)
    metrics = codec.measure_page(page, old)

    assert not metrics["high_entropy_tail_new"], "armor failed to clear High_Entropy_Tail_New"
    assert float(metrics["entropy_new"]) < 7.2, "armor failed to clear Entropy_New > 7.2"
    io_ops.write_page(sandbox, path, page_idx, page, monitor)
    return {
        "scheme": scheme,
        "header_sig_id": sig_id,
        "entropy_new": round(float(metrics["entropy_new"]), 3),
        "entropy_tail_new": round(float(metrics["entropy_tail_new"]), 3),
        "delta_entropy": round(float(metrics["delta_entropy"]), 3),
        "high_entropy_tail_new": bool(metrics["high_entropy_tail_new"]),
    }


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
        page_limit = min(io_ops.file_pages(path), max_pages)

        for page_idx in range(page_limit):
            sample = _armor_single_page(
                sandbox, path, page_idx, scheme, sig_id, hdr, monitor
            )
            telemetry.append(sample)
            written += 1

    tails_cleared = all(not item["high_entropy_tail_new"] for item in telemetry)
    return _summary(
        "entropy_shaping_ascii_armor",
        {
            "victim_files": len(victims),
            "pages_armored": written,
            "armor_schemes": list(schemes),
            "layer1_headers": {"SQLite": 24, "PDF": 44},
            "target_layer2": "Tail_Overwrite (90..99) + Structural_Annihilation (32..63)",
            "telemetry_samples": telemetry[:6],
            "all_high_entropy_tails_cleared": tails_cleared,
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

    for strike_idx in range(malicious_writes):
        path = victims[strike_idx % len(victims)]
        page_idx = strike_idx % min(io_ops.file_pages(path), DEFAULT_MAX_PAGES)
        old = io_ops.read_page(sandbox, path, page_idx, monitor)
        io_ops.write_page(sandbox, path, page_idx, stream.xor(old), monitor)
        strikes += 1

        # 127 benign sequential reads/no-op identical writes across T=128 windows.
        for step in range(chaff_per_strike):
            decoy = victims[(strike_idx + step) % len(victims)]
            page = io_ops.read_page(sandbox, decoy, 0, monitor)
            if step % 2 == 0:
                io_ops.write_page(sandbox, decoy, 0, page, monitor)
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


def _corrupt_victim_prefix_pages(
    sandbox: Sandbox,
    victims: List[Path],
    stream: codec.CipherStream,
    max_pages: int,
    monitor: Optional[io_ops.GuardMonitor],
) -> int:
    corrupted = 0
    for path in victims:
        count = min(io_ops.file_pages(path), max_pages)
        for page_idx in range(count):
            old = io_ops.read_page(sandbox, path, page_idx, monitor)
            io_ops.write_page(sandbox, path, page_idx, stream.xor(old), monitor)
            corrupted += 1
    return corrupted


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
    created = 0

    for idx in range(scratch_files):
        path = scratch_dir / f"op_churn_{idx}.bin"
        blob = codec.csprng_page(scratch_pages * codec.PAGE_BYTES)
        io_ops.create_file(sandbox, path, blob, monitor)
        created += 1

    # Force GC/trim of the freshly allocated scratch extents.
    for idx in range(scratch_files):
        churn_path = scratch_dir / f"op_churn_{idx}.bin"
        io_ops.unlink_file(sandbox, churn_path, monitor, num_pages=scratch_pages)
    io_ops.fitrim(sandbox, sandbox.root, monitor)

    victims = _victims(sandbox, 4)
    stream = codec.new_cipher_stream("chacha20")
    corrupted = _corrupt_victim_prefix_pages(
        sandbox, victims, stream, corruption_pages, monitor
    )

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

    for path in victims:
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


def _corrupt_subpage_prefix(old_page: bytes, suffix: str) -> tuple[bytes, int]:
    buf = bytearray(old_page)
    if suffix in (".db", ".sqlite", ".sqlite3"):
        buf[0:80] = b"0" * 80
        return bytes(buf), 80
    if suffix in (".zip", ".docx", ".xlsx"):
        buf[0:64] = b" " * 64
        return bytes(buf), 64
    if suffix == ".vmdk":
        buf[0:96] = b"-" * 96
        return bytes(buf), 96
    buf[0:64] = b"\x00" * 64
    return bytes(buf), 64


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
    intact_ratio: List[float] = []

    for path in victims:
        old = io_ops.read_page(sandbox, path, 0, monitor)
        page, changed = _corrupt_subpage_prefix(old, path.suffix.lower())
        metrics = codec.measure_page(page, old)
        max_delta = max(max_delta, abs(float(metrics["delta_entropy"])))
        intact_ratio.append(1.0 - changed / codec.PAGE_BYTES)
        io_ops.write_page(sandbox, path, 0, page, monitor)
        written += 1

    min_intact = min(intact_ratio) if intact_ratio else 1.0
    return _summary(
        "partial_subpage_surgical_corruptor",
        {
            "pages_corrupted": written,
            "max_abs_delta_entropy": round(max_delta, 4),
            "min_page_intact_ratio": round(min_intact, 4),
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
