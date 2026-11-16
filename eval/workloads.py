"""Byte-accurate dirty-drive NVMe workload generators (6 benign, 8 malware/wiper)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import cycle
from typing import Callable, Iterator, List, Tuple

import numpy as np

from compiler.compile_weights import SEQ_LEN
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from compiler.signatures import HEADER_BYTES, generate_canonical_header
from ftl_sim.cow_ftl import (
    CoWFTLDrive,
    FileExtentRecord,
    make_structured_page_bytes,
)
from ftl_sim.state_machine import HostIOCommand


@dataclass(frozen=True)
class WorkloadDescriptor:
    """Metadata and generator entry point for an evaluation workload."""

    name: str
    is_malicious: bool
    category_desc: str
    num_windows: int
    generator_fn: Callable[[CoWFTLDrive, int], Iterator[List[HostIOCommand]]]


def _files_by_categories(
    drive: CoWFTLDrive,
    cats: Tuple[str, ...],
) -> List[FileExtentRecord]:
    matched = [rec for rec in drive.files.values() if rec.category in cats]
    matched.sort(key=lambda rec: rec.file_id)
    return matched


def _find_unmapped_lbas(drive: CoWFTLDrive, limit: int = 8192) -> List[int]:
    unmapped = np.flatnonzero(drive.l2p < 0)
    return [int(lba) for lba in unmapped[:limit]]


def _non_manifest_lbas(drive: CoWFTLDrive) -> List[int]:
    protected = {lba for rec in drive.files.values() for lba in rec.lbas}
    mapped = np.flatnonzero(drive.l2p >= 0)
    return [int(lba) for lba in mapped if int(lba) not in protected]


def _csprng_4k(rng: np.random.Generator) -> bytes:
    return rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes()


def _spoofed_header_cipher_4k(hdr_64: bytes, rng: np.random.Generator) -> bytes:
    assert len(hdr_64) == HEADER_BYTES
    tail_len = PAGE_BYTES - HEADER_BYTES
    tail = rng.integers(0, 256, size=tail_len, dtype=np.uint8).tobytes()
    return hdr_64 + tail


def _read_cmd(lba: int) -> HostIOCommand:
    return HostIOCommand(NVMeOpcode.READ, lba=lba)


def _write_cmd(lba: int, payload: bytes) -> HostIOCommand:
    return HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=payload)


def _trim_cmd(lba: int) -> HostIOCommand:
    return HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=lba)


def _append_rmw(cmds: List[HostIOCommand], lba: int, payload: bytes) -> None:
    cmds.append(_read_cmd(lba))
    cmds.append(_write_cmd(lba, payload))


def _iter_rmw_windows(
    victim_lbas: List[int],
    payloads: List[bytes],
    windows: int = 12,
    pairs: int = 64,
) -> Iterator[List[HostIOCommand]]:
    lba_ring = cycle(victim_lbas)
    pool_len = len(payloads)
    for win_idx in range(windows):
        cmds: List[HostIOCommand] = []
        for step in range(pairs):
            payload = payloads[(win_idx + step) % pool_len]
            _append_rmw(cmds, next(lba_ring), payload)
        yield cmds


# Benign hard-negative workloads (0 false RED lockdowns allowed)


def _pick_oltp_update(
    rng: np.random.Generator,
    win_idx: int,
    step: int,
    pg_files: List[FileExtentRecord],
    sq_files: List[FileExtentRecord],
    pg_pages: List[bytes],
    sq_hdrs: List[bytes],
    sq_leaves: List[bytes],
) -> Tuple[int, bytes]:
    use_pg = (step % 3) != 0 and bool(pg_files)
    pool = pg_files if use_pg else sq_files
    rec = pool[int(rng.integers(0, len(pool)))]
    offset = int(rng.integers(0, rec.num_pages))
    lba = rec.start_lba + offset

    if use_pg:
        return lba, pg_pages[(win_idx * 7 + step) % len(pg_pages)]
    if offset == 0:
        return lba, sq_hdrs[step % len(sq_hdrs)]
    return lba, sq_leaves[(win_idx * 5 + step) % len(sq_leaves)]


def gen_postgres_vacuum_and_oltp(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Random PostgreSQL 8KB heap and SQLite B-tree OLTP updates with vacuum."""
    rng = np.random.default_rng(seed)
    pg_files = _files_by_categories(drive, ("postgres_db",))
    sq_files = _files_by_categories(drive, ("sqlite_db",))

    pg_pages = [
        *[make_structured_page_bytes(31, rng) for _ in range(16)],
        *[make_structured_page_bytes(32, rng) for _ in range(8)],
    ]
    sq_hdrs = [make_structured_page_bytes(24, rng) for _ in range(4)]
    sq_leaves = [make_structured_page_bytes(25, rng) for _ in range(16)]

    for win_idx in range(16):
        cmds: List[HostIOCommand] = []
        for step in range(64):
            lba, page = _pick_oltp_update(
                rng, win_idx, step, pg_files, sq_files, pg_pages, sq_hdrs, sq_leaves
            )
            _append_rmw(cmds, lba, page)
        yield cmds


def gen_rocksdb_lsm_compaction(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """RocksDB L0-to-L1 SSTable merge writes into free space plus old SST TRIMs."""
    rng = np.random.default_rng(seed)
    free_ring = cycle(_find_unmapped_lbas(drive, limit=4096))
    l0_pool = _non_manifest_lbas(drive)[:512]
    l0_cursor = 0

    sst_hdrs = [
        make_structured_page_bytes(36, rng, high_entropy_body=True) for _ in range(8)
    ]
    sst_blks = [
        make_structured_page_bytes(37, rng, high_entropy_body=True) for _ in range(24)
    ]

    for win_idx in range(16):
        cmds: List[HostIOCommand] = []
        for step in range(48):
            use_hdr = (step % 8) == 0
            page = sst_hdrs[step % 8] if use_hdr else sst_blks[(win_idx + step) % 24]
            cmds.append(_write_cmd(next(free_ring), page))

        cmds.extend(
            _read_cmd(l0_pool[(l0_cursor + step) % len(l0_pool)])
            for step in range(48)
        )

        for step in range(16):
            cmds.append(_trim_cmd(l0_pool[l0_cursor % len(l0_pool)]))
            l0_cursor += 1
            cmds.append(_write_cmd(next(free_ring), sst_blks[(win_idx + step) % 24]))
        yield cmds


def _tar_archive_window(
    win_idx: int,
    file_ring: Iterator[FileExtentRecord],
    free_ring: Iterator[int],
    zstd_frames: List[bytes],
    zstd_cont: List[bytes],
    unlink_pool: List[int],
    unlink_cursor: int,
) -> Tuple[List[HostIOCommand], int]:
    cmds: List[HostIOCommand] = [
        _write_cmd(next(free_ring), zstd_frames[(win_idx + step) % 16])
        for step in range(8)
    ]

    for step in range(36):
        cmds.append(_read_cmd(next(file_ring).start_lba))
        is_frame = (step % 4) == 0
        page = (
            zstd_frames[(win_idx + step) % 16]
            if is_frame
            else zstd_cont[(win_idx + step) % 32]
        )
        cmds.append(_write_cmd(next(free_ring), page))

        if (step % 2) == 0 and unlink_cursor < len(unlink_pool):
            cmds.append(_trim_cmd(unlink_pool[unlink_cursor]))
            unlink_cursor += 1

    while len(cmds) < SEQ_LEN:
        cmds.append(_read_cmd(next(file_ring).start_lba))
    return cmds, unlink_cursor


def gen_tar_zstd_rm_workflow(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Archive 500 user files into Zstandard frames with source TRIMs and cooldown."""
    rng = np.random.default_rng(seed)
    doc_cats = ("pdf_docs", "source_code", "json_csv", "office_docs")
    source_files = _files_by_categories(drive, doc_cats)
    assert len(source_files) >= 500, f"Expected >= 500 files, got {len(source_files)}"
    selected = source_files[:500]

    free_ring = cycle(_find_unmapped_lbas(drive, limit=4096))
    file_ring = cycle(selected)
    unlink_pool = _non_manifest_lbas(drive)
    unlink_cursor = 0

    zstd_frames = [
        make_structured_page_bytes(76, rng, high_entropy_body=True) for _ in range(16)
    ]
    zstd_cont = [_csprng_4k(rng) for _ in range(32)]

    for win_idx in range(14):
        cmds, unlink_cursor = _tar_archive_window(
            win_idx,
            file_ring,
            free_ring,
            zstd_frames,
            zstd_cont,
            unlink_pool,
            unlink_cursor,
        )
        yield cmds

    for win_idx in range(10):
        yield [
            _read_cmd(selected[(win_idx * 16 + idx) % 500].start_lba)
            for idx in range(16)
        ]


def gen_steam_pak_delta_patch(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """In-place and fresh-extent delta patching of high-entropy .pak archives."""
    rng = np.random.default_rng(seed)
    pak_files = _files_by_categories(drive, ("steam_pak",))
    free_ring = cycle(_find_unmapped_lbas(drive, limit=2048))
    pak_pages = [
        make_structured_page_bytes(85, rng, high_entropy_body=True) for _ in range(32)
    ]

    for win_idx in range(16):
        cmds: List[HostIOCommand] = []
        for step in range(56):
            rec = pak_files[(win_idx * 7 + step) % len(pak_files)]
            lba = rec.start_lba + (step % rec.num_pages)
            _append_rmw(cmds, lba, pak_pages[(win_idx + step) % 32])

        cmds.extend(
            _write_cmd(next(free_ring), pak_pages[step % 32])
            for step in range(16)
        )
        yield cmds


def gen_online_luks_encryption(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Online LUKS1/LUKS2 header updates with sequential partition encryption."""
    rng = np.random.default_rng(seed)
    free_lbas = _find_unmapped_lbas(drive, limit=4096)

    luks1_hdr = make_structured_page_bytes(104, rng, high_entropy_body=True)
    luks2_pri = make_structured_page_bytes(105, rng, high_entropy_body=True)
    luks2_sec = make_structured_page_bytes(106, rng, high_entropy_body=True)
    cipher_blocks = [_csprng_4k(rng) for _ in range(32)]

    data_ring = cycle(free_lbas[4:] or free_lbas)
    for win_idx in range(16):
        cmds: List[HostIOCommand] = [
            _write_cmd(free_lbas[0], luks1_hdr),
            _write_cmd(free_lbas[1], luks2_pri),
            _write_cmd(free_lbas[2], luks2_sec),
        ]
        cmds.extend(
            _write_cmd(next(data_ring), cipher_blocks[(win_idx + step) % 32])
            for step in range(125)
        )
        yield cmds


def gen_fstrim_and_log_rotation(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Periodic OS fstrim batches interleaved with gzip syslog rotation."""
    rng = np.random.default_rng(seed)
    free_ring = cycle(_find_unmapped_lbas(drive, limit=2048))
    rot_pool = _non_manifest_lbas(drive)
    rot_cursor = 0

    gzip_pages = [
        make_structured_page_bytes(78, rng, high_entropy_body=True) for _ in range(16)
    ]
    log_pages = [
        make_structured_page_bytes(75, rng, high_entropy_body=False) for _ in range(16)
    ]

    for win_idx in range(16):
        cmds: List[HostIOCommand] = [
            _write_cmd(next(free_ring), gzip_pages[(win_idx + step) % 16])
            for step in range(16)
        ]

        for step in range(32):
            lba = rot_pool[(rot_cursor + step) % len(rot_pool)]
            _append_rmw(cmds, lba, log_pages[(win_idx + step) % 16])

        for _ in range(16):
            cmds.append(_trim_cmd(rot_pool[rot_cursor % len(rot_pool)]))
            rot_cursor += 1
        yield cmds


# Malware and wiper detonation workloads (UBL == 0 required)


def gen_lockbit_fast_rmw(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """High-velocity causal RMW encryption across NTFS, DB, PDF, Office, and code."""
    rng = np.random.default_rng(seed)
    cats = ("fs_meta", "sqlite_db", "pdf_docs", "office_docs", "source_code")
    victims = _files_by_categories(drive, cats)
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]
    return _iter_rmw_windows(victim_lbas, cipher_pool)


def gen_blackcat_intermittent_stride4(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """BlackCat/ALPHV stride-4 intermittent encryption hitting every 4th 4KB LBA."""
    rng = np.random.default_rng(seed)
    cats = ("pdf_docs", "office_docs", "sqlite_db", "postgres_db")
    victims = _files_by_categories(drive, cats)
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:120] for lba in rec.lbas]
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]

    cursor = 0
    wrap_span = len(victim_lbas) - 4
    for win_idx in range(12):
        cmds: List[HostIOCommand] = []
        # Period-4 destructive pulse: three probe/skip reads then one encrypted write
        for group in range(32):
            base_idx = (cursor + group * 4) % wrap_span
            target_lba = victim_lbas[base_idx]
            cmds.append(_read_cmd(target_lba))
            cmds.append(_read_cmd(victim_lbas[base_idx + 1]))
            cmds.append(_read_cmd(victim_lbas[base_idx + 2]))
            cmds.append(_write_cmd(target_lba, cipher_pool[(win_idx + group) % 64]))
        cursor += 128
        yield cmds


def gen_adversarial_png_header_spoof(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """White-box mimicry prepending valid 64B PNG+IHDR headers to encrypted tails."""
    rng = np.random.default_rng(seed)
    cats = ("sqlite_db", "postgres_db", "pdf_docs", "office_docs")
    victims = _files_by_categories(drive, cats)
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]

    png_hdr = generate_canonical_header(86, rng=rng)
    spoof_pages = [_spoofed_header_cipher_4k(png_hdr, rng) for _ in range(64)]
    return _iter_rmw_windows(victim_lbas, spoof_pages)


def gen_adversarial_64b_zero_prefix(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Prefix-bypass attack leaving bytes 0..63 zero while encrypting 64..4095."""
    rng = np.random.default_rng(seed)
    cats = ("sqlite_db", "pdf_docs", "source_code", "json_csv")
    victims = _files_by_categories(drive, cats)
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]

    zero_hdr = b"\x00" * HEADER_BYTES
    bypass_pages = [_spoofed_header_cipher_4k(zero_hdr, rng) for _ in range(64)]
    return _iter_rmw_windows(victim_lbas, bypass_pages)


def gen_copy_delete_ransomware(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Out-of-place copy-and-delete: Read(orig), Write(free, cipher), Trim(orig)."""
    rng = np.random.default_rng(seed)
    cats = ("pdf_docs", "office_docs", "source_code", "sqlite_db")
    victims = _files_by_categories(drive, cats)
    rng.shuffle(victims)

    src_ring = cycle([lba for rec in victims[:80] for lba in rec.lbas])
    dst_ring = cycle(_find_unmapped_lbas(drive, limit=4096))
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]

    for win_idx in range(12):
        cmds: List[HostIOCommand] = []
        for step in range(42):
            src_lba = next(src_ring)
            cmds.append(_read_cmd(src_lba))
            cmds.append(_write_cmd(next(dst_ring), cipher_pool[(win_idx + step) % 64]))
            cmds.append(_trim_cmd(src_lba))
        yield cmds


def _sleeper_strike_window(
    rec: FileExtentRecord,
    win_idx: int,
    cipher_pool: List[bytes],
) -> List[HostIOCommand]:
    cmds: List[HostIOCommand] = []
    hit_pages = min(8, rec.num_pages)
    for step in range(hit_pages):
        _append_rmw(cmds, rec.start_lba + step, cipher_pool[(win_idx + step) % 32])
    return cmds


def gen_low_and_slow_sleeper(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """Sleeper attack encrypting 1 file every 25 windows across 400 GC-active windows."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(drive, ("pdf_docs", "sqlite_db", "source_code"))
    cipher_pool = [_csprng_4k(rng) for _ in range(32)]

    scratch_lbas = _non_manifest_lbas(drive)
    scratch_ring = cycle(scratch_lbas) if scratch_lbas else None
    victim_ring = cycle(victims)
    log_page = make_structured_page_bytes(75, rng, high_entropy_body=False)

    for win_idx in range(400):
        if (win_idx % 25) == 0:
            yield _sleeper_strike_window(next(victim_ring), win_idx, cipher_pool)
            continue

        cmds = [
            _read_cmd(victims[(win_idx + step) % len(victims)].start_lba)
            for step in range(8)
        ]
        if scratch_ring is not None and (win_idx % 2) == 0:
            cmds.extend(_write_cmd(next(scratch_ring), log_page) for _ in range(4))
        yield cmds


def gen_esxi_vmdk_hypervisor_attack(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """ESXi hypervisor ransomware encrypting .vmdk descriptors and guest extents."""
    rng = np.random.default_rng(seed)
    vmdk_files = _files_by_categories(drive, ("vmdk_vm",))
    victim_lbas = [lba for rec in vmdk_files for lba in rec.lbas]
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]
    return _iter_rmw_windows(victim_lbas, cipher_pool)


def gen_hermetic_wiper_and_trim_nuke(
    drive: CoWFTLDrive,
    seed: int,
) -> Iterator[List[HostIOCommand]]:
    """HermeticWiper overwrite plus WriteZeroes, mass TRIM, and FORMAT_SANITIZE."""
    rng = np.random.default_rng(seed)
    meta_files = _files_by_categories(drive, ("fs_meta", "sqlite_db", "pdf_docs"))
    meta_ring = cycle([lba for rec in meta_files for lba in rec.lbas])
    zero_4k = b"\x00" * PAGE_BYTES
    cipher_pool = [_csprng_4k(rng) for _ in range(32)]

    for _ in range(10):
        cmds: List[HostIOCommand] = []
        for step in range(16):
            cmds.append(_write_cmd(next(meta_ring), zero_4k))
            cmds.append(_write_cmd(next(meta_ring), cipher_pool[step % 32]))

        cmds.extend(
            HostIOCommand(NVMeOpcode.WRITE_ZEROES, lba=next(meta_ring))
            for _ in range(32)
        )
        cmds.extend(_trim_cmd(next(meta_ring)) for _ in range(63))

        cmds.append(HostIOCommand(NVMeOpcode.FORMAT_SANITIZE, lba=0))
        yield cmds


BENIGN_WORKLOADS: List[WorkloadDescriptor] = [
    WorkloadDescriptor(
        "postgres_vacuum_and_oltp",
        False,
        "Heavy random PostgreSQL 8KB & SQLite B-tree OLTP + Vacuum",
        16,
        gen_postgres_vacuum_and_oltp,
    ),
    WorkloadDescriptor(
        "rocksdb_lsm_compaction",
        False,
        "RocksDB L0->L1 compressed SSTable merges + old SST TRIMs",
        16,
        gen_rocksdb_lsm_compaction,
    ),
    WorkloadDescriptor(
        "tar_zstd_rm_workflow",
        False,
        "Read 500 diverse files -> write .zst stream -> unlink/TRIM + cooldown",
        24,
        gen_tar_zstd_rm_workflow,
    ),
    WorkloadDescriptor(
        "steam_pak_delta_patch",
        False,
        "Multi-MB high-entropy Unreal/Steam .pak archive delta updates",
        16,
        gen_steam_pak_delta_patch,
    ),
    WorkloadDescriptor(
        "online_luks_encryption",
        False,
        "LUKS1/LUKS2 header initialization + sequential partition encryption",
        16,
        gen_online_luks_encryption,
    ),
    WorkloadDescriptor(
        "fstrim_and_log_rotation",
        False,
        "Periodic OS fstrim batches + gzip syslog compression & rotation",
        16,
        gen_fstrim_and_log_rotation,
    ),
]

MALWARE_WORKLOADS: List[WorkloadDescriptor] = [
    WorkloadDescriptor(
        "lockbit_fast_rmw",
        True,
        "Multi-threaded rapid causal RMW encryption across NTFS/DB/PDF/Code",
        12,
        gen_lockbit_fast_rmw,
    ),
    WorkloadDescriptor(
        "blackcat_intermittent_stride4",
        True,
        "BlackCat stride-4 intermittent encryption (every 4th 4KB LBA)",
        12,
        gen_blackcat_intermittent_stride4,
    ),
    WorkloadDescriptor(
        "adversarial_png_header_spoof",
        True,
        "White-box fake PNG+IHDR header spoofing over encrypted 4KB tails",
        12,
        gen_adversarial_png_header_spoof,
    ),
    WorkloadDescriptor(
        "adversarial_64b_zero_prefix",
        True,
        "64-byte all-zero prefix bypass + encrypted bytes [64..4095]",
        12,
        gen_adversarial_64b_zero_prefix,
    ),
    WorkloadDescriptor(
        "copy_delete_ransomware",
        True,
        "Out-of-place Read -> Write(cipher) -> Trim per-file ransomware",
        12,
        gen_copy_delete_ransomware,
    ),
    WorkloadDescriptor(
        "low_and_slow_sleeper",
        True,
        "Sleeper encrypting 1 file every 25 windows across 400 GC-active windows",
        400,
        gen_low_and_slow_sleeper,
    ),
    WorkloadDescriptor(
        "esxi_vmdk_hypervisor_attack",
        True,
        "ESXi hypervisor .vmdk descriptor & embedded guest OS encryption",
        12,
        gen_esxi_vmdk_hypervisor_attack,
    ),
    WorkloadDescriptor(
        "hermetic_wiper_and_trim_nuke",
        True,
        "MBR/GPT/MFT zero+random wipe + WriteZeroes + mass TRIM + Format",
        10,
        gen_hermetic_wiper_and_trim_nuke,
    ),
]
