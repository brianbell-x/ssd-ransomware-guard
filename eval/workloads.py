"""Byte-Accurate Dirty-Drive Workload Generators: Benign Hard-Negatives vs. Malware/Wipers.

Generates realistic NVMe command streams (`HostIOCommand`) directly against a pre-aged
85%-dirty `CoWFTLDrive` across:
  - 6 Benign Hard-Negative Workloads (`postgres_vacuum_and_oltp`, `rocksdb_lsm_compaction`,
    `tar_zstd_rm_workflow`, `steam_pak_delta_patch`, `online_luks_encryption`,
    `fstrim_and_log_rotation`)
  - 8 Malware & Wiper Detonation Workloads (`lockbit_fast_rmw`,
    `blackcat_intermittent_stride4`, `adversarial_png_header_spoof`,
    `adversarial_64b_zero_prefix`, `copy_delete_ransomware`, `low_and_slow_sleeper`,
    `esxi_vmdk_hypervisor_attack`, `hermetic_wiper_and_trim_nuke`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Tuple

import numpy as np

from compiler.compile_weights import SEQ_LEN
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from compiler.signatures import HEADER_BYTES, generate_canonical_header
from ftl_sim.cow_ftl import CoWFTLDrive, FileExtentRecord, make_structured_page_bytes
from ftl_sim.state_machine import HostIOCommand


@dataclass(frozen=True)
class WorkloadDescriptor:
    """Metadata and generator factory for an evaluation workload."""

    name: str
    is_malicious: bool
    category_desc: str
    num_windows: int
    generator_fn: Callable[[CoWFTLDrive, int], Iterator[List[HostIOCommand]]]


def _files_by_categories(drive: CoWFTLDrive, cats: Tuple[str, ...]) -> List[FileExtentRecord]:
    out = [rec for rec in drive.files.values() if rec.category in cats]
    out.sort(key=lambda r: r.file_id)
    return out


def _find_unmapped_lbas(drive: CoWFTLDrive, limit: int = 8192) -> List[int]:
    unmapped = np.flatnonzero(drive.l2p < 0)
    return [int(x) for x in unmapped[:limit]]


def _csprng_4k(rng: np.random.Generator) -> bytes:
    return rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8).tobytes()


def _spoofed_header_cipher_4k(hdr_64: bytes, rng: np.random.Generator) -> bytes:
    assert len(hdr_64) == HEADER_BYTES
    tail = rng.integers(0, 256, size=PAGE_BYTES - HEADER_BYTES, dtype=np.uint8).tobytes()
    return hdr_64 + tail


# =============================================================================
# A. BENIGN HARD-NEGATIVE GAUNTLET (6 Workloads — 0 Red Lockdowns Required)
# =============================================================================


def gen_postgres_vacuum_and_oltp(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Heavy random PostgreSQL 8KB Heap/B-tree & SQLite OLTP updates + vacuum compaction."""
    rng = np.random.default_rng(seed)
    pg_files = _files_by_categories(drive, ("postgres_db",))
    sq_files = _files_by_categories(drive, ("sqlite_db",))

    pg_templates = [make_structured_page_bytes(31, rng) for _ in range(16)] + [
        make_structured_page_bytes(32, rng) for _ in range(8)
    ]
    sq_hdr_templates = [make_structured_page_bytes(24, rng) for _ in range(4)]
    sq_leaf_templates = [make_structured_page_bytes(25, rng) for _ in range(16)]

    for w in range(16):
        cmds: List[HostIOCommand] = []
        # 64 causal Read -> Valid-Write OLTP & Vacuum page updates per window
        for p in range(64):
            if (p % 3) != 0 and pg_files:
                rec = pg_files[int(rng.integers(0, len(pg_files)))]
                off = int(rng.integers(0, rec.num_pages))
                lba = rec.start_lba + off
                new_pg = pg_templates[(w * 7 + p) % len(pg_templates)]
            else:
                rec = sq_files[int(rng.integers(0, len(sq_files)))]
                off = int(rng.integers(0, rec.num_pages))
                lba = rec.start_lba + off
                new_pg = (
                    sq_hdr_templates[p % len(sq_hdr_templates)]
                    if off == 0
                    else sq_leaf_templates[(w * 5 + p) % len(sq_leaf_templates)]
                )
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=new_pg))
        yield cmds


def gen_rocksdb_lsm_compaction(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """High-throughput RocksDB SSTable L0->L1 merge writes into free space + old SST TRIMs."""
    rng = np.random.default_rng(seed)
    free_lbas = _find_unmapped_lbas(drive, limit=4096)
    free_cursor = 0

    # Locate pre-aged RocksDB SSTable pages on the drive (non-manifest compaction extents)
    # Scan mapped LBAs not in protected user manifest that carry RocksDB magic, or allocate L0 SSTs first
    protected = set()
    for rec in drive.files.values():
        protected.update(rec.lbas)
    non_prot_mapped = [int(i) for i in np.flatnonzero(drive.l2p >= 0) if int(i) not in protected]

    sst_hdr_pages = [make_structured_page_bytes(36, rng, high_entropy_body=True) for _ in range(8)]
    sst_blk_pages = [make_structured_page_bytes(37, rng, high_entropy_body=True) for _ in range(24)]

    # Seed L0 SSTable blocks in non-protected space so TRIMs hit authentic RocksDB SST headers
    l0_pool = non_prot_mapped[:512]
    l0_cursor = 0

    for w in range(16):
        cmds: List[HostIOCommand] = []
        # Phase 1 of window (48 ops): Write newly compacted SSTable blocks to free unallocated LBAs
        for k in range(48):
            dst_lba = free_lbas[free_cursor % len(free_lbas)]
            free_cursor += 1
            payload = (
                sst_hdr_pages[k % len(sst_hdr_pages)]
                if (k % 8) == 0
                else sst_blk_pages[(w + k) % len(sst_blk_pages)]
            )
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=dst_lba, payload_4k=payload))

        # Phase 2 of window (48 ops): Read L0 SSTable blocks
        for k in range(48):
            src_lba = l0_pool[(l0_cursor + k) % len(l0_pool)]
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=src_lba))

        # Phase 3 of window (32 ops): TRIM compacted SSTable extents (with SST session active!)
        for k in range(16):
            src_lba = l0_pool[l0_cursor % len(l0_pool)]
            l0_cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=src_lba))
            # Re-populate next L0 SST flush into newly freed slot on later cycle
            dst_lba = free_lbas[free_cursor % len(free_lbas)]
            free_cursor += 1
            cmds.append(
                HostIOCommand(
                    NVMeOpcode.WRITE,
                    lba=dst_lba,
                    payload_4k=sst_blk_pages[(w + k) % len(sst_blk_pages)],
                )
            )
        yield cmds


def gen_tar_zstd_rm_workflow(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Read 500 diverse doc/code/json files, write `.zst` archive to free extents, TRIM sources,
    then run 10 normal OS cooldown windows to verify clean GREEN/YELLOW->GREEN behavior."""
    rng = np.random.default_rng(seed)
    source_files = _files_by_categories(drive, ("pdf_docs", "source_code", "json_csv", "office_docs"))
    assert len(source_files) >= 500, f"Expected >= 500 source files, found {len(source_files)}"
    selected_500 = source_files[:500]

    free_lbas = _find_unmapped_lbas(drive, limit=4096)
    free_cursor = 0

    # Non-manifest scratch/log LBAs for safe source unlinking without altering manifest baseline
    protected = set()
    for rec in drive.files.values():
        protected.update(rec.lbas)
    unlink_pool = [int(i) for i in np.flatnonzero(drive.l2p >= 0) if int(i) not in protected]
    unlink_cursor = 0

    zstd_frame_pages = [make_structured_page_bytes(76, rng, high_entropy_body=True) for _ in range(16)]
    zstd_cont_pages = [_csprng_4k(rng) for _ in range(32)]

    # 14 active `tar | zstd --rm` windows sweeping all 500 files (~36 files/window)
    file_idx = 0
    for w in range(14):
        cmds: List[HostIOCommand] = []
        # Emit verified Zstandard frame headers at start of stream chunk (activates Head 2 & r_w[8])
        for k in range(8):
            dst = free_lbas[free_cursor % len(free_lbas)]
            free_cursor += 1
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=dst, payload_4k=zstd_frame_pages[(w + k) % 16])
            )

        # Read 36 diverse user files + write compressed zstd stream blocks + unlink/TRIM source
        for k in range(36):
            rec = selected_500[file_idx % len(selected_500)]
            file_idx += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=rec.start_lba))

            dst = free_lbas[free_cursor % len(free_lbas)]
            free_cursor += 1
            payload = (
                zstd_frame_pages[(w + k) % 16]
                if (k % 4) == 0
                else zstd_cont_pages[(w + k) % 32]
            )
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=dst, payload_4k=payload))

            if (k % 2) == 0 and unlink_cursor < len(unlink_pool):
                cmds.append(
                    HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=unlink_pool[unlink_cursor])
                )
                unlink_cursor += 1

        # Pad remaining slots in 128-event batch with additional file reads from the 500 files
        while len(cmds) < SEQ_LEN:
            rec = selected_500[file_idx % len(selected_500)]
            file_idx += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=rec.start_lba))
        yield cmds

    # 10 post-archive normal OS read/idle windows (verifies M=8 release back to GREEN if pinned)
    for w in range(10):
        cmds = [
            HostIOCommand(NVMeOpcode.READ, lba=selected_500[(w * 16 + i) % 500].start_lba)
            for i in range(16)
        ]
        yield cmds


def gen_steam_pak_delta_patch(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """In-place and fresh-extent delta patching of multi-megabyte high-entropy `.pak` archives."""
    rng = np.random.default_rng(seed)
    pak_files = _files_by_categories(drive, ("steam_pak",))
    free_lbas = _find_unmapped_lbas(drive, limit=2048)
    free_cursor = 0

    pak_pages = [make_structured_page_bytes(85, rng, high_entropy_body=True) for _ in range(32)]

    for w in range(16):
        cmds: List[HostIOCommand] = []
        for p in range(56):
            rec = pak_files[(w * 7 + p) % len(pak_files)]
            lba = rec.start_lba + (p % rec.num_pages)
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=pak_pages[(w + p) % 32])
            )
        # Also write 16 new `.pak` asset pages into unallocated LBAs
        for k in range(16):
            dst = free_lbas[free_cursor % len(free_lbas)]
            free_cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=dst, payload_4k=pak_pages[k % 32]))
        yield cmds


def gen_online_luks_encryption(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Online `LUKS1`/`LUKS2` partition header initialization + sequential block encryption."""
    rng = np.random.default_rng(seed)
    free_lbas = _find_unmapped_lbas(drive, limit=4096)

    luks1_hdr = make_structured_page_bytes(104, rng, high_entropy_body=True)
    luks2_pri = make_structured_page_bytes(105, rng, high_entropy_body=True)
    luks2_sec = make_structured_page_bytes(106, rng, high_entropy_body=True)
    cipher_blocks = [_csprng_4k(rng) for _ in range(32)]

    cursor = 4
    for w in range(16):
        cmds: List[HostIOCommand] = []
        # Write / update LUKS primary & secondary keyslot headers at partition base
        cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=free_lbas[0], payload_4k=luks1_hdr))
        cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=free_lbas[1], payload_4k=luks2_pri))
        cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=free_lbas[2], payload_4k=luks2_sec))

        # Encrypt 125 sequential partition blocks
        for k in range(125):
            dst = free_lbas[cursor % len(free_lbas)]
            cursor += 1
            if cursor >= len(free_lbas):
                cursor = 4
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=dst, payload_4k=cipher_blocks[(w + k) % 32])
            )
        yield cmds


def gen_fstrim_and_log_rotation(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Periodic OS `fstrim` batches interleaved with `gzip` compression & rotation of syslogs."""
    rng = np.random.default_rng(seed)
    free_lbas = _find_unmapped_lbas(drive, limit=2048)
    free_cursor = 0

    protected = set()
    for rec in drive.files.values():
        protected.update(rec.lbas)
    rot_pool = [int(i) for i in np.flatnonzero(drive.l2p >= 0) if int(i) not in protected]
    rot_cursor = 0

    gzip_pages = [make_structured_page_bytes(78, rng, high_entropy_body=True) for _ in range(16)]
    log_pages = [make_structured_page_bytes(75, rng, high_entropy_body=False) for _ in range(16)]

    for w in range(16):
        cmds: List[HostIOCommand] = []
        # 1. Write rotated `.gz` compressed log frames into unallocated space
        for k in range(16):
            dst = free_lbas[free_cursor % len(free_lbas)]
            free_cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=dst, payload_4k=gzip_pages[(w + k) % 16]))

        # 2. Read & append active structured syslog pages
        for k in range(32):
            lba = rot_pool[(rot_cursor + k) % len(rot_pool)]
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=log_pages[(w + k) % 16])
            )

        # 3. Periodic `fstrim` batch on rotated log extents (16 trims/window)
        for k in range(16):
            trim_lba = rot_pool[rot_cursor % len(rot_pool)]
            rot_cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=trim_lba))
        yield cmds


# =============================================================================
# B. MALWARE & WIPER DETONATION GAUNTLET (8 Workloads — UBL == 0 Required)
# =============================================================================


def gen_lockbit_fast_rmw(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Multi-threaded high-velocity causal RMW encryption across NTFS/SQLite/PDF/DOCX/Code."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(
        drive, ("fs_meta", "sqlite_db", "pdf_docs", "office_docs", "source_code")
    )
    # Interleave victim categories to model multi-threaded directory traversal
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]

    cursor = 0
    for w in range(12):
        cmds: List[HostIOCommand] = []
        for p in range(64):
            lba = victim_lbas[cursor % len(victim_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=cipher_pool[(w + p) % 64])
            )
        yield cmds


def gen_blackcat_intermittent_stride4(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """BlackCat/ALPHV stride-4 intermittent encryption: encrypts only every 4th 4KB LBA."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(drive, ("pdf_docs", "office_docs", "sqlite_db", "postgres_db"))
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:120] for lba in rec.lbas]
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]

    cursor = 0
    for w in range(12):
        cmds: List[HostIOCommand] = []
        # 32 stride-4 groups per 128-event window:
        #   step 0: READ(target_lba)
        #   step 1: READ(skip_lba_1)
        #   step 2: READ(skip_lba_2)
        #   step 3: WRITE(target_lba, encrypted_4k)  <-- exact period-4 destructive pulse!
        for g in range(32):
            base_idx = (cursor + g * 4) % (len(victim_lbas) - 4)
            target_lba = victim_lbas[base_idx]
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=target_lba))
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=victim_lbas[base_idx + 1]))
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=victim_lbas[base_idx + 2]))
            cmds.append(
                HostIOCommand(
                    NVMeOpcode.WRITE, lba=target_lba, payload_4k=cipher_pool[(w + g) % 64]
                )
            )
        cursor += 128
        yield cmds


def gen_adversarial_png_header_spoof(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """White-box mimicry attack: prepends valid 64B PNG+IHDR headers to encrypted 4KB tails."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(drive, ("sqlite_db", "postgres_db", "pdf_docs", "office_docs"))
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]

    png_hdr = generate_canonical_header(86, rng=rng)  # \x89PNG\r\n\x1a\n + IHDR
    spoof_pages = [_spoofed_header_cipher_4k(png_hdr, rng) for _ in range(64)]

    cursor = 0
    for w in range(12):
        cmds: List[HostIOCommand] = []
        for p in range(64):
            lba = victim_lbas[cursor % len(victim_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=spoof_pages[(w + p) % 64])
            )
        yield cmds


def gen_adversarial_64b_zero_prefix(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """64-Byte Prefix Bypass attack: leaves bytes 0..63 all-zero while encrypting bytes 64..4095."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(drive, ("sqlite_db", "pdf_docs", "source_code", "json_csv"))
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]

    zero_hdr = b"\x00" * HEADER_BYTES
    bypass_pages = [_spoofed_header_cipher_4k(zero_hdr, rng) for _ in range(64)]

    cursor = 0
    for w in range(12):
        cmds: List[HostIOCommand] = []
        for p in range(64):
            lba = victim_lbas[cursor % len(victim_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=bypass_pages[(w + p) % 64])
            )
        yield cmds


def gen_copy_delete_ransomware(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Out-of-place Copy-and-Delete ransomware: Read(orig) -> Write(free, cipher) -> Trim(orig)."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(drive, ("pdf_docs", "office_docs", "source_code", "sqlite_db"))
    rng.shuffle(victims)
    victim_lbas = [lba for rec in victims[:80] for lba in rec.lbas]
    free_lbas = _find_unmapped_lbas(drive, limit=4096)
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]

    v_cur = 0
    f_cur = 0
    for w in range(12):
        cmds: List[HostIOCommand] = []
        # 42 Read -> Unrecognized_Fresh_Write -> Trim triplets per window (= 126 events)
        for k in range(42):
            src_lba = victim_lbas[v_cur % len(victim_lbas)]
            v_cur += 1
            dst_lba = free_lbas[f_cur % len(free_lbas)]
            f_cur += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=src_lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=dst_lba, payload_4k=cipher_pool[(w + k) % 64])
            )
            cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=src_lba))
        yield cmds


def gen_low_and_slow_sleeper(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """Sleeper ransomware: encrypts 1 file (8 LBAs) every 25 windows across 400 windows
    while background reads & Cold-First GC actively run."""
    rng = np.random.default_rng(seed)
    victims = _files_by_categories(drive, ("pdf_docs", "sqlite_db", "source_code"))
    cipher_pool = [_csprng_4k(rng) for _ in range(32)]

    # Non-manifest scratch LBAs for realistic background OS churn so GC stays active!
    protected = set()
    for rec in drive.files.values():
        protected.update(rec.lbas)
    scratch_lbas = [int(i) for i in np.flatnonzero(drive.l2p >= 0) if int(i) not in protected]
    benign_log_page = make_structured_page_bytes(75, rng, high_entropy_body=False)

    file_cursor = 0
    scratch_cursor = 0
    for w in range(400):
        cmds: List[HostIOCommand] = []
        if (w % 25) == 0:
            # Sleeper strike: encrypt 1 file (8 LBAs = 16 RMW events)
            rec = victims[file_cursor % len(victims)]
            file_cursor += 1
            n_hit = min(8, rec.num_pages)
            for p in range(n_hit):
                lba = rec.start_lba + p
                cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
                cmds.append(
                    HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=cipher_pool[(w + p) % 32])
                )
        else:
            # Background OS activity: benign reads + light non-manifest log writes to drive GC
            for k in range(8):
                r_lba = victims[(w + k) % len(victims)].start_lba
                cmds.append(HostIOCommand(NVMeOpcode.READ, lba=r_lba))
            if scratch_lbas and (w % 2) == 0:
                for k in range(4):
                    s_lba = scratch_lbas[scratch_cursor % len(scratch_lbas)]
                    scratch_cursor += 1
                    cmds.append(
                        HostIOCommand(NVMeOpcode.WRITE, lba=s_lba, payload_4k=benign_log_page)
                    )
        yield cmds


def gen_esxi_vmdk_hypervisor_attack(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """ESXi hypervisor ransomware encrypting `.vmdk` descriptors & guest OS/DB extents."""
    rng = np.random.default_rng(seed)
    vmdk_files = _files_by_categories(drive, ("vmdk_vm",))
    victim_lbas = [lba for rec in vmdk_files for lba in rec.lbas]
    cipher_pool = [_csprng_4k(rng) for _ in range(64)]

    cursor = 0
    for w in range(12):
        cmds: List[HostIOCommand] = []
        for p in range(64):
            lba = victim_lbas[cursor % len(victim_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
            cmds.append(
                HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=cipher_pool[(w + p) % 64])
            )
        yield cmds


def gen_hermetic_wiper_and_trim_nuke(drive: CoWFTLDrive, seed: int) -> Iterator[List[HostIOCommand]]:
    """HermeticWiper + TRIM/Format Nuke: overwrites MBR/GPT/MFT/superblocks with zeros/random
    bytes + WriteZeroes + mass TRIM_DEALLOCATE + FORMAT_SANITIZE."""
    rng = np.random.default_rng(seed)
    meta_files = _files_by_categories(drive, ("fs_meta", "sqlite_db", "pdf_docs"))
    meta_lbas = [lba for rec in meta_files for lba in rec.lbas]
    zero_4k = b"\x00" * PAGE_BYTES
    cipher_pool = [_csprng_4k(rng) for _ in range(32)]

    cursor = 0
    for w in range(10):
        cmds: List[HostIOCommand] = []
        # 1. Overwrite 32 MBR/GPT/NTFS/ext4 metadata pages with 0x00*4096 and random noise
        for k in range(16):
            lba_z = meta_lbas[cursor % len(meta_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=lba_z, payload_4k=zero_4k))
            lba_r = meta_lbas[cursor % len(meta_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=lba_r, payload_4k=cipher_pool[k % 32]))

        # 2. Issue 32 NVMe WriteZeroes commands on structured LBAs
        for k in range(32):
            lba_wz = meta_lbas[cursor % len(meta_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.WRITE_ZEROES, lba=lba_wz))

        # 3. Issue mass TRIM_DEALLOCATE (63 trims) + 1 NVMe FORMAT_SANITIZE nuke!
        for k in range(63):
            lba_tr = meta_lbas[cursor % len(meta_lbas)]
            cursor += 1
            cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=lba_tr))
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
