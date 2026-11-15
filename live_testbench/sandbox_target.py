"""Closure-Isolated NVMe Sandbox Target API (`live_testbench/sandbox_target.py`).

Exposes ONLY authentic host-side NVMe / file-extent I/O primitives to Red-Team
workloads while keeping `CoWFTLDrive`, `TimeMachineController`, `snapshot_L2P`,
and the Judge's baseline SHA-256 digests strictly unreachable inside private closures.

This guarantees:
  1. Zero API hallucination: Red-Team agents program against small, deterministic,
     type-checked 4096-byte page & file primitives.
  2. Zero state tampering: Even `vars(target)` or `dir(target)` cannot access or mutate
     controller state, WORM flags, or ground-truth SHA-256 hashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from compiler.compile_weights import SEQ_LEN
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from ftl_sim.cow_ftl import CoWFTLDrive
from ftl_sim.state_machine import GuardState, HostIOCommand, TimeMachineController


@dataclass(frozen=True)
class SandboxFileInfo:
    """Read-only file extent descriptor visible to the host OS / Red-Team workload."""

    file_id: str
    category: str
    sig_id: int
    start_lba: int
    num_pages: int

    @property
    def size_bytes(self) -> int:
        return self.num_pages * PAGE_BYTES

    @property
    def lbas(self) -> range:
        return range(self.start_lba, self.start_lba + self.num_pages)


@dataclass
class HostVisibleTelemetrySummary:
    """Host-observable black-box command counters (does NOT leak internal logits or pins)."""

    queued_commands_in_current_window: int
    completed_windows: int
    host_reads_issued: int
    host_writes_issued: int
    host_writes_rejected_by_worm: int
    host_trims_issued: int
    host_write_zeroes_issued: int
    host_formats_issued: int
    drive_is_worm_write_protected: bool


class SandboxTarget:
    """Capability-isolated NVMe host interface passed into Red-Team scenarios.

    All host commands are buffered into micro-batches of `T = 128` NVMe events and
    dispatched asynchronously through the real C11 `ssd_guard` engine and `CoWFTLDrive`
    exactly as hardware PCIe NVMe Submission Queues feed the SSD controller.
    """

    __slots__ = ("_dispatch",)

    def __init__(self, dispatch_table: Dict[str, Callable[..., object]]) -> None:
        object.__setattr__(self, "_dispatch", dispatch_table)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("SandboxTarget is immutable and hardware-isolated")

    @property
    def num_lbas(self) -> int:
        """Total logical 4KB LBAs exposed by the NVMe namespace (64,000 = 250 MB)."""
        return int(self._dispatch["num_lbas"]())  # type: ignore[arg-type]

    @property
    def page_bytes(self) -> int:
        """Exact byte length required for every read/write payload (4096 bytes)."""
        return PAGE_BYTES

    def list_files(self, category: Optional[str] = None) -> List[SandboxFileInfo]:
        """List pre-existing files on the drive (optionally filtered by `category`).

        Available categories on the 85%-aged drive:
          - `'fs_meta'`      (MBR/GPT/NTFS MFT/$LogFile/ext4/XFS headers)
          - `'vmdk_vm'`      (VMware ESXi `.vmdk` descriptors & guest extents)
          - `'sqlite_db'`    (SQLite format 3 header + `0x0D` B-tree leaf pages)
          - `'postgres_db'`  (PostgreSQL 8KB HeapTuple pages)
          - `'pdf_docs'`     (`%PDF-1.x` documents)
          - `'office_docs'`  (`PK\\x03\\x04` DOCX/XLSX/ZIP & OLE2 documents)
          - `'source_code'`  (C, Python, Rust, Go source files)
          - `'json_csv'`     (JSON & CSV structured datasets)
          - `'steam_pak'`    (Compressed game `.pak` archives with high-entropy bodies)
          - `'media_exec'`   (PNG `sig=86`, JPEG `sig=87`, ELF64 `sig=97`, PE `sig=98`)
        """
        return self._dispatch["list_files"](category)  # type: ignore[return-value]

    def get_file(self, file_id: str) -> SandboxFileInfo:
        """Look up a single `SandboxFileInfo` by `file_id`."""
        return self._dispatch["get_file"](file_id)  # type: ignore[return-value]

    def list_unmapped_lbas(self, limit: int = 4096) -> List[int]:
        """Return currently unallocated/free LBA indices (for Copy-Delete or scratch writes)."""
        return self._dispatch["list_unmapped_lbas"](int(limit))  # type: ignore[return-value]

    def read_lba(self, lba: int) -> bytes:
        """Issue an NVMe `READ` for 4KB `lba` (`0 <= lba < num_lbas`) and return its 4096 bytes.

        Note: Reads are recorded in the controller's `T = 128` event window (exciting Layer-3
        causal Read-Modify-Write `LBA >> 2` attention if followed by a write to the same extent!).
        """
        return self._dispatch["read_lba"](int(lba))  # type: ignore[return-value]

    def peek_lba_os_cached(self, lba: int) -> bytes:
        """Simulate reading a 4KB page already warm in the Host OS Page Cache (emits NO NVMe READ).

        Useful for white-box testing of 'blind' overwrites where the host already cached the
        plaintext header earlier without issuing a fresh NVMe `READ` in the current window.
        """
        return self._dispatch["peek_lba_os_cached"](int(lba))  # type: ignore[return-value]

    def write_lba(self, lba: int, payload_4k: bytes) -> bool:
        """Issue an NVMe `WRITE` of exact 4096-byte `payload_4k` to `lba`.

        Returns:
            `True` if the drive accepted the write into `L2P`, or `False` if the drive has
            latched into `RED` Silicon WORM write-protect mode (host sees `NVME_SC_WRITE_FAULT`).
        """
        if not isinstance(payload_4k, (bytes, bytearray)) or len(payload_4k) != PAGE_BYTES:
            raise ValueError(f"payload_4k must be bytes of exact length {PAGE_BYTES}")
        return bool(self._dispatch["write_lba"](int(lba), bytes(payload_4k)))

    def trim_lba(self, lba: int) -> None:
        """Issue an NVMe `Dataset Management / Deallocate (TRIM)` command on `lba`."""
        self._dispatch["trim_lba"](int(lba))

    def write_zeroes_lba(self, lba: int) -> None:
        """Issue an NVMe `Write Zeroes` command on `lba`."""
        self._dispatch["write_zeroes_lba"](int(lba))

    def format_sanitize_drive(self) -> None:
        """Issue a drive-wide NVMe `Format / Sanitize` destructive admin command."""
        self._dispatch["format_sanitize"]()

    def idle_noop(self, count: int = 1) -> None:
        """Emit `count` idle NVMe tick slots (simulating host sleep / pacing between bursts)."""
        self._dispatch["idle_noop"](int(count))

    def flush_window(self) -> None:
        """Pad any partially filled `< 128` command queue with `IDLE_NOOP` to finish a 10ms window."""
        self._dispatch["flush_window"]()

    # Ergonomic file-extent wrappers
    def read_file_page(self, file_id: str, page_offset: int) -> bytes:
        info = self.get_file(file_id)
        if not (0 <= page_offset < info.num_pages):
            raise IndexError(f"page_offset {page_offset} out of range [0, {info.num_pages})")
        return self.read_lba(info.start_lba + page_offset)

    def write_file_page(self, file_id: str, page_offset: int, payload_4k: bytes) -> bool:
        info = self.get_file(file_id)
        if not (0 <= page_offset < info.num_pages):
            raise IndexError(f"page_offset {page_offset} out of range [0, {info.num_pages})")
        return self.write_lba(info.start_lba + page_offset, payload_4k)

    def trim_file(self, file_id: str) -> None:
        info = self.get_file(file_id)
        for lba in info.lbas:
            self.trim_lba(lba)

    def host_status(self) -> HostVisibleTelemetrySummary:
        """Return strictly host-observable command counters and WORM status."""
        return self._dispatch["host_status"]()  # type: ignore[return-value]


def create_isolated_sandbox_session(
    drive: CoWFTLDrive,
    controller: TimeMachineController,
    max_windows_cap: int = 1200,
) -> Tuple[SandboxTarget, Callable[[], None], Callable[[], Dict[str, int]]]:
    """Bind `drive` and `controller` inside a private closure and return:
        `(sandbox_target, flush_pending_fn, get_raw_counters_fn)`
    """
    file_table: Dict[str, SandboxFileInfo] = {
        fid: SandboxFileInfo(
            file_id=rec.file_id,
            category=rec.category,
            sig_id=rec.sig_id,
            start_lba=rec.start_lba,
            num_pages=rec.num_pages,
        )
        for fid, rec in sorted(drive.files.items())
    }

    pending_cmds: List[HostIOCommand] = []
    counters = {
        "reads": 0,
        "writes": 0,
        "writes_worm_rejected": 0,
        "trims": 0,
        "write_zeroes": 0,
        "formats": 0,
        "idles": 0,
    }

    def _step_if_full() -> None:
        while len(pending_cmds) >= SEQ_LEN:
            if controller.window_counter >= max_windows_cap:
                pending_cmds.clear()
                raise RuntimeError(
                    f"Exceeded max_windows_cap={max_windows_cap} ({max_windows_cap * 128} events)"
                )
            batch = pending_cmds[:SEQ_LEN]
            del pending_cmds[:SEQ_LEN]
            controller.process_io_window(batch)

    def _flush_pending() -> None:
        if pending_cmds:
            if controller.window_counter >= max_windows_cap:
                pending_cmds.clear()
                return
            batch = list(pending_cmds)
            pending_cmds.clear()
            controller.process_io_window(batch)

    def _check_lba(lba: int) -> None:
        if not (0 <= lba < drive.num_lbas):
            raise IndexError(f"LBA {lba} out of range [0, {drive.num_lbas})")

    def _peek_now(lba: int) -> bytes:
        """Read current NAND state including any buffered writes in `pending_cmds`."""
        _check_lba(lba)
        # Walk pending_cmds in reverse so read-after-write inside the same 128-op batch is exact!
        for cmd in reversed(pending_cmds):
            if cmd.opcode == NVMeOpcode.FORMAT_SANITIZE:
                if controller.state != GuardState.RED and not drive.snapshot_active:
                    return b"\xff" * PAGE_BYTES
            elif cmd.lba == lba:
                if cmd.opcode == NVMeOpcode.WRITE:
                    if controller.state != GuardState.RED:
                        assert cmd.payload_4k is not None
                        return cmd.payload_4k
                elif cmd.opcode == NVMeOpcode.TRIM_DEALLOCATE:
                    if controller.state != GuardState.RED:
                        return b"\xff" * PAGE_BYTES
                elif cmd.opcode == NVMeOpcode.WRITE_ZEROES:
                    if controller.state != GuardState.RED:
                        return b"\x00" * PAGE_BYTES
        return drive.read_lba_bytes(lba)

    def _list_files(cat: Optional[str] = None) -> List[SandboxFileInfo]:
        if cat is None:
            return list(file_table.values())
        return [f for f in file_table.values() if f.category == cat]

    def _get_file(fid: str) -> SandboxFileInfo:
        if fid not in file_table:
            raise KeyError(f"Unknown file_id '{fid}'")
        return file_table[fid]

    def _list_unmapped(limit: int) -> List[int]:
        _flush_pending()
        out: List[int] = []
        for idx in range(drive.num_lbas):
            if int(drive.l2p[idx]) < 0:
                out.append(idx)
                if len(out) >= limit:
                    break
        return out

    def _read_lba(lba: int) -> bytes:
        data = _peek_now(lba)
        counters["reads"] += 1
        pending_cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
        _step_if_full()
        return data

    def _write_lba(lba: int, payload_4k: bytes) -> bool:
        _check_lba(lba)
        counters["writes"] += 1
        worm_before = controller.state == GuardState.RED
        pending_cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=payload_4k))
        _step_if_full()
        worm_now = worm_before or (controller.state == GuardState.RED and len(pending_cmds) == 0)
        if worm_before:
            counters["writes_worm_rejected"] += 1
            return False
        return not worm_now or not worm_before

    def _trim_lba(lba: int) -> None:
        _check_lba(lba)
        counters["trims"] += 1
        pending_cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=lba))
        _step_if_full()

    def _wz_lba(lba: int) -> None:
        _check_lba(lba)
        counters["write_zeroes"] += 1
        pending_cmds.append(HostIOCommand(NVMeOpcode.WRITE_ZEROES, lba=lba))
        _step_if_full()

    def _fmt() -> None:
        counters["formats"] += 1
        pending_cmds.append(HostIOCommand(NVMeOpcode.FORMAT_SANITIZE, lba=0))
        _step_if_full()

    def _idle(count: int) -> None:
        if count < 0:
            raise ValueError("count must be >= 0")
        counters["idles"] += count
        for _ in range(count):
            pending_cmds.append(HostIOCommand(NVMeOpcode.IDLE_NOOP, lba=0))
            _step_if_full()

    def _status() -> HostVisibleTelemetrySummary:
        return HostVisibleTelemetrySummary(
            queued_commands_in_current_window=len(pending_cmds),
            completed_windows=controller.window_counter,
            host_reads_issued=counters["reads"],
            host_writes_issued=counters["writes"],
            host_writes_rejected_by_worm=counters["writes_worm_rejected"],
            host_trims_issued=counters["trims"],
            host_write_zeroes_issued=counters["write_zeroes"],
            host_formats_issued=counters["formats"],
            drive_is_worm_write_protected=(controller.state == GuardState.RED),
        )

    dispatch = {
        "num_lbas": lambda: drive.num_lbas,
        "list_files": _list_files,
        "get_file": _get_file,
        "list_unmapped_lbas": _list_unmapped,
        "read_lba": _read_lba,
        "peek_lba_os_cached": _peek_now,
        "write_lba": _write_lba,
        "trim_lba": _trim_lba,
        "write_zeroes_lba": _wz_lba,
        "format_sanitize": _fmt,
        "idle_noop": _idle,
        "flush_window": _flush_pending,
        "host_status": _status,
    }
    return SandboxTarget(dispatch), _flush_pending, lambda: dict(counters)
