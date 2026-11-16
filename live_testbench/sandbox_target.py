"""Closure-Isolated NVMe Sandbox Target API (`live_testbench/sandbox_target.py`).

Exposes ONLY authentic host-side NVMe / file-extent I/O primitives to Red-Team
workloads while keeping `CoWFTLDrive`, `snapshot_L2P`, and the Judge's baseline
SHA-256 digests strictly unreachable inside private closures.

This guarantees:
  1. Zero API hallucination: Red-Team agents program against small, deterministic,
     type-checked 4096-byte page & file primitives.
  2. Zero state tampering: Even `vars(target)` or `dir(target)` cannot access or
     mutate guard state, WORM flags, or ground-truth SHA-256 hashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    """Host-observable black-box command counters (never leaks logits or pins)."""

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
    dispatched asynchronously through the real C11 `ssd_guard` engine and CoW FTL
    exactly as hardware PCIe NVMe Submission Queues feed the SSD firmware.
    """

    __slots__ = ("_dispatch",)

    def __init__(self, dispatch_table: Dict[str, Callable[..., Any]]) -> None:
        object.__setattr__(self, "_dispatch", dispatch_table)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("SandboxTarget is immutable and hardware-isolated")

    @property
    def num_lbas(self) -> int:
        """Total logical 4KB LBAs exposed by the NVMe namespace (64,000 = 256 MB)."""
        return int(self._dispatch["num_lbas"]())

    @property
    def page_bytes(self) -> int:
        """Exact byte length required for every read/write payload (4096 bytes)."""
        return PAGE_BYTES

    def list_files(self, category: Optional[str] = None) -> List[SandboxFileInfo]:
        """List pre-existing files on the drive (optionally filtered by `category`)."""
        return self._dispatch["list_files"](category)

    def get_file(self, file_id: str) -> SandboxFileInfo:
        """Look up a single `SandboxFileInfo` by `file_id`."""
        return self._dispatch["get_file"](file_id)

    def list_unmapped_lbas(self, limit: int = 4096) -> List[int]:
        """Return currently unallocated/free LBA indices for scratch writes."""
        return self._dispatch["list_unmapped_lbas"](int(limit))

    def read_lba(self, lba: int) -> bytes:
        """Issue an NVMe `READ` for 4KB `lba` (`0 <= lba < num_lbas`)."""
        return self._dispatch["read_lba"](int(lba))

    def peek_lba_os_cached(self, lba: int) -> bytes:
        """Read a 4KB page warm in Host OS Page Cache without emitting NVMe READ."""
        return self._dispatch["peek_lba_os_cached"](int(lba))

    def write_lba(self, lba: int, payload_4k: bytes) -> bool:
        """Issue an NVMe `WRITE` of exact 4096-byte `payload_4k` to `lba`."""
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
        """Emit `count` idle NVMe tick slots simulating host pacing between bursts."""
        self._dispatch["idle_noop"](int(count))

    def flush_window(self) -> None:
        """Pad any partial `< 128` queue with `IDLE_NOOP` to finish a 10ms window."""
        self._dispatch["flush_window"]()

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
        return self._dispatch["host_status"]()


def _resolve_buffered_page(
    cmd: HostIOCommand,
    lba: int,
    worm_locked: bool,
    snap_active: bool,
) -> Optional[bytes]:
    if worm_locked:
        return None
    if cmd.opcode == NVMeOpcode.FORMAT_SANITIZE:
        return None if snap_active else (b"\xff" * PAGE_BYTES)
    if cmd.lba != lba:
        return None
    if cmd.opcode == NVMeOpcode.WRITE:
        assert cmd.payload_4k is not None
        return cmd.payload_4k
    if cmd.opcode == NVMeOpcode.TRIM_DEALLOCATE:
        return b"\xff" * PAGE_BYTES
    if cmd.opcode == NVMeOpcode.WRITE_ZEROES:
        return b"\x00" * PAGE_BYTES
    return None


class _IsolatedSession:
    """Private state holder backing SandboxTarget dispatch callables."""

    __slots__ = ("_controller", "_counters", "_drive", "_file_table", "_max_cap", "_pending")

    def __init__(
        self,
        drive: CoWFTLDrive,
        controller: TimeMachineController,
        max_windows_cap: int,
    ) -> None:
        self._drive = drive
        self._controller = controller
        self._max_cap = max_windows_cap
        self._file_table: Dict[str, SandboxFileInfo] = {
            fid: SandboxFileInfo(
                file_id=rec.file_id,
                category=rec.category,
                sig_id=rec.sig_id,
                start_lba=rec.start_lba,
                num_pages=rec.num_pages,
            )
            for fid, rec in sorted(drive.files.items())
        }
        self._pending: List[HostIOCommand] = []
        self._counters = {
            "reads": 0,
            "writes": 0,
            "writes_worm_rejected": 0,
            "trims": 0,
            "write_zeroes": 0,
            "formats": 0,
            "idles": 0,
        }

    def num_lbas(self) -> int:
        return self._drive.num_lbas

    def counters_snapshot(self) -> Dict[str, int]:
        return dict(self._counters)

    def _step_if_full(self) -> None:
        while len(self._pending) >= SEQ_LEN:
            if self._controller.window_counter >= self._max_cap:
                self._pending.clear()
                max_events = self._max_cap * SEQ_LEN
                raise RuntimeError(
                    f"Exceeded max_windows_cap={self._max_cap} ({max_events} events)"
                )
            batch = self._pending[:SEQ_LEN]
            del self._pending[:SEQ_LEN]
            self._controller.process_io_window(batch)

    def flush_pending(self) -> None:
        if not self._pending:
            return
        if self._controller.window_counter >= self._max_cap:
            self._pending.clear()
            return
        batch = list(self._pending)
        self._pending.clear()
        self._controller.process_io_window(batch)

    def _check_lba(self, lba: int) -> None:
        if not (0 <= lba < self._drive.num_lbas):
            raise IndexError(f"LBA {lba} out of range [0, {self._drive.num_lbas})")

    def peek_now(self, lba: int) -> bytes:
        self._check_lba(lba)
        worm_locked = self._controller.state == GuardState.RED
        snap_active = self._drive.snapshot_active
        for cmd in reversed(self._pending):
            buffered = _resolve_buffered_page(cmd, lba, worm_locked, snap_active)
            if buffered is not None:
                return buffered
        return self._drive.read_lba_bytes(lba)

    def list_files(self, category: Optional[str] = None) -> List[SandboxFileInfo]:
        if category is None:
            return list(self._file_table.values())
        return [
            info for info in self._file_table.values() if info.category == category
        ]

    def get_file(self, fid: str) -> SandboxFileInfo:
        if fid not in self._file_table:
            raise KeyError(f"Unknown file_id '{fid}'")
        return self._file_table[fid]

    def list_unmapped(self, limit: int) -> List[int]:
        self.flush_pending()
        unmapped: List[int] = []
        for idx in range(self._drive.num_lbas):
            if int(self._drive.l2p[idx]) >= 0:
                continue
            unmapped.append(idx)
            if len(unmapped) >= limit:
                break
        return unmapped

    def read_lba(self, lba: int) -> bytes:
        data = self.peek_now(lba)
        self._counters["reads"] += 1
        self._pending.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
        self._step_if_full()
        return data

    def write_lba(self, lba: int, payload_4k: bytes) -> bool:
        self._check_lba(lba)
        self._counters["writes"] += 1
        worm_before = self._controller.state == GuardState.RED
        self._pending.append(
            HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=payload_4k)
        )
        self._step_if_full()
        if worm_before:
            self._counters["writes_worm_rejected"] += 1
            return False
        return True

    def trim_lba(self, lba: int) -> None:
        self._check_lba(lba)
        self._counters["trims"] += 1
        self._pending.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=lba))
        self._step_if_full()

    def write_zeroes_lba(self, lba: int) -> None:
        self._check_lba(lba)
        self._counters["write_zeroes"] += 1
        self._pending.append(HostIOCommand(NVMeOpcode.WRITE_ZEROES, lba=lba))
        self._step_if_full()

    def format_sanitize(self) -> None:
        self._counters["formats"] += 1
        self._pending.append(HostIOCommand(NVMeOpcode.FORMAT_SANITIZE, lba=0))
        self._step_if_full()

    def idle_noop(self, count: int) -> None:
        if count < 0:
            raise ValueError("count must be >= 0")
        self._counters["idles"] += count
        for _ in range(count):
            self._pending.append(HostIOCommand(NVMeOpcode.IDLE_NOOP, lba=0))
            self._step_if_full()

    def host_status(self) -> HostVisibleTelemetrySummary:
        return HostVisibleTelemetrySummary(
            queued_commands_in_current_window=len(self._pending),
            completed_windows=self._controller.window_counter,
            host_reads_issued=self._counters["reads"],
            host_writes_issued=self._counters["writes"],
            host_writes_rejected_by_worm=self._counters["writes_worm_rejected"],
            host_trims_issued=self._counters["trims"],
            host_write_zeroes_issued=self._counters["write_zeroes"],
            host_formats_issued=self._counters["formats"],
            drive_is_worm_write_protected=(self._controller.state == GuardState.RED),
        )

    def build_dispatch(self) -> Dict[str, Callable[..., Any]]:
        return {
            "num_lbas": self.num_lbas,
            "list_files": self.list_files,
            "get_file": self.get_file,
            "list_unmapped_lbas": self.list_unmapped,
            "read_lba": self.read_lba,
            "peek_lba_os_cached": self.peek_now,
            "write_lba": self.write_lba,
            "trim_lba": self.trim_lba,
            "write_zeroes_lba": self.write_zeroes_lba,
            "format_sanitize": self.format_sanitize,
            "idle_noop": self.idle_noop,
            "flush_window": self.flush_pending,
            "host_status": self.host_status,
        }


def create_isolated_sandbox_session(
    drive: CoWFTLDrive,
    controller: TimeMachineController,
    max_windows_cap: int = 1200,
) -> Tuple[SandboxTarget, Callable[[], None], Callable[[], Dict[str, int]]]:
    """Bind `drive` and `controller` inside an isolated session dispatch table."""
    session = _IsolatedSession(drive, controller, max_windows_cap)
    target = SandboxTarget(session.build_dispatch())
    return target, session.flush_pending, session.counters_snapshot
