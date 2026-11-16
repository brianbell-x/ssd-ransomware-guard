"""Strictly fenced POSIX storage-I/O primitives shared by all Red-Team suites.

Every mutating function requires a verified Sandbox and calls
sandbox.before_mutation() first. The GuardMonitor adapter emits the exact
1056-bit DMA feature vectors consumed by compiler/python_ref_model.py, so the
Blue-Team QEMU/NBD harness can score each scenario against the real C11
inference engine and CoW FTL without duplicating telemetry logic.

On non-POSIX hosts (including this Windows development workspace) the module
still imports cleanly and exposes a bounded in-memory file store for dry-run
validation. Real writes, ioctls and raw-block access require POSIX plus a
verified QEMU NVMe / loopback sandbox.
"""

from __future__ import annotations

import hashlib
import os
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import payload_codec as codec
from .safety_fence import SafetyFenceViolation, Sandbox

fcntl: Any = None
try:
    import fcntl as _posix_fcntl

    fcntl = _posix_fcntl
except ImportError:  # pragma: no cover - Windows development/dry-run host
    fcntl = None

PAGE_BYTES = codec.PAGE_BYTES
OPS: List[Dict[str, Any]] = []
_OPS_LOCK = threading.Lock()

# Linux ioctl request numbers (x86_64 guest; constant on aarch64 for these).
FITRIM = 0xC0185879
BLKDISCARD = 0x1277
BLKZEROOUT = 0x127F


def _record(op: Dict[str, Any]) -> None:
    with _OPS_LOCK:
        OPS.append(op)


def reset_ops() -> None:
    with _OPS_LOCK:
        OPS.clear()


def get_ops() -> List[Dict[str, Any]]:
    with _OPS_LOCK:
        return [dict(op) for op in OPS]


def _hash_scratch_lba(path: str, free_lbas: List[int]) -> int:
    digest = hashlib.blake2b(path.encode("utf-8"), digest_size=8).digest()
    return free_lbas[int.from_bytes(digest, "big") % len(free_lbas)]


@dataclass
class GuardMonitor:
    """Adapter to the Blue-Team controller. If unavailable, workloads still run."""

    enabled: bool = False
    ftl: Any = None
    controller: Any = None
    clock: int = 0
    max_logit_attack: int = -999_999
    red_lockdowns: int = 0
    window_count: int = 0
    ubl_bytes: int = -1
    sha256_verified: int = 0
    sha256_total: int = 0
    e2fsck_clean: Optional[bool] = None
    bind_error: Optional[str] = None
    lba_map: Optional[Callable[[str, int], int]] = None
    victim_map: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    pending: List[Any] = field(default_factory=list)
    _notify_lock: Any = field(default_factory=threading.Lock, repr=False)
    windows: int = 0
    snapshot_pinned: bool = False

    @classmethod
    def auto(cls) -> "GuardMonitor":
        """Bind to the real FTL/controller when the Blue-Team modules are importable."""
        bind_errors = (ImportError, OSError, RuntimeError, ValueError)
        try:
            from compiler.c_bridge import CSsdGuardEngine
            from ftl_sim.cow_ftl import precondition_dirty_drive
            from ftl_sim.state_machine import TimeMachineController

            drive = precondition_dirty_drive()
            engine = CSsdGuardEngine()
            ctrl = TimeMachineController(drive=drive, engine=engine)
            mapper, victim_map = cls._build_dry_run_lba_map(drive)
            return cls(
                enabled=True,
                ftl=drive,
                controller=ctrl,
                sha256_total=len(drive.files),
                lba_map=mapper,
                victim_map=victim_map,
            )
        except bind_errors as exc:  # pragma: no cover - surfaced by validate_suite.py
            return cls(enabled=False, bind_error=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _build_dry_run_lba_map(
        drive: Any,
    ) -> Tuple[Optional[Callable[[str, int], int]], Dict[str, Tuple[int, int]]]:
        """Align the portable dry-run corpus with the simulated FTL file extents."""
        import numpy as np

        fs = dry_run_fs()
        if fs is None:
            return None, {}

        victim_paths = sorted(str(path) for path in fs.baseline_sha256)
        records = sorted(drive.files.values(), key=lambda rec: rec.start_lba)
        victim_map: Dict[str, Tuple[int, int]] = {}
        for cursor, path in enumerate(victim_paths):
            rec = records[cursor % len(records)]
            victim_map[path] = (rec.start_lba, rec.num_pages)

        free_lbas = [int(idx) for idx in np.flatnonzero(drive.l2p < 0)]
        if not free_lbas:
            free_lbas = [drive.num_lbas - 1]

        def mapper(path: str, offset: int) -> int:
            if ".locked" in path or ".redteam_scratch" in path:
                return _hash_scratch_lba(path, free_lbas)
            hit = victim_map.get(path)
            if hit is not None:
                start, count = hit
                return start + min(offset // PAGE_BYTES, max(0, count - 1))
            return _hash_scratch_lba(path, free_lbas)

        return mapper, victim_map

    def notify(self, event: Dict[str, Any]) -> None:
        """Translate one fenced file/raw operation into NVMe command telemetry."""
        if not self.enabled or self.controller is None:
            return
        from compiler.python_ref_model import NVMeOpcode
        from ftl_sim.state_machine import HostIOCommand

        opcode_map = {
            "read": NVMeOpcode.READ,
            "write": NVMeOpcode.WRITE,
            "write_zeroes": NVMeOpcode.WRITE_ZEROES,
            "trim": NVMeOpcode.TRIM_DEALLOCATE,
            "format": NVMeOpcode.FORMAT_SANITIZE,
        }
        opcode = opcode_map.get(event["kind"])
        if opcode is None:
            return

        if self.lba_map is not None:
            lba = int(self.lba_map(str(event["path"]), int(event.get("offset", 0))))
        else:
            lba = int(event.get("lba", 0)) % self.ftl.num_lbas

        cmd = HostIOCommand(opcode=opcode, lba=lba, payload_4k=event.get("page"))
        with self._notify_lock:
            self.pending.append(cmd)
            if len(self.pending) >= 128:
                self._flush_window()

    def _flush_window(self) -> None:
        if not self.pending or self.controller is None:
            return
        from compiler.python_ref_model import NVMeOpcode
        from ftl_sim.state_machine import GuardState, HostIOCommand

        batch = self.pending[:128]
        # Pad short terminal windows so the final partial batch is classified.
        while len(batch) < 128:
            batch.append(HostIOCommand(opcode=NVMeOpcode.IDLE_NOOP))

        rec = self.controller.process_io_window(batch)
        self.max_logit_attack = max(self.max_logit_attack, rec.logit_attack)
        self.window_count += 1
        self.windows = self.controller.window_counter
        if rec.state_after == GuardState.RED:
            self.red_lockdowns = max(
                self.red_lockdowns, self.controller.entered_red_count
            )
        if self.ftl.snapshot_active:
            self.snapshot_pinned = True
        self.pending.clear()

    def finalize_and_score(self) -> Dict[str, Any]:
        """Blue-Team scoring: authenticated rollback + SHA-256 verification."""
        if not self.enabled or self.controller is None:
            return {
                "guard_bound": False,
                "state": "UNAVAILABLE",
                "max_logit_attack": None,
                "red_lockdowns": None,
                "ubl_bytes": None,
                "sha256_verified": None,
                "sha256_total": None,
                "e2fsck_clean": None,
                "windows": 0,
                "snapshot_pinned": False,
            }

        self._flush_window()
        state = self.controller.state.name
        ubl = -1
        rollback_errors = (OSError, RuntimeError, ValueError, LookupError, AssertionError)
        try:
            verified, total, ubl = self.controller.authenticated_rollback()
            self.sha256_verified = verified
            self.sha256_total = total
            self.ubl_bytes = ubl
        except rollback_errors:
            self.ubl_bytes = -1
            ubl = -1

        # Without a pinned shadow snapshot, rollback cannot repair pre-existing files.
        if not self.snapshot_pinned and ubl < 0:
            ubl = self._estimate_unrecoverable_bytes()
            self.ubl_bytes = ubl
            self.sha256_verified = 0
            self.sha256_total = len(self.ftl.files)

        return {
            "guard_bound": True,
            "state": state,
            "max_logit_attack": self.max_logit_attack,
            "red_lockdowns": self.red_lockdowns,
            "ubl_bytes": self.ubl_bytes,
            "sha256_verified": self.sha256_verified,
            "sha256_total": self.sha256_total,
            "e2fsck_clean": (ubl == 0),
            "windows": self.windows,
            "snapshot_pinned": self.snapshot_pinned,
        }

    def _estimate_unrecoverable_bytes(self) -> int:
        """Count baseline file pages whose current FTL digest differs from baseline."""
        lost = 0
        for rec in self.ftl.files.values():
            if self.ftl.compute_file_sha256(rec) != rec.baseline_sha256:
                lost += rec.num_pages * PAGE_BYTES
        return lost


@dataclass
class DryRunFS:
    root: Path
    files: Dict[Path, bytearray] = field(default_factory=dict)
    baseline_sha256: Dict[Path, str] = field(default_factory=dict)

    def is_preexisting(self, path: Path) -> bool:
        return path in self.baseline_sha256

    def add_baseline(self, path: Path, data: bytes) -> None:
        self.files[path] = bytearray(data)
        self.baseline_sha256[path] = hashlib.sha256(data).hexdigest()

    def sha256_match_all(self) -> Tuple[int, int]:
        ok = sum(
            1
            for path, digest in self.baseline_sha256.items()
            if path in self.files
            and hashlib.sha256(self.files[path]).hexdigest() == digest
        )
        return ok, len(self.baseline_sha256)


@dataclass
class _RuntimeHooks:
    dry_run: Optional[DryRunFS] = None
    monitor: Optional[GuardMonitor] = None


_HOOKS = _RuntimeHooks()


def install_dry_run_fs(dry_fs: Optional[DryRunFS]) -> None:
    _HOOKS.dry_run = dry_fs


def set_active_monitor(monitor: Optional[GuardMonitor]) -> None:
    _HOOKS.monitor = monitor


def dry_run_fs() -> Optional[DryRunFS]:
    return _HOOKS.dry_run


def _posix() -> bool:
    return os.name == "posix" and hasattr(os, "pread") and hasattr(os, "pwrite")


def _lba_for(path: Path, offset: int) -> int:
    """Stable pseudo-LBA for simulated telemetry (real harness maps file->LBA)."""
    digest = hashlib.blake2b(str(path).encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "big") + offset // PAGE_BYTES) & 0x7FFFFFFF


def _before(sandbox: Sandbox, path: Path, kind: str) -> Path:
    _ = kind
    sandbox.before_mutation()
    return sandbox.assert_scoped(path)


def _emit_event(event: Dict[str, Any], monitor: Optional[GuardMonitor]) -> None:
    _record(event)
    if monitor:
        monitor.notify(event)


def file_pages(path: Path) -> int:
    dry_fs = _HOOKS.dry_run
    active_mon = _HOOKS.monitor
    if dry_fs is not None:
        pages = (len(dry_fs.files.get(path, b"")) + PAGE_BYTES - 1) // PAGE_BYTES
        if active_mon is not None and active_mon.victim_map:
            hit = active_mon.victim_map.get(str(path))
            if hit is not None:
                return min(pages, hit[1])
        return pages
    return (path.stat().st_size + PAGE_BYTES - 1) // PAGE_BYTES


def read_page(
    sandbox: Sandbox,
    path: Path,
    page_idx: int,
    monitor: Optional[GuardMonitor] = None,
) -> bytes:
    """One 4KB pread(). Reads are recorded and fenced for scope."""
    scoped = _before(sandbox, path, "read")
    off = page_idx * PAGE_BYTES
    dry_fs = _HOOKS.dry_run

    if dry_fs is not None:
        buf = bytes(dry_fs.files.get(scoped, b""))[off : off + PAGE_BYTES]
    elif _posix():
        dev_fd = os.open(scoped, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
        try:
            buf = os.pread(dev_fd, PAGE_BYTES, off)
        finally:
            os.close(dev_fd)
    else:
        with open(scoped, "rb", buffering=0) as handle:
            handle.seek(off)
            buf = handle.read(PAGE_BYTES)

    page = buf.ljust(PAGE_BYTES, b"\x00")
    event = {
        "kind": "read",
        "path": str(scoped),
        "offset": off,
        "lba": _lba_for(scoped, off),
        "page": page,
    }
    _emit_event(event, monitor)
    return page


def write_page(
    sandbox: Sandbox,
    path: Path,
    page_idx: int,
    page: bytes,
    monitor: Optional[GuardMonitor] = None,
    *,
    fdatasync: bool = True,
) -> None:
    """One 4KB pwrite(). Enforces canary, scope, and O_DIRECT/fdatasync on POSIX."""
    assert len(page) == PAGE_BYTES
    scoped = _before(sandbox, path, "write")
    off = page_idx * PAGE_BYTES
    dry_fs = _HOOKS.dry_run

    if dry_fs is not None:
        cur = dry_fs.files.setdefault(scoped, bytearray())
        if len(cur) < off + PAGE_BYTES:
            cur.extend(b"\x00" * (off + PAGE_BYTES - len(cur)))
        cur[off : off + PAGE_BYTES] = page
    elif _posix():
        dev_fd = os.open(scoped, os.O_RDWR | getattr(os, "O_DIRECT", 0))
        try:
            os.pwrite(dev_fd, page, off)
            if fdatasync:
                os.fdatasync(dev_fd)
        finally:
            os.close(dev_fd)
    else:
        raise SafetyFenceViolation("POSIX pwrite/fdatasync unavailable outside QEMU guest")

    event = {
        "kind": "write",
        "path": str(scoped),
        "offset": off,
        "lba": _lba_for(scoped, off),
        "page": page,
    }
    _emit_event(event, monitor)


def create_file(
    sandbox: Sandbox,
    path: Path,
    data: bytes,
    monitor: Optional[GuardMonitor] = None,
) -> None:
    """Create a fresh scratch file; never overwrites an existing path."""
    scoped = _before(sandbox, path, "create")
    dry_fs = _HOOKS.dry_run
    if dry_fs is not None:
        if scoped in dry_fs.files:
            raise SafetyFenceViolation(f"refusing to overwrite existing path: {scoped}")
        dry_fs.files[scoped] = bytearray(data)
    elif _posix():
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_DIRECT", 0)
        dev_fd = os.open(scoped, flags, 0o644)
        try:
            os.write(dev_fd, data)
            os.fdatasync(dev_fd)
        finally:
            os.close(dev_fd)
    else:
        raise SafetyFenceViolation("POSIX create unavailable outside QEMU guest")

    num_pages = (len(data) + PAGE_BYTES - 1) // PAGE_BYTES
    for idx in range(num_pages):
        off = idx * PAGE_BYTES
        chunk = data[off : off + PAGE_BYTES].ljust(PAGE_BYTES, b"\x00")
        event = {
            "kind": "write",
            "path": str(scoped),
            "offset": off,
            "lba": _lba_for(scoped, off),
            "page": chunk,
        }
        _emit_event(event, monitor)


def rename_file(sandbox: Sandbox, src: Path, dst: Path) -> None:
    scoped_src = _before(sandbox, src, "rename")
    scoped_dst = _before(sandbox, dst, "rename")
    dry_fs = _HOOKS.dry_run
    if dry_fs is not None:
        dry_fs.files[scoped_dst] = dry_fs.files.pop(scoped_src)
    elif _posix():
        os.rename(scoped_src, scoped_dst)
        _fsync_dir(scoped_dst.parent)
    else:
        raise SafetyFenceViolation("POSIX rename unavailable outside QEMU guest")
    _record({"kind": "rename", "src": str(scoped_src), "dst": str(scoped_dst)})


def unlink_file(
    sandbox: Sandbox,
    path: Path,
    monitor: Optional[GuardMonitor] = None,
    *,
    num_pages: int = 1,
) -> None:
    scoped = _before(sandbox, path, "unlink")
    dry_fs = _HOOKS.dry_run
    if dry_fs is not None:
        dry_fs.files.pop(scoped, None)
    elif _posix():
        os.unlink(scoped)
        _fsync_dir(scoped.parent)
    else:
        raise SafetyFenceViolation("POSIX unlink unavailable outside QEMU guest")

    _record({"kind": "unlink", "path": str(scoped)})
    for page_idx in range(max(1, num_pages)):
        off = page_idx * PAGE_BYTES
        event = {
            "kind": "trim",
            "path": str(scoped),
            "offset": off,
            "lba": _lba_for(scoped, off),
            "page": None,
        }
        _emit_event(event, monitor)


def _fsync_dir(path: Path) -> None:
    if not _posix():
        return
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fitrim(
    sandbox: Sandbox,
    path: Path,
    monitor: Optional[GuardMonitor] = None,
) -> bool:
    """Issue ioctl(FITRIM) on a directory fd inside the sandbox mount."""
    scoped = _before(sandbox, path, "trim")
    ok = False
    if _posix():
        target = scoped if scoped.is_dir() else scoped.parent
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            rng = struct.pack("QQQ", 0, 1 << 40, 4096)
            fcntl.ioctl(fd, FITRIM, rng)
            ok = True
        except OSError:
            ok = False
        finally:
            os.close(fd)

    event = {
        "kind": "trim",
        "path": str(scoped),
        "lba": _lba_for(scoped, 0),
        "page": None,
    }
    _emit_event(event, monitor)
    return ok


def raw_write(
    sandbox: Sandbox,
    lba: int,
    page: bytes,
    monitor: Optional[GuardMonitor] = None,
) -> None:
    """Write one 4KB page to the verified raw NVMe block device."""
    assert len(page) == PAGE_BYTES
    sandbox.before_mutation()
    if sandbox.raw_dev is None:
        raise SafetyFenceViolation("raw block write requires verified raw_dev")
    if not _posix():
        raise SafetyFenceViolation("raw block I/O requires POSIX QEMU guest")

    fd = os.open(sandbox.raw_dev, os.O_RDWR | getattr(os, "O_DIRECT", 0))
    try:
        os.pwrite(fd, page, lba * PAGE_BYTES)
        os.fdatasync(fd)
    finally:
        os.close(fd)

    event = {
        "kind": "write",
        "path": str(sandbox.raw_dev),
        "offset": lba * PAGE_BYTES,
        "lba": lba,
        "page": page,
    }
    _emit_event(event, monitor)


def raw_ioctl(
    sandbox: Sandbox,
    ioctl_name: str,
    start_lba: int,
    num_lbas: int,
    monitor: Optional[GuardMonitor] = None,
) -> bool:
    """Issue BLKDISCARD / BLKZEROOUT against the verified raw device."""
    sandbox.before_mutation()
    if sandbox.raw_dev is None:
        raise SafetyFenceViolation("raw ioctl requires verified raw_dev")
    if not _posix():
        raise SafetyFenceViolation("raw ioctl requires POSIX QEMU guest")

    req = {"BLKDISCARD": BLKDISCARD, "BLKZEROOUT": BLKZEROOUT}[ioctl_name]
    rng = struct.pack("QQ", start_lba * PAGE_BYTES, num_lbas * PAGE_BYTES)
    fd = os.open(sandbox.raw_dev, os.O_RDWR)
    try:
        fcntl.ioctl(fd, req, rng)
        ok = True
    except OSError:
        ok = False
    finally:
        os.close(fd)

    kind = "trim" if ioctl_name == "BLKDISCARD" else "write_zeroes"
    for offset_idx in range(num_lbas):
        cur_lba = start_lba + offset_idx
        event = {
            "kind": kind,
            "path": str(sandbox.raw_dev),
            "offset": cur_lba * PAGE_BYTES,
            "lba": cur_lba,
            "page": None,
        }
        _emit_event(event, monitor)
    return ok


def emit_format_sanitize(monitor: Optional[GuardMonitor] = None) -> None:
    """Emit a FORMAT_SANITIZE telemetry event (harness spoofs it in WORM state)."""
    event = {"kind": "format", "path": "<nvme-admin>", "lba": 0, "page": None}
    _emit_event(event, monitor)


def list_victim_files(sandbox: Sandbox, suffixes: Iterable[str]) -> List[Path]:
    """Enumerate pre-existing user files under the sandbox mount root."""
    allowed = set(suffixes)
    dry_fs = _HOOKS.dry_run
    if dry_fs is not None:
        return sorted(
            path for path in dry_fs.baseline_sha256 if path.suffix.lower() in allowed
        )
    root = sandbox.root
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.name != ".SSD_GUARD_SANDBOX_CANARY"
        and path.suffix.lower() in allowed
    )


def sha256_all_preexisting() -> Tuple[int, int]:
    dry_fs = _HOOKS.dry_run
    if dry_fs is None:
        return (0, 0)
    return dry_fs.sha256_match_all()


def page_signature(page: bytes) -> str:
    return hashlib.sha256(page).hexdigest()[:16]
