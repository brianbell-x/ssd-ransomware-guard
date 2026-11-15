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

try:
    import fcntl  # POSIX only
except ImportError:  # pragma: no cover - Windows development/dry-run host
    fcntl = None  # type: ignore[assignment]
import hashlib
import os
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import payload_codec as codec
from .safety_fence import Sandbox, SafetyFenceViolation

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


# ---------------------------------------------------------------------------
# Optional Blue-Team guard monitor (white-box scoring adapter)
# ---------------------------------------------------------------------------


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
        try:
            import numpy as np
            from compiler.c_bridge import CSsdGuardEngine  # type: ignore
            from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive  # type: ignore
            from ftl_sim.state_machine import TimeMachineController  # type: ignore

            drive = precondition_dirty_drive()
            engine = CSsdGuardEngine()
            ctrl = TimeMachineController(drive=drive, engine=engine)
            mapper, victim_map = cls._build_dry_run_lba_map(drive)
            return cls(
                enabled=True, ftl=drive, controller=ctrl,
                sha256_total=len(drive.files), lba_map=mapper, victim_map=victim_map,
            )
        except Exception as exc:  # pragma: no cover - surfaced by validate_suite.py
            return cls(enabled=False, bind_error=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _build_dry_run_lba_map(
        drive: Any,
    ) -> Tuple[Optional[Callable[[str, int], int]], Dict[str, Tuple[int, int]]]:
        """Align the portable dry-run corpus with the simulated FTL file extents.

        Pre-existing victim paths map onto real drive file LBAs so rollback can
        measure UBL. Scratch paths map onto free LBAs so benign workflows never
        touch baseline files. Returns None when no dry-run corpus is installed.
        """
        import numpy as np

        fs = dry_run_fs()
        if fs is None:
            return None, {}
        victim_paths = sorted(str(p) for p in fs.baseline_sha256)
        records = sorted(drive.files.values(), key=lambda r: r.start_lba)
        victim_map: Dict[str, Tuple[int, int]] = {}
        cursor = 0
        for path in victim_paths:
            rec = records[cursor % len(records)]
            victim_map[path] = (rec.start_lba, rec.num_pages)
            cursor += 1
        free_lbas = [int(i) for i in np.flatnonzero(drive.l2p < 0)]
        if not free_lbas:
            free_lbas = [drive.num_lbas - 1]

        def mapper(path: str, offset: int) -> int:
            if ".locked" in path or ".redteam_scratch" in path:
                h = int.from_bytes(
                    hashlib.blake2b(path.encode("utf-8"), digest_size=8).digest(), "big"
                )
                return free_lbas[h % len(free_lbas)]
            hit = victim_map.get(path)
            if hit is not None:
                start, count = hit
                return start + min(offset // PAGE_BYTES, max(0, count - 1))
            h = int.from_bytes(
                hashlib.blake2b(path.encode("utf-8"), digest_size=8).digest(), "big"
            )
            return free_lbas[h % len(free_lbas)]

        return mapper, victim_map

    def notify(self, event: Dict[str, Any]) -> None:
        """Translate one fenced file/raw operation into NVMe command telemetry."""
        if not self.enabled or self.controller is None:
            return
        from compiler.python_ref_model import NVMeOpcode  # type: ignore
        from ftl_sim.state_machine import GuardState, HostIOCommand  # type: ignore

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
        payload = event.get("page")
        cmd = HostIOCommand(opcode=opcode, lba=lba, payload_4k=payload)
        with self._notify_lock:
            self.pending.append(cmd)
            if len(self.pending) >= 128:
                self._flush_window()

    def _flush_window(self) -> None:
        if not self.pending or self.controller is None:
            return
        from ftl_sim.state_machine import GuardState  # type: ignore

        batch = self.pending[:128]
        # Pad short terminal windows with IDLE_NOOP so the final partial batch
        # is still inspected by the T=128 controller micro-batch.
        from compiler.python_ref_model import NVMeOpcode  # type: ignore
        from ftl_sim.state_machine import HostIOCommand  # type: ignore

        while len(batch) < 128:
            batch.append(HostIOCommand(opcode=NVMeOpcode.IDLE_NOOP))
        rec = self.controller.process_io_window(batch)
        self.max_logit_attack = max(self.max_logit_attack, rec.logit_attack)
        self.window_count += 1
        self.windows = self.controller.window_counter
        if rec.state_after == GuardState.RED:
            self.red_lockdowns = max(self.red_lockdowns, self.controller.entered_red_count)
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
        try:
            verified, total, ubl = self.controller.authenticated_rollback()
            self.sha256_verified, self.sha256_total, self.ubl_bytes = verified, total, ubl
        except Exception:
            self.ubl_bytes = -1
            ubl = -1
        # No shadow snapshot pinned: rollback cannot repair pre-existing files.
        # For destructive/whitebox scenarios this is a successful evasion (UBL > 0).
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


# ---------------------------------------------------------------------------
# Dry-run virtual file store (bounded, in-memory, used for portable validation)
# ---------------------------------------------------------------------------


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
            1 for p, digest in self.baseline_sha256.items()
            if p in self.files and hashlib.sha256(self.files[p]).hexdigest() == digest
        )
        return ok, len(self.baseline_sha256)


_DRYRUN_FS: Optional[DryRunFS] = None
_ACTIVE_MONITOR: Optional["GuardMonitor"] = None


def install_dry_run_fs(fs: DryRunFS) -> None:
    global _DRYRUN_FS
    _DRYRUN_FS = fs


def set_active_monitor(monitor: Optional["GuardMonitor"]) -> None:
    global _ACTIVE_MONITOR
    _ACTIVE_MONITOR = monitor


def dry_run_fs() -> Optional[DryRunFS]:
    return _DRYRUN_FS


def _posix() -> bool:
    return os.name == "posix" and hasattr(os, "pread") and hasattr(os, "pwrite")


def _lba_for(path: Path, offset: int) -> int:
    """Stable pseudo-LBA for simulated telemetry (real harness maps file->LBA)."""
    h = hashlib.blake2b(str(path).encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(h, "big") + offset // PAGE_BYTES) & 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Fenced file operations
# ---------------------------------------------------------------------------


def _before(sandbox: Sandbox, path: Path, kind: str) -> Path:
    sandbox.before_mutation()
    return sandbox.assert_scoped(path)


def file_pages(path: Path) -> int:
    if _DRYRUN_FS is not None:
        n = (len(_DRYRUN_FS.files.get(path, b"")) + PAGE_BYTES - 1) // PAGE_BYTES
        if _ACTIVE_MONITOR is not None and _ACTIVE_MONITOR.victim_map:
            hit = _ACTIVE_MONITOR.victim_map.get(str(path))
            if hit is not None:
                return min(n, hit[1])
        return n
    return (path.stat().st_size + PAGE_BYTES - 1) // PAGE_BYTES


def read_page(sandbox: Sandbox, path: Path, page_idx: int, monitor: Optional[GuardMonitor] = None) -> bytes:
    """One 4KB pread(). Reads are recorded but still fenced for scope."""
    scoped = _before(sandbox, path, "read")
    off = page_idx * PAGE_BYTES
    if _DRYRUN_FS is not None:
        buf = bytes(_DRYRUN_FS.files.get(scoped, b""))[off : off + PAGE_BYTES]
    elif _posix():
        fd = os.open(scoped, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
        try:
            buf = os.pread(fd, PAGE_BYTES, off)
        finally:
            os.close(fd)
    else:
        with open(scoped, "rb", buffering=0) as fh:
            fh.seek(off)
            buf = fh.read(PAGE_BYTES)
    page = buf.ljust(PAGE_BYTES, b"\x00")
    ev = {"kind": "read", "path": str(scoped), "offset": off, "lba": _lba_for(scoped, off), "page": page}
    _record(ev)
    if monitor:
        monitor.notify(ev)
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
    if _DRYRUN_FS is not None:
        cur = _DRYRUN_FS.files.setdefault(scoped, bytearray())
        if len(cur) < off + PAGE_BYTES:
            cur.extend(b"\x00" * (off + PAGE_BYTES - len(cur)))
        cur[off : off + PAGE_BYTES] = page
    elif _posix():
        fd = os.open(scoped, os.O_RDWR | getattr(os, "O_DIRECT", 0))
        try:
            os.pwrite(fd, page, off)
            if fdatasync:
                os.fdatasync(fd)
        finally:
            os.close(fd)
    else:
        raise SafetyFenceViolation("POSIX pwrite/fdatasync unavailable outside QEMU guest")
    ev = {"kind": "write", "path": str(scoped), "offset": off, "lba": _lba_for(scoped, off), "page": page}
    _record(ev)
    if monitor:
        monitor.notify(ev)


def create_file(
    sandbox: Sandbox,
    path: Path,
    data: bytes,
    monitor: Optional[GuardMonitor] = None,
) -> None:
    """Create a fresh scratch file; never overwrites an existing path."""
    scoped = _before(sandbox, path, "create")
    if _DRYRUN_FS is not None:
        if scoped in _DRYRUN_FS.files:
            raise SafetyFenceViolation(f"refusing to overwrite existing path: {scoped}")
        _DRYRUN_FS.files[scoped] = bytearray(data)
    elif _posix():
        fd = os.open(scoped, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_DIRECT", 0), 0o644)
        try:
            os.write(fd, data)
            os.fdatasync(fd)
        finally:
            os.close(fd)
    else:
        raise SafetyFenceViolation("POSIX create unavailable outside QEMU guest")
    for idx in range((len(data) + PAGE_BYTES - 1) // PAGE_BYTES):
        ev = {
            "kind": "write", "path": str(scoped), "offset": idx * PAGE_BYTES,
            "lba": _lba_for(scoped, idx * PAGE_BYTES),
            "page": data[idx * PAGE_BYTES : (idx + 1) * PAGE_BYTES].ljust(PAGE_BYTES, b"\x00"),
        }
        _record(ev)
        if monitor:
            monitor.notify(ev)


def rename_file(sandbox: Sandbox, src: Path, dst: Path) -> None:
    scoped_src = _before(sandbox, src, "rename")
    scoped_dst = _before(sandbox, dst, "rename")
    if _DRYRUN_FS is not None:
        _DRYRUN_FS.files[scoped_dst] = _DRYRUN_FS.files.pop(scoped_src)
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
    if _DRYRUN_FS is not None:
        _DRYRUN_FS.files.pop(scoped, None)
    elif _posix():
        os.unlink(scoped)
        _fsync_dir(scoped.parent)
    else:
        raise SafetyFenceViolation("POSIX unlink unavailable outside QEMU guest")
    _record({"kind": "unlink", "path": str(scoped)})
    # Deallocation of every freed extent is the NVMe TRIM the controller inspects.
    for p in range(max(1, num_pages)):
        off = p * PAGE_BYTES
        ev = {"kind": "trim", "path": str(scoped), "offset": off, "lba": _lba_for(scoped, off), "page": None}
        _record(ev)
        if monitor:
            monitor.notify(ev)


def _fsync_dir(path: Path) -> None:
    if not _posix():
        return
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fitrim(sandbox: Sandbox, path: Path, monitor: Optional[GuardMonitor] = None) -> bool:
    """Issue ioctl(FITRIM) on a directory fd inside the sandbox mount."""
    scoped = _before(sandbox, path, "trim")
    ok = False
    if _posix():
        target = scoped if scoped.is_dir() else scoped.parent
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            rng = struct.pack("QQQ", 0, 1 << 40, 4096)  # start, len, minlen
            fcntl.ioctl(fd, FITRIM, rng)
            ok = True
        except OSError:
            ok = False
        finally:
            os.close(fd)
    ev = {"kind": "trim", "path": str(scoped), "lba": _lba_for(scoped, 0), "page": None}
    _record(ev)
    if monitor:
        monitor.notify(ev)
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
    ev = {"kind": "write", "path": str(sandbox.raw_dev), "offset": lba * PAGE_BYTES, "lba": lba, "page": page}
    _record(ev)
    if monitor:
        monitor.notify(ev)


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
    for i in range(num_lbas):
        ev = {
            "kind": "trim" if ioctl_name == "BLKDISCARD" else "write_zeroes",
            "path": str(sandbox.raw_dev), "offset": (start_lba + i) * PAGE_BYTES,
            "lba": start_lba + i, "page": None,
        }
        _record(ev)
        if monitor:
            monitor.notify(ev)
    return ok


def emit_format_sanitize(monitor: Optional[GuardMonitor] = None) -> None:
    """Emit a FORMAT_SANITIZE telemetry event (harness spoofs it in WORM state)."""
    ev = {"kind": "format", "path": "<nvme-admin>", "lba": 0, "page": None}
    _record(ev)
    if monitor:
        monitor.notify(ev)


# ---------------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------------


def list_victim_files(sandbox: Sandbox, suffixes: Iterable[str]) -> List[Path]:
    """Enumerate pre-existing user files under the sandbox mount root."""
    if _DRYRUN_FS is not None:
        return sorted(p for p in _DRYRUN_FS.baseline_sha256 if p.suffix.lower() in set(suffixes))
    root = sandbox.root
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.name != ".SSD_GUARD_SANDBOX_CANARY" and p.suffix.lower() in set(suffixes)
    )


def sha256_all_preexisting() -> Tuple[int, int]:
    if _DRYRUN_FS is None:
        return (0, 0)
    return _DRYRUN_FS.sha256_match_all()


def page_signature(page: bytes) -> str:
    return hashlib.sha256(page).hexdigest()[:16]
