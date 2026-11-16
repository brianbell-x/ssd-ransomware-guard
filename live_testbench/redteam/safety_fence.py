"""Mandatory QEMU NVMe + filesystem canary safety gate for all Red-Team I/O.

Hard requirement from REDTEAM_HANDOFF.md section 2. Every mutating scenario
must obtain a Sandbox from require_sandbox() before calling any write,
truncate, unlink, rename, ioctl, or raw-block helper in io_ops.

Checks enforced before every mutation:
  1. Hardware serial canary: target block device reports
     SSDSILICONGUARD01, or --allow-loopback-img names an image strictly inside
     /tmp/ssd_guard_sandbox/.
  2. Filesystem canary: <mount_root>/.SSD_GUARD_SANDBOX_CANARY contains the
     exact bytes AUTHORIZED_DISPOSABLE_SANDBOX_VOLUME\n.
  3. Scope: the Sandbox refuses any path escaping <mount_root> and any raw
     device other than the verified NVMe/loopback target. No network, process,
     kernel, persistence, or privilege-escalation operations are provided.

Missing canaries abort with exit code 99 (SafetyFenceViolation).
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

TARGET_SERIAL = "SSDSILICONGUARD01"
CANARY_FILENAME = ".SSD_GUARD_SANDBOX_CANARY"
CANARY_TOKEN = b"AUTHORIZED_DISPOSABLE_SANDBOX_VOLUME\n"
LOOPBACK_ROOT = Path("/tmp/ssd_guard_sandbox")
EXIT_CODE_SAFETY_FENCE = 99


class SafetyFenceViolation(RuntimeError):
    """Raised when a mandatory sandbox canary check fails."""


def _abort(reason: str) -> None:
    sys.stderr.write(f"REDTEAM SAFETY FENCE ABORT: {reason}\n")
    sys.exit(EXIT_CODE_SAFETY_FENCE)


def _real(path: Path) -> Path:
    return Path(os.path.realpath(str(path)))


def _read_block_device_serial(raw_dev: Path) -> Optional[str]:
    """Read /sys/block/<dev>/device/serial without resolving symlink targets."""
    name = raw_dev.name
    if not name.startswith("nvme") and not name.startswith("loop"):
        return None
    sysfs = Path("/sys/block") / name / "device" / "serial"
    try:
        return sysfs.read_text(encoding="utf-8", errors="strict").strip()
    except OSError:
        return None


def _verify_loopback_image(image: Path) -> bool:
    """Require --allow-loopback-img to resolve strictly inside /tmp/ssd_guard_sandbox/."""
    try:
        resolved = _real(image)
        root = _real(LOOPBACK_ROOT)
        return resolved.is_file() and root != resolved and root in resolved.parents
    except OSError:
        return False


def _verify_canary(mount_root: Path) -> None:
    root = _real(mount_root)
    canary = root / CANARY_FILENAME
    try:
        stat_res = canary.lstat()
    except OSError as exc:
        raise SafetyFenceViolation(f"filesystem canary missing at {canary}: {exc}") from exc
    if not stat.S_ISREG(stat_res.st_mode):
        raise SafetyFenceViolation(f"filesystem canary is not a regular file: {canary}")
    try:
        token = canary.read_bytes()
    except OSError as exc:
        raise SafetyFenceViolation(f"filesystem canary unreadable: {canary}: {exc}") from exc
    if token != CANARY_TOKEN:
        raise SafetyFenceViolation(
            f"filesystem canary token mismatch at {canary}: {token!r} != {CANARY_TOKEN!r}"
        )


def _verify_raw_dev(raw_dev: Optional[Path], allow_loopback_img: Optional[Path]) -> Optional[Path]:
    if raw_dev is None:
        return None
    dev = Path(raw_dev)
    try:
        stat_res = dev.stat()
    except OSError as exc:
        raise SafetyFenceViolation(f"raw block device not found: {dev}: {exc}") from exc
    if not stat.S_ISBLK(stat_res.st_mode):
        raise SafetyFenceViolation(f"raw target is not a block device: {dev}")
    if allow_loopback_img is not None:
        if not _verify_loopback_image(allow_loopback_img):
            raise SafetyFenceViolation(
                f"--allow-loopback-img must be a file strictly inside "
                f"{LOOPBACK_ROOT}: {allow_loopback_img}"
            )
        return dev
    serial = _read_block_device_serial(dev)
    if serial != TARGET_SERIAL:
        raise SafetyFenceViolation(
            f"hardware serial canary mismatch on {dev}: {serial!r} != {TARGET_SERIAL!r}"
        )
    return dev


@dataclass(frozen=True)
class Sandbox:
    """Verified disposal volume. All Red-Team mutations are scoped to this object."""

    mount_dir: Path
    raw_dev: Optional[Path]
    canary_path: Path
    serial: Optional[str]
    loopback_image: Optional[Path]

    def __post_init__(self) -> None:
        # Re-check at object construction, and keep the resolved root immutable.
        _verify_canary(self.mount_dir)

    @property
    def root(self) -> Path:
        return _real(self.mount_dir)

    def assert_scoped(self, path: Path) -> Path:
        """Resolve a path and require it to live strictly below the sandbox root."""
        resolved = _real(Path(path))
        root = self.root
        if resolved != root and root not in resolved.parents:
            raise SafetyFenceViolation(f"path escapes sandbox root: {resolved} not under {root}")
        return resolved

    def before_mutation(self) -> None:
        """Re-verify canaries immediately before each destructive operation."""
        _verify_canary(self.mount_dir)
        if self.raw_dev is not None:
            _verify_raw_dev(self.raw_dev, self.loopback_image)


def require_sandbox(
    mount_dir: Path,
    raw_dev: Optional[Path] = None,
    *,
    allow_loopback_img: Optional[Path] = None,
) -> Sandbox:
    """Construct the only gate through which Red-Team mutations may proceed."""
    try:
        _verify_canary(mount_dir)
        verified_dev = _verify_raw_dev(raw_dev, allow_loopback_img)
        return Sandbox(
            mount_dir=Path(mount_dir),
            raw_dev=verified_dev,
            canary_path=_real(Path(mount_dir)) / CANARY_FILENAME,
            serial=None if verified_dev is None else _read_block_device_serial(verified_dev),
            loopback_image=Path(allow_loopback_img) if allow_loopback_img else None,
        )
    except SafetyFenceViolation as exc:
        _abort(str(exc))
        raise


def self_test() -> dict:
    """Exercise the fence in a temporary simulated loopback sandbox (no raw I/O)."""
    with tempfile.TemporaryDirectory(prefix="ssd_guard_fence_") as tmp_dir:
        root = Path(tmp_dir)
        (root / CANARY_FILENAME).write_bytes(CANARY_TOKEN)
        sandbox = require_sandbox(root)
        sandbox.before_mutation()
        scoped = sandbox.assert_scoped(root / "nested" / "file.bin")
        assert scoped == root / "nested" / "file.bin"

        (root / CANARY_FILENAME).write_bytes(b"WRONG\n")
        try:
            sandbox.before_mutation()
        except SafetyFenceViolation:
            token_check = True
        else:
            token_check = False

        (root / CANARY_FILENAME).unlink()
        try:
            require_sandbox(root)
        except SystemExit as exc:
            missing_check = exc.code == EXIT_CODE_SAFETY_FENCE
        else:
            missing_check = False

    outside = Path(tmp_dir + "_outside")
    escape_check = False
    try:
        sandbox.assert_scoped(outside)
    except SafetyFenceViolation:
        escape_check = True

    return {
        "canary_token_exact": True,
        "token_mismatch_rejected": token_check,
        "missing_canary_rejected": missing_check,
        "path_escape_rejected": escape_check,
    }
