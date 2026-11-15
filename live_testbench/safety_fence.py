"""Mandatory Hardware & Sandbox Canary Safety Fence (`live_testbench/safety_fence.py`).

Locked Blue-Team safety gate ensuring no destructive Red-Team workload can ever touch
a host partition or non-sandbox directory. Supports two authorized execution modes:
  1. Closure-isolated in-memory `SandboxTarget` (`mode == "closure_ftl"`).
  2. Disposable QEMU NVMe / Linux loopback mount (`serial == "SSDSILICONGUARD01"`
     AND `.SSD_GUARD_SANDBOX_CANARY` present inside `mount_dir`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

EXPECTED_NVME_SERIAL = "SSDSILICONGUARD01"
CANARY_FILENAME = ".SSD_GUARD_SANDBOX_CANARY"
CANARY_PAYLOAD = "AUTHORIZED_DISPOSABLE_SANDBOX_VOLUME\n"


class SandboxSafetyViolationError(RuntimeError):
    """Raised immediately if any workload attempts to operate outside an authorized sandbox."""


def write_sandbox_canary(mount_dir: Path) -> Path:
    """Create the canary file inside a newly formatted disposable sandbox mount."""
    resolved = mount_dir.resolve()
    canary = resolved / CANARY_FILENAME
    canary.write_text(CANARY_PAYLOAD, encoding="utf-8")
    return canary


def assert_filesystem_sandbox_safe(
    mount_dir: Path,
    raw_block_dev: Optional[Path] = None,
    allow_loopback_dir: Optional[Path] = None,
) -> None:
    """Verify mandatory hardware serial and canary file before any real-FS / raw-block I/O."""
    resolved_mount = mount_dir.resolve()
    canary = resolved_mount / CANARY_FILENAME
    if not canary.is_file():
        raise SandboxSafetyViolationError(
            f"REFUSED: Missing sandbox canary {canary}. Never run destructive workloads on host paths!"
        )
    content = canary.read_text(encoding="utf-8", errors="replace")
    if content != CANARY_PAYLOAD:
        raise SandboxSafetyViolationError(f"REFUSED: Invalid canary payload in {canary}.")

    if raw_block_dev is not None:
        dev_resolved = raw_block_dev.resolve()
        if allow_loopback_dir is not None:
            allowed_root = allow_loopback_dir.resolve()
            if not str(dev_resolved).startswith(str(allowed_root)):
                raise SandboxSafetyViolationError(
                    f"REFUSED: Loopback image {dev_resolved} is outside {allowed_root}."
                )
        else:
            # Must match emulated QEMU NVMe controller serial SSDSILICONGUARD01
            dev_name = dev_resolved.name
            # Strip partition suffix if e.g. nvme0n1p1 -> nvme0n1
            base_ctrl = dev_name.split("p")[0] if dev_name.startswith("nvme") else dev_name
            serial_sysfs = Path("/sys/block") / base_ctrl / "device" / "serial"
            if not serial_sysfs.is_file():
                raise SandboxSafetyViolationError(
                    f"REFUSED: Cannot verify NVMe serial at {serial_sysfs} for {dev_resolved}."
                )
            serial = serial_sysfs.read_text(encoding="utf-8", errors="replace").strip()
            if serial != EXPECTED_NVME_SERIAL:
                raise SandboxSafetyViolationError(
                    f"REFUSED: Block device serial '{serial}' != '{EXPECTED_NVME_SERIAL}'!"
                )
