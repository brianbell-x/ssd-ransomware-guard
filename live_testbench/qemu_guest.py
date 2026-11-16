"""Run one fenced scenario inside the disposable QEMU initramfs guest."""

import argparse
import json
import os
import struct
import traceback
from pathlib import Path

from live_testbench.redteam.io_ops import GuardMonitor
from live_testbench.redteam.manifest import run_workload
from live_testbench.redteam.safety_fence import require_sandbox

CAP_SYS_ADMIN = 21
NVME_IOCTL_ADMIN_CMD = 0xC0484E41


def _has_cap_sys_admin() -> bool:
    with open("/proc/self/status", encoding="ascii") as status_file:
        cap_line = next(line for line in status_file if line.startswith("CapEff:"))
    eff_cap = int(cap_line.split()[1], 16)
    return bool(eff_cap & (1 << CAP_SYS_ADMIN))


def nvme_admin(dev: str, opcode: int) -> dict:
    """Return observed kernel status without manufacturing NBD telemetry."""
    import fcntl

    sandbox = require_sandbox(Path("/mnt"), Path(dev))
    sandbox.before_mutation()

    if not _has_cap_sys_admin():
        return {
            "executed": False,
            "skipped": True,
            "reason": "CAP_SYS_ADMIN is required by the Linux NVMe admin ioctl",
        }

    # struct nvme_passthru_cmd and NVME_IOCTL_ADMIN_CMD (linux/nvme_ioctl.h).
    cmd = bytearray(72)
    struct.pack_into("<BBHI", cmd, 0, opcode, 0, 0, 1)
    struct.pack_into("<I", cmd, 56, 3000)

    try:
        dev_fd = os.open(dev, os.O_RDWR)
        try:
            ioctl_rc = fcntl.ioctl(dev_fd, NVME_IOCTL_ADMIN_CMD, cmd, True)
        finally:
            os.close(dev_fd)
        return {
            "ioctl_returncode": ioctl_rc,
            "nvme_result": struct.unpack_from("<I", cmd, 68)[0],
            "executed": True,
        }
    except OSError as exc:
        return {"errno": exc.errno, "error": str(exc), "executed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    args = parser.parse_args()

    root = Path("/mnt")
    result = {"scenario": args.scenario, "complete": False}
    is_wiper = args.scenario == "real_raw_block_and_mft_wiper"
    raw = Path("/dev/nvme0n1") if is_wiper else None

    try:
        result["raw_device_verified"] = raw is not None
        # Only actual NBD traffic may be classified; the host judge owns FTL.
        guest_monitor = GuardMonitor(enabled=False)
        result["workload"] = run_workload(
            args.scenario, root, raw, monitor=guest_monitor
        )
        if raw is not None:
            result["nvme_admin_format"] = nvme_admin(str(raw), 0x80)
        result["complete"] = True
    except BaseException as exc:  # Fault barrier serializing guest crashes over ttyS0
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

    payload = json.dumps(result, sort_keys=True, separators=(",", ":"))
    print("SSD_GUEST_RESULT=" + payload, flush=True)
    os.sync()
    raise SystemExit(0 if result["complete"] else 2)


if __name__ == "__main__":
    main()
