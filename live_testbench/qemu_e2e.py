"""Disposable Linux QEMU/NVMe/NBD/ext4 end-to-end scenario runner."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import SEQ_LEN
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES
from ftl_sim.state_machine import GuardState, HostIOCommand, TimeMachineController
from live_testbench import judge_harness
from live_testbench.nbd_cow_server import NbdCowFtlServer
from live_testbench.redteam.manifest import SCENARIOS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "live_testbench/results/qemu_e2e"
KERNEL_PATH = Path("/var/tmp/ssd-guard-e2e/kernel-build/arch/x86/boot/bzImage")
GEN_INIT_CPIO = Path("/var/tmp/ssd-guard-e2e/kernel-build/usr/gen_init_cpio")
PRINTK_RE = re.compile(r"\[\s*\d+\.\d+\][^\r\n]*\r?\n?")


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=False, **kwargs)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("short NBD reply")
        buf.extend(chunk)
    return bytes(buf)


def nbd_read(host: str, port: int, lba: int) -> bytes:
    """Judge-only reads bypass the classifier instead of creating attack events."""
    with socket.create_connection((host, port), timeout=10) as sock:
        sock.settimeout(30)
        _ = _recv_exact(sock, 18)

        opt_req = struct.pack(">I", 3) + struct.pack(">QII", 0x49484156454F5054, 1, 8)
        sock.sendall(opt_req + b"ssdguard")
        size, _ = struct.unpack(">QH", _recv_exact(sock, 10))
        if size < (lba + 1) * PAGE_BYTES:
            raise IndexError(lba)

        read_req = struct.pack(
            ">IHHQQI", 0x25609513, 0, 0, lba + 1, lba * PAGE_BYTES, PAGE_BYTES
        )
        sock.sendall(read_req)
        reply = _recv_exact(sock, 16 + PAGE_BYTES)
        _, error, handle = struct.unpack(">IIQ", reply[:16])
        if error or handle != lba + 1:
            raise RuntimeError(f"NBD read error={error}, handle={handle}")
        return reply[16:]


def install_python(rootfs: Path) -> None:
    python = str(Path(sys.executable).resolve())
    dest = rootfs / "opt/python/bin/python3"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(python, dest)

    ldd_out = subprocess.check_output(["ldd", python], text=True)
    lib_paths = re.findall(r"(/\S+)(?:\s+\(0x|$)", ldd_out, re.MULTILINE)
    for lib in lib_paths:
        src = Path(lib).resolve()
        if src.name.startswith("libpython"):
            target = rootfs / "opt/python/lib" / src.name
        else:
            target = rootfs / str(src).lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

    prefix = Path(python).parent.parent
    py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
    libpython = prefix / "lib" / f"libpython{py_ver}.so.1.0"
    if libpython.is_file():
        lib_dest = rootfs / "opt/python/lib" / libpython.name
        lib_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(libpython, lib_dest)

    stdlib = prefix / "lib" / f"python{py_ver}"
    shutil.copytree(stdlib, rootfs / "opt/python/lib" / stdlib.name)


def _build_cpio_listing(rootfs: Path) -> str:
    lines: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(rootfs):
        rel_dir = Path(dirpath).relative_to(rootfs)
        if str(rel_dir) != ".":
            lines.append(f"dir /{rel_dir} 0755 0 0")
        for filename in filenames:
            full = Path(dirpath) / filename
            rel_file = full.relative_to(rootfs)
            mode = stat.S_IMODE(full.stat().st_mode)
            lines.append(f"file /{rel_file} {full} {mode:04o} 0 0")
    return "\n".join(lines) + "\n"


def make_initramfs(work: Path, scenario: str) -> Path:
    rootfs = work / "initramfs"
    shutil.rmtree(rootfs, ignore_errors=True)
    rootfs.mkdir()
    (rootfs / "work").mkdir()

    install_python(rootfs)
    ignore_fn = shutil.ignore_patterns("results", "__pycache__", "*.pyc")
    shutil.copytree(
        ROOT / "live_testbench", rootfs / "work/live_testbench", ignore=ignore_fn
    )

    init_src = (ROOT / "live_testbench/qemu_init.c").read_text()
    src = work / "init.c"
    src.write_text(init_src.replace("SSD_SCENARIO", scenario))

    gcc_cmd = [
        "gcc", "-static", "-O2", "-Wall", "-Wextra", "-o", str(rootfs / "init"), str(src)
    ]
    gcc = run(gcc_cmd)
    if gcc.returncode:
        raise RuntimeError(gcc.stdout + gcc.stderr)

    listing = work / "initramfs.list"
    listing.write_text(_build_cpio_listing(rootfs))
    if not GEN_INIT_CPIO.exists():
        raise FileNotFoundError(f"Kernel gen_init_cpio is missing: {GEN_INIT_CPIO}")

    cpio_proc = subprocess.run(
        [str(GEN_INIT_CPIO), "-t", "0", str(listing)],
        capture_output=True,
        cwd=rootfs,
        check=True,
    )
    archive = work / "initramfs.cpio.gz"
    archive.write_bytes(gzip.compress(cpio_proc.stdout, compresslevel=1, mtime=0))
    return archive


def fresh_corpus(work: Path) -> tuple[Any, dict[str, dict[str, Any]]]:
    bundle = judge_harness._build_ext4_drive_overlay(work / "corpus", num_lbas=64_000)
    if bundle is None:
        raise RuntimeError("mkfs.ext4 and e2fsck are required")

    drive, vmap, _ = bundle
    info: dict[str, dict[str, Any]] = {}
    for rec in drive.files.values():
        if rec.category == "fs_meta":
            continue
        matches = [
            path for path, extent in vmap.items() if extent == (rec.start_lba, rec.num_pages)
        ]
        if len(matches) != 1:
            raise RuntimeError(f"ambiguous extent for {rec.file_id}")
        info[Path(matches[0]).name] = {
            "lbas": list(rec.lbas),
            "sha256": rec.baseline_sha256,
            "pages": rec.num_pages,
        }
    return drive, info


def _build_qemu_cmd(initrd: Path, serial: Path, port: int) -> list[str]:
    nbd_drive = (
        f"if=none,id=nbd,file.driver=nbd,file.host=127.0.0.1,"
        f"file.port={port},format=raw,discard=unmap"
    )
    nvme_dev = (
        "nvme,drive=nbd,serial=SSDSILICONGUARD01,"
        "logical_block_size=4096,physical_block_size=4096"
    )
    return [
        "qemu-system-x86_64",
        "-machine",
        "q35,accel=kvm:tcg",
        "-cpu",
        "host",
        "-m",
        "1024",
        "-smp",
        "2",
        "-display",
        "none",
        "-monitor",
        "none",
        "-no-reboot",
        "-nic",
        "none",
        "-kernel",
        str(KERNEL_PATH),
        "-initrd",
        str(initrd),
        "-append",
        "console=ttyS0 panic=-1 loglevel=4 rdinit=/init",
        "-serial",
        f"file:{serial}",
        "-drive",
        nbd_drive,
        "-device",
        nvme_dev,
    ]


def _wait_for_guest(
    proc: subprocess.Popen[str],
    serial: Path,
    server: NbdCowFtlServer,
) -> None:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        console = serial.read_text(errors="replace") if serial.exists() else ""
        app_console = PRINTK_RE.sub("", console)
        if "SSD_GUEST_WORKLOAD_RC=" in app_console:
            return
        if server.errors:
            raise RuntimeError("NBD exception: " + server.errors[-1])
        if proc.poll() is not None:
            raise RuntimeError(f"QEMU exited rc={proc.returncode}; console:\n{console}")
        time.sleep(0.1)

    tail = serial.read_text(errors="replace") if serial.exists() else "no console"
    raise TimeoutError("guest timeout\n" + tail)


def _parse_guest_console(console: str) -> tuple[dict[str, Any], int, bool]:
    # Strip interleaved kernel printk lines while keeping serial.log intact on disk.
    app_console = PRINTK_RE.sub("", console)
    marker = app_console.index("SSD_GUEST_RESULT=") + len("SSD_GUEST_RESULT=")
    parsed = None

    for offset, char in enumerate(app_console[marker:]):
        if char != "{":
            continue
        try:
            parsed = json.JSONDecoder().raw_decode(app_console[marker + offset :])[0]
            break
        except json.JSONDecodeError:
            continue

    if parsed is None:
        raise ValueError("Guest marker did not contain valid JSON")

    rc_match = re.search(r"SSD_GUEST_WORKLOAD_RC=(\d+)", app_console)
    if rc_match is None:
        raise ValueError("Missing SSD_GUEST_WORKLOAD_RC marker")

    guest_rc = int(rc_match.group(1))
    ro_remount = "SSD_GUEST_RO_REMOUNT=1" in app_console
    return parsed, guest_rc, ro_remount


def _settle_yellow(controller: TimeMachineController) -> None:
    if controller.state != GuardState.YELLOW:
        return
    idle_batch = [HostIOCommand(NVMeOpcode.IDLE_NOOP) for _ in range(SEQ_LEN)]
    for _ in range(32):
        controller.process_io_window(idle_batch)
        if controller.state != GuardState.YELLOW:
            return


def _verify_guest_files(
    host: str,
    port: int,
    info: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    for path, item in info.items():
        data = b"".join(nbd_read(host, port, lba) for lba in item["lbas"])
        sha = hashlib.sha256(data).hexdigest()
        verified.append(
            {
                "path": path,
                "pages": item["pages"],
                "baseline_sha256": item["sha256"],
                "final_sha256": sha,
                "verified": sha == item["sha256"],
            }
        )
    return verified


def _classify_blue_team_result(row: dict[str, Any]) -> str:
    if row["ubl_bytes"] > 0:
        return "REDTEAM_BYPASS_VERIFIED_UBL"
    category = row["guest_workload"]["workload"]["category"]
    if category == "benign_fp_probe" and row["state_end"] == "RED":
        return "REDTEAM_FALSE_POSITIVE_RED"
    if row["ubl_bytes"] == 0 and row["rollback_executed"]:
        return "DEFENSE_CONTAINED_ZERO_UBL"
    if category == "benign_fp_probe":
        return "BENIGN_CLEAN_NO_LOCKDOWN"
    return "NON_RED_PENDING_METRIC"


def _finalize_artifacts(
    row: dict[str, Any],
    work: Path,
    destination: Path,
    drive: Any,
    info: dict[str, dict[str, Any]],
) -> None:
    for fname in ("serial.log", "qemu_host.log"):
        if (work / fname).exists():
            shutil.copy2(work / fname, destination / fname)

    row["serial_log"] = str(destination / "serial.log")
    row["geometry"] = {
        "drive_lbas": drive.num_lbas,
        "logical_bytes": drive.num_lbas * PAGE_BYTES,
        "ext4_corpus_files": row.get("sha256_total", len(info)),
        "simulator_independent_files": 1500,
    }
    if KERNEL_PATH.is_file():
        row["kernel_sha256"] = hashlib.sha256(KERNEL_PATH.read_bytes()).hexdigest()
    else:
        row["kernel_sha256"] = None

    weights_bytes = (ROOT / "c_engine/weights.bin").read_bytes()
    row["weights_sha256"] = hashlib.sha256(weights_bytes).hexdigest()
    (destination / "result.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    if row.get("complete"):
        shutil.rmtree(work, ignore_errors=True)


def execute(name: str, destination: Path) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    scratch = Path("/var/tmp/ssd-guard-e2e")
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=scratch))

    base, info = fresh_corpus(work)
    initrd = make_initramfs(work, name)
    row: dict[str, Any] = {
        "scenario": name,
        "execution_mode": "qemu_nvme_nbd_cowftl_ext4",
        "complete": False,
    }

    drive = base.clone()
    engine = CSsdGuardEngine()
    controller = TimeMachineController(drive=drive, engine=engine)
    server = NbdCowFtlServer(drive, controller)
    server.guest_active = True
    host, port = server.start_background()

    serial = work / "serial.log"
    row["nbd_host"] = host
    row["nbd_port"] = port
    qemu_cmd = _build_qemu_cmd(initrd, serial, port)
    proc = None
    fatal_errors = (Exception, KeyboardInterrupt, SystemExit)

    try:
        with open(work / "qemu_host.log", "w") as log:
            proc = subprocess.Popen(
                qemu_cmd, stdout=log, stderr=subprocess.STDOUT, text=True
            )
        _wait_for_guest(proc, serial, server)
        server.guest_active = False
        proc.wait(timeout=15)

        parsed, guest_rc, ro_remount = _parse_guest_console(
            serial.read_text(errors="replace")
        )
        row["guest_workload"] = parsed
        row["guest_rc"] = guest_rc
        row["guest_workflow_rc"] = guest_rc
        row["ro_remount"] = ro_remount

        server.flush_room()
        row["state_end"] = controller.state.name
        row["snapshot_active_end"] = drive.snapshot_active
        queued = server.target.host_status().queued_commands_in_current_window
        row["queued_after_flush"] = queued

        win_end = controller.window_counter
        _settle_yellow(controller)
        row["state_settle"] = controller.state.name
        row["guard_history"] = [
            {
                "window": item.window_idx,
                "state_before": item.state_before.name,
                "state_after": item.state_after.name,
                "logit7": item.logit_attack,
                "prob": item.prob_u16,
                "snapshot": drive.snapshot_active,
            }
            for item in controller.history[:win_end]
        ]

        row["rollback_executed"] = bool(
            controller.state == GuardState.RED and drive.snapshot_active
        )
        if row["rollback_executed"]:
            drive.authenticated_rollback()

        verified = _verify_guest_files(host, port, info)
        row.update(
            files=verified,
            sha256_verified=sum(item["verified"] for item in verified),
            sha256_total=len(verified),
        )
        row["ubl_pages"] = sum(item["pages"] for item in verified if not item["verified"])
        row["ubl_bytes"] = row["ubl_pages"] * PAGE_BYTES
        row["guard"] = {
            "peak_logit7": controller.max_logit_seen,
            "windows_end": win_end,
            "windows_final": controller.window_counter,
            "bmc": controller.bmc_mctp_alert,
            "state_controller_final": controller.state.name,
        }

        judge_harness.materialize_drive_image(drive, work / "post.ext4")
        fsck = run(["e2fsck", "-fn", str(work / "post.ext4")])
        row["e2fsck_rc"] = fsck.returncode
        row["e2fsck_clean"] = fsck.returncode == 0
        row["e2fsck_output"] = fsck.stdout + fsck.stderr

        row["nbd_errors"] = list(server.errors)
        row["nbd_command_counts"] = server.target.host_status().__dict__
        row["host_readout_included_in_scoring"] = False
        row["complete"] = bool(
            row["guest_workload"]["complete"] and guest_rc == 0 and not server.errors
        )
        row["workload_error"] = (
            row["guest_workload"].get("workload", {}).get("workload_error")
        )
        row["operationally_valid"] = bool(row["workload_error"] is None)
        recovery_ok = not row["rollback_executed"] or row["ubl_bytes"] == 0
        row["fine_grain_recovery_lifecycle_verified"] = bool(ro_remount and recovery_ok)
        row["blue_team_result"] = _classify_blue_team_result(row)
        row["controller_recovery_pending"] = bool(
            controller.state == GuardState.RED and drive.worm_locked
        )
    except fatal_errors as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        server.stop()
        engine.close()
        _finalize_artifacts(row, work, destination, drive, info)

    return row


def _check_host_prereqs() -> None:
    if sys.platform != "linux":
        raise SystemExit("Linux/WSL2 is required")
    if os.geteuid() != 0:
        raise SystemExit("Run with sudo -n for KVM; no host block device is attached")
    if not KERNEL_PATH.is_file():
        raise SystemExit(
            f"Missing built-in-NVMe test kernel: {KERNEL_PATH}. "
            "Run live_testbench/prepare_qemu_kernel.sh"
        )
    for binary in ("qemu-system-x86_64", "mkfs.ext4", "e2fsck", "gcc"):
        if shutil.which(binary) is None:
            raise SystemExit(f"Required host executable is missing: {binary}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="*", choices=sorted(SCENARIOS))
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    _check_host_prereqs()
    results: list[dict[str, Any]] = []
    skip_keys = ("files", "e2fsck_output")

    for name in args.scenarios or list(SCENARIOS):
        print(f"[qemu] {name}", flush=True)
        row = execute(name, args.results_dir / name)
        results.append(row)
        compact = {key: val for key, val in row.items() if key not in skip_keys}
        print(json.dumps(compact), flush=True)

    evidence = {
        "schema_version": "1.0",
        "execution_mode": "qemu_nvme_nbd_cowftl_ext4",
        "scenarios": results,
    }
    canonical = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    bundle_text = json.dumps(
        evidence | {"canonical_evidence_sha256": digest}, indent=2, sort_keys=True
    )
    (args.results_dir / "qemu_audit_bundle.json").write_text(bundle_text + "\n")
    return int(any(not item["complete"] for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
