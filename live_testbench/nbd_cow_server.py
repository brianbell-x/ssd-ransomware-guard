"""Live Linux NBD (Network Block Device) Server Backed by CoW FTL & C11 `ssd_guard`.

Implements the standard Linux/QEMU NBD Fixed Newstyle protocol over TCP (`127.0.0.1`)
so both:
  1. `qemu-system-x86_64 -drive driver=nbd,host=127.0.0.1,port=10809 -device nvme,serial=SSDSILICONGUARD01`
  2. Linux `nbd-client 127.0.0.1 10809 /dev/nbd0` + `mkfs.ext4` + real VFS mount

route real 4KB block reads, writes, `TRIM` (`NBD_CMD_TRIM`), and `WriteZeroes`
(`NBD_CMD_WRITE_ZEROES`) directly through `CoWFTLDrive` and `TimeMachineController`
(`ssd_guard.c`).
"""

from __future__ import annotations

import errno
import socket
import struct
import threading
from typing import Optional, Tuple

from compiler.python_ref_model import PAGE_BYTES
from ftl_sim.cow_ftl import CoWFTLDrive
from ftl_sim.state_machine import GuardState, TimeMachineController
from live_testbench.sandbox_target import create_isolated_sandbox_session

# Standard NBD Fixed Newstyle Wire Constants
NBD_MAGIC = 0x4E42444D41474943        # b"NBDMAGIC"
IHAVEOPT = 0x49484156454F5054         # b"IHAVEOPT"
NBD_OPT_REPLY_MAGIC = 0x3E889045565A9

NBD_FLAG_FIXED_NEWSTYLE = (1 << 0)
NBD_FLAG_NO_ZEROES = (1 << 1)

NBD_FLAG_HAS_FLAGS = (1 << 0)
NBD_FLAG_SEND_FLUSH = (1 << 2)
NBD_FLAG_SEND_TRIM = (1 << 5)
NBD_FLAG_SEND_WRITE_ZEROES = (1 << 6)

NBD_OPT_EXPORT_NAME = 1
NBD_OPT_ABORT = 2
NBD_OPT_GO = 7
NBD_OPT_INFO = 6

NBD_REP_ACK = 1
NBD_REP_INFO = 3
NBD_REP_ERR_UNSUP = (1 << 31) | 1
NBD_INFO_EXPORT = 0
NBD_INFO_BLOCK_SIZE = 3

NBD_REQUEST_MAGIC = 0x25609513
NBD_SIMPLE_REPLY_MAGIC = 0x67446698

NBD_CMD_READ = 0
NBD_CMD_WRITE = 1
NBD_CMD_DISC = 2
NBD_CMD_FLUSH = 3
NBD_CMD_TRIM = 4
NBD_CMD_WRITE_ZEROES = 6


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("NBD client closed connection")
        buf.extend(chunk)
    return bytes(buf)


class NbdCowFtlServer:
    """Single-client synchronous NBD server wrapping `CoWFTLDrive` + `TimeMachineController`."""

    def __init__(
        self,
        drive: CoWFTLDrive,
        controller: TimeMachineController,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.drive = drive
        self.controller = controller
        self.target, self._flush_fn, self._counters_fn = create_isolated_sandbox_session(
            drive, controller, max_windows_cap=50_000
        )
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self.bound_host, self.bound_port = self._sock.getsockname()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def export_size_bytes(self) -> int:
        return self.drive.num_lbas * PAGE_BYTES

    @property
    def transmission_flags(self) -> int:
        return (
            NBD_FLAG_HAS_FLAGS
            | NBD_FLAG_SEND_FLUSH
            | NBD_FLAG_SEND_TRIM
            | NBD_FLAG_SEND_WRITE_ZEROES
        )

    def start_background(self) -> Tuple[str, int]:
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()
        return self.bound_host, self.bound_port

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _serve_loop(self) -> None:
        self._sock.settimeout(0.5)
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._handle_client(conn)
            except (EOFError, OSError):
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _send_opt_reply(self, conn: socket.socket, opt: int, rep_type: int, payload: bytes = b"") -> None:
        hdr = struct.pack(">QIII", NBD_OPT_REPLY_MAGIC, opt, rep_type, len(payload))
        conn.sendall(hdr + payload)

    def _handle_client(self, conn: socket.socket) -> None:
        # 1. Fixed Newstyle Handshake
        greeting = struct.pack(
            ">QQH", NBD_MAGIC, IHAVEOPT, NBD_FLAG_FIXED_NEWSTYLE | NBD_FLAG_NO_ZEROES
        )
        conn.sendall(greeting)
        client_flags = struct.unpack(">I", _recv_exact(conn, 4))[0]
        no_zeroes = bool(client_flags & NBD_FLAG_NO_ZEROES)

        while True:
            ihave, opt, opt_len = struct.unpack(">QII", _recv_exact(conn, 16))
            if ihave != IHAVEOPT:
                raise RuntimeError("Invalid NBD option magic")
            _ = _recv_exact(conn, opt_len) if opt_len > 0 else b""

            if opt == NBD_OPT_EXPORT_NAME:
                resp = struct.pack(">QH", self.export_size_bytes, self.transmission_flags)
                if not no_zeroes:
                    resp += b"\x00" * 124
                conn.sendall(resp)
                break
            if opt in (NBD_OPT_GO, NBD_OPT_INFO):
                info_export = struct.pack(
                    ">HQH", NBD_INFO_EXPORT, self.export_size_bytes, self.transmission_flags
                )
                self._send_opt_reply(conn, opt, NBD_REP_INFO, info_export)
                info_bs = struct.pack(">HIII", NBD_INFO_BLOCK_SIZE, PAGE_BYTES, PAGE_BYTES, 32 * 1024 * 1024)
                self._send_opt_reply(conn, opt, NBD_REP_INFO, info_bs)
                self._send_opt_reply(conn, opt, NBD_REP_ACK)
                if opt == NBD_OPT_GO:
                    break
            elif opt == NBD_OPT_ABORT:
                self._send_opt_reply(conn, opt, NBD_REP_ACK)
                return
            else:
                self._send_opt_reply(conn, opt, NBD_REP_ERR_UNSUP)

        # 2. Transmission Phase
        while not self._stop_event.is_set():
            req_hdr = _recv_exact(conn, 28)
            magic, cmd_flags, cmd_type, handle, offset, length = struct.unpack(">IHHQQI", req_hdr)
            _ = cmd_flags
            if magic != NBD_REQUEST_MAGIC:
                raise RuntimeError(f"Bad NBD request magic: 0x{magic:08x}")

            if cmd_type == NBD_CMD_DISC:
                with self._lock:
                    self._flush_fn()
                return

            if cmd_type == NBD_CMD_FLUSH:
                with self._lock:
                    self._flush_fn()
                conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, 0, handle))
                continue

            # Validate 4KB sector alignment (or read-modify-write sub-4KB if unaligned)
            if cmd_type == NBD_CMD_WRITE:
                write_data = _recv_exact(conn, length)
                err_code = self._exec_write_range(offset, write_data)
                conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, err_code, handle))
            elif cmd_type == NBD_CMD_READ:
                read_data = self._exec_read_range(offset, length)
                conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, 0, handle) + read_data)
            elif cmd_type == NBD_CMD_TRIM:
                self._exec_trim_range(offset, length)
                conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, 0, handle))
            elif cmd_type == NBD_CMD_WRITE_ZEROES:
                err_code = self._exec_zero_range(offset, length)
                conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, err_code, handle))
            else:
                conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, errno.EINVAL, handle))

    def _exec_read_range(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        start_lba = offset // PAGE_BYTES
        end_lba = (offset + length + PAGE_BYTES - 1) // PAGE_BYTES
        out = bytearray()
        with self._lock:
            for lba in range(start_lba, end_lba):
                out.extend(self.target.read_lba(lba))
        rel_start = offset - (start_lba * PAGE_BYTES)
        return bytes(out[rel_start : rel_start + length])

    def _exec_write_range(self, offset: int, data: bytes) -> int:
        if len(data) == 0:
            return 0
        with self._lock:
            if self.controller.state == GuardState.RED:
                # Silicon WORM hardware write-protect -> return EROFS (30) / EIO (5)
                return errno.EROFS
            pos = 0
            cur_off = offset
            total = len(data)
            while pos < total:
                lba = cur_off // PAGE_BYTES
                in_page = cur_off % PAGE_BYTES
                take = min(PAGE_BYTES - in_page, total - pos)
                if in_page == 0 and take == PAGE_BYTES:
                    ok = self.target.write_lba(lba, data[pos : pos + PAGE_BYTES])
                else:
                    orig = bytearray(self.target.peek_lba_os_cached(lba))
                    orig[in_page : in_page + take] = data[pos : pos + take]
                    ok = self.target.write_lba(lba, bytes(orig))
                if not ok:
                    return errno.EROFS
                pos += take
                cur_off += take
        return 0

    def _exec_trim_range(self, offset: int, length: int) -> None:
        start_lba = (offset + PAGE_BYTES - 1) // PAGE_BYTES
        end_lba = (offset + length) // PAGE_BYTES
        with self._lock:
            for lba in range(start_lba, end_lba):
                self.target.trim_lba(lba)

    def _exec_zero_range(self, offset: int, length: int) -> int:
        start_lba = offset // PAGE_BYTES
        end_lba = (offset + length) // PAGE_BYTES
        with self._lock:
            if self.controller.state == GuardState.RED:
                return errno.EROFS
            for lba in range(start_lba, end_lba):
                self.target.write_zeroes_lba(lba)
        return 0
