"""Live Linux NBD (Network Block Device) Server Backed by CoW FTL & C11 `ssd_guard`.

Implements the Linux/QEMU NBD Fixed Newstyle protocol over TCP (`127.0.0.1`) so:
  1. QEMU NVMe (`-drive driver=nbd,host=127.0.0.1,port=10809`) with `SSDSILICONGUARD01`
  2. Linux `nbd-client 127.0.0.1 10809 /dev/nbd0` + `mkfs.ext4` + real VFS mount

route real 4KB block reads, writes, `TRIM`, and `WriteZeroes` requests directly
through the CoW FTL simulator and the C11 `ssd_guard.c` state machine.
"""

from __future__ import annotations

from contextlib import suppress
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
NBD_MAGIC = 0x4E42444D41474943  # b"NBDMAGIC"
IHAVEOPT = 0x49484156454F5054  # b"IHAVEOPT"
NBD_OPT_REPLY_MAGIC = 0x3E889045565A9

NBD_FLAG_FIXED_NEWSTYLE = 1 << 0
NBD_FLAG_NO_ZEROES = 1 << 1

NBD_FLAG_HAS_FLAGS = 1 << 0
NBD_FLAG_SEND_FLUSH = 1 << 2
NBD_FLAG_SEND_TRIM = 1 << 5
NBD_FLAG_SEND_WRITE_ZEROES = 1 << 6

NBD_OPT_EXPORT_NAME = 1
NBD_OPT_ABORT = 2
NBD_OPT_INFO = 6
NBD_OPT_GO = 7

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

MAX_PAYLOAD_BYTES = 32 * 1024 * 1024


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("NBD client closed connection")
        buf.extend(chunk)
    return bytes(buf)


class NbdCowFtlServer:
    """Single-client synchronous NBD server wrapping CoW FTL and C11 guard state."""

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
        self.errors: list[str] = []
        self.guest_active = False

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

    def flush_room(self) -> None:
        """Submit any buffered partial window outside the guest's attack trace."""
        with self._lock:
            self._flush_fn()

    def stop(self) -> None:
        self.guest_active = False
        self.flush_room()
        self._stop_event.set()
        with suppress(OSError):
            self._sock.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _serve_single_client(self, conn: socket.socket) -> None:
        client_errors = (OSError, RuntimeError, ValueError, LookupError, struct.error)
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._handle_client(conn)
        except EOFError:
            return
        except client_errors as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            with suppress(OSError):
                conn.close()

    def _serve_loop(self) -> None:
        self._sock.settimeout(0.5)
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            self._serve_single_client(conn)

    def _send_opt_reply(
        self,
        conn: socket.socket,
        opt: int,
        rep_type: int,
        payload: bytes = b"",
    ) -> None:
        hdr = struct.pack(">QIII", NBD_OPT_REPLY_MAGIC, opt, rep_type, len(payload))
        conn.sendall(hdr + payload)

    def _reply_export_info(self, conn: socket.socket, opt: int) -> None:
        info_export = struct.pack(
            ">HQH", NBD_INFO_EXPORT, self.export_size_bytes, self.transmission_flags
        )
        self._send_opt_reply(conn, opt, NBD_REP_INFO, info_export)

        info_bs = struct.pack(
            ">HIII", NBD_INFO_BLOCK_SIZE, PAGE_BYTES, PAGE_BYTES, MAX_PAYLOAD_BYTES
        )
        self._send_opt_reply(conn, opt, NBD_REP_INFO, info_bs)
        self._send_opt_reply(conn, opt, NBD_REP_ACK)

    def _step_handshake_option(
        self,
        conn: socket.socket,
        no_zeroes: bool,
    ) -> Optional[bool]:
        ihave, opt, opt_len = struct.unpack(">QII", _recv_exact(conn, 16))
        if ihave != IHAVEOPT:
            raise RuntimeError("Invalid NBD option magic")
        if opt_len > 0:
            _ = _recv_exact(conn, opt_len)

        if opt == NBD_OPT_EXPORT_NAME:
            padding = b"" if no_zeroes else (b"\x00" * 124)
            resp = struct.pack(">QH", self.export_size_bytes, self.transmission_flags)
            conn.sendall(resp + padding)
            return True

        if opt in (NBD_OPT_GO, NBD_OPT_INFO):
            self._reply_export_info(conn, opt)
            return True if opt == NBD_OPT_GO else None

        if opt == NBD_OPT_ABORT:
            self._send_opt_reply(conn, opt, NBD_REP_ACK)
            return False

        self._send_opt_reply(conn, opt, NBD_REP_ERR_UNSUP)
        return None

    def _negotiate_handshake(self, conn: socket.socket) -> bool:
        greeting = struct.pack(
            ">QQH", NBD_MAGIC, IHAVEOPT, NBD_FLAG_FIXED_NEWSTYLE | NBD_FLAG_NO_ZEROES
        )
        conn.sendall(greeting)
        client_flags = struct.unpack(">I", _recv_exact(conn, 4))[0]
        no_zeroes = bool(client_flags & NBD_FLAG_NO_ZEROES)

        while True:
            outcome = self._step_handshake_option(conn, no_zeroes)
            if outcome is not None:
                return outcome

    def _handle_client(self, conn: socket.socket) -> None:
        if not self._negotiate_handshake(conn):
            return

        while not self._stop_event.is_set():
            req_hdr = _recv_exact(conn, 28)
            magic, _flags, cmd_type, handle, offset, length = struct.unpack(
                ">IHHQQI", req_hdr
            )
            if magic != NBD_REQUEST_MAGIC:
                raise RuntimeError(f"Bad NBD request magic: 0x{magic:08x}")

            if cmd_type == NBD_CMD_DISC:
                self.flush_room()
                return

            self._dispatch_transmission_cmd(conn, cmd_type, handle, offset, length)

    def _dispatch_transmission_cmd(
        self,
        conn: socket.socket,
        cmd_type: int,
        handle: int,
        offset: int,
        length: int,
    ) -> None:
        if cmd_type == NBD_CMD_FLUSH:
            # NVMe Flush commits volatile buffers without padding the 128-op window.
            conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, 0, handle))
            return

        if cmd_type == NBD_CMD_WRITE:
            write_data = _recv_exact(conn, length)
            err_code = self._exec_write_range(offset, write_data)
            conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, err_code, handle))
            return

        if cmd_type == NBD_CMD_READ:
            read_data = self._exec_read_range(offset, length)
            reply = struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, 0, handle)
            conn.sendall(reply + read_data)
            return

        if cmd_type == NBD_CMD_TRIM:
            self._exec_trim_range(offset, length)
            conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, 0, handle))
            return

        if cmd_type == NBD_CMD_WRITE_ZEROES:
            err_code = self._exec_zero_range(offset, length)
            conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, err_code, handle))
            return

        conn.sendall(struct.pack(">IIQ", NBD_SIMPLE_REPLY_MAGIC, errno.EINVAL, handle))

    def _exec_read_range(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        start_lba = offset // PAGE_BYTES
        end_lba = (offset + length + PAGE_BYTES - 1) // PAGE_BYTES
        out = bytearray()
        is_aligned_4k = length == PAGE_BYTES and offset % PAGE_BYTES == 0
        audit_only = is_aligned_4k and not self.guest_active
        reader = self.drive.read_lba_bytes if audit_only else self.target.read_lba

        with self._lock:
            for lba in range(start_lba, end_lba):
                out.extend(reader(lba))

        rel_start = offset - (start_lba * PAGE_BYTES)
        return bytes(out[rel_start : rel_start + length])

    def _write_single_chunk(self, lba: int, in_page: int, chunk: bytes) -> bool:
        if in_page == 0 and len(chunk) == PAGE_BYTES:
            return self.target.write_lba(lba, chunk)
        orig = bytearray(self.target.peek_lba_os_cached(lba))
        orig[in_page : in_page + len(chunk)] = chunk
        return self.target.write_lba(lba, bytes(orig))

    def _write_unlocked_span(self, offset: int, data: bytes) -> int:
        if self.controller.state == GuardState.RED:
            return errno.EROFS
        pos = 0
        cur_off = offset
        total = len(data)
        while pos < total:
            lba = cur_off // PAGE_BYTES
            in_page = cur_off % PAGE_BYTES
            take = min(PAGE_BYTES - in_page, total - pos)
            if not self._write_single_chunk(lba, in_page, data[pos : pos + take]):
                return errno.EROFS
            pos += take
            cur_off += take
        return 0

    def _exec_write_range(self, offset: int, data: bytes) -> int:
        if not data:
            return 0
        with self._lock:
            return self._write_unlocked_span(offset, data)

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
