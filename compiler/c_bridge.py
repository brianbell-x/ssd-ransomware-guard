"""Python ctypes Bridge to Bare-Metal C11 Engine (libssd_guard.so / ssd_guard.dll).

Maps `ssd_guard_ctx_t` directly to numpy arrays to verify 100% bit-for-bit parity
(`max_abs_diff == 0`) across every internal Layer 1, Layer 2, Layer 3, and Layer 4
tensor, and executes high-speed native inference during dirty-drive FTL evaluation.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from compiler.compile_weights import (
    ATTN_DIM,
    CARRY_DIM,
    D_IN,
    L1_OUT,
    L2_OUT,
    L3_OUT,
    L4_HID,
    L4_OUT,
    POOL_DIM,
    SEQ_LEN,
    TELEM_DIM,
)
from compiler.python_ref_model import ForwardTrace

REPO_ROOT = Path(__file__).resolve().parent.parent
C_ENGINE_DIR = REPO_ROOT / "c_engine"


class SsdGuardCtx(ctypes.Structure):
    """Exact ABI mirror of `typedef struct ssd_guard_ctx` in `c_engine/ssd_guard.h`."""

    _fields_ = [
        ("carry", ctypes.c_int8 * CARRY_DIM),
        ("h1", (ctypes.c_int8 * L1_OUT) * SEQ_LEN),
        ("telem_scaled", (ctypes.c_int8 * TELEM_DIM) * SEQ_LEN),
        ("h2", (ctypes.c_int8 * L2_OUT) * SEQ_LEN),
        ("q", (ctypes.c_int8 * ATTN_DIM) * SEQ_LEN),
        ("k", (ctypes.c_int8 * ATTN_DIM) * SEQ_LEN),
        ("v", (ctypes.c_int8 * ATTN_DIM) * SEQ_LEN),
        ("ctx", (ctypes.c_int8 * ATTN_DIM) * SEQ_LEN),
        ("h3", (ctypes.c_int8 * L3_OUT) * SEQ_LEN),
        ("u_w", ctypes.c_int8 * POOL_DIM),
        ("h4", ctypes.c_int8 * L4_HID),
        ("logits", ctypes.c_int32 * L4_OUT),
        ("w_col", ctypes.c_int8 * D_IN),
        ("conv_acc", ctypes.c_int32 * SEQ_LEN),
        ("prob_attack_u16", ctypes.c_uint16),
        ("predicted_class", ctypes.c_uint8),
        ("reserved_pad", ctypes.c_uint8),
    ]


class SsdGuardResult(ctypes.Structure):
    """Exact ABI mirror of `typedef struct ssd_guard_result` in `c_engine/ssd_guard.h`."""

    _fields_ = [
        ("logits", ctypes.c_int32 * L4_OUT),
        ("prob_attack_u16", ctypes.c_uint16),
        ("predicted_class", ctypes.c_uint8),
        ("is_yellow_or_above", ctypes.c_uint8),
        ("is_red_threshold", ctypes.c_uint8),
    ]


def _build_windows_dll_if_needed(dll_path: Path) -> Path:
    """Build `ssd_guard.dll` natively on Windows via GCC/Clang (-O3) or MSVC BuildTools."""
    c_src = C_ENGINE_DIR / "ssd_guard.c"
    hdr_blob = C_ENGINE_DIR / "weights_blob.h"
    hdr_api = C_ENGINE_DIR / "ssd_guard.h"

    if dll_path.exists():
        dll_mtime = dll_path.stat().st_mtime
        if (
            dll_mtime >= c_src.stat().st_mtime
            and dll_mtime >= hdr_blob.stat().st_mtime
            and dll_mtime >= hdr_api.stat().st_mtime
        ):
            return dll_path

    cc_bin = shutil.which(os.environ.get("CC", "gcc")) or shutil.which("clang")
    if cc_bin is not None:
        for candidate in (dll_path, C_ENGINE_DIR / f"ssd_guard_{os.getpid()}.dll"):
            proc = subprocess.run(
                [
                    cc_bin,
                    "-std=c11",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    "-fno-math-errno",
                    "-shared",
                    "-o",
                    str(candidate),
                    str(c_src),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                return candidate

    vcvars_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    vcvars = next((p for p in vcvars_candidates if p.exists()), None)
    if vcvars is None:
        raise RuntimeError(f"Cannot find GCC/Clang or MSVC vcvars64.bat to compile {dll_path}")

    for candidate in (dll_path, C_ENGINE_DIR / f"ssd_guard_{os.getpid()}.dll"):
        cmd = (
            f'call "{vcvars}" >nul && '
            f'cl.exe /nologo /std:c11 /O2 /arch:AVX2 /W4 /LD "{c_src}" '
            f'/Fe:"{candidate}" /Fo:"{C_ENGINE_DIR / "ssd_guard.obj"}"'
        )
        proc = subprocess.run(
            cmd, shell=True, cwd=str(REPO_ROOT), capture_output=True, text=True
        )
        if proc.returncode == 0:
            return candidate
    raise RuntimeError(f"Windows DLL build failed:\n{proc.stdout}\n{proc.stderr}")


def load_ssd_guard_cdll(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load the compiled C11 shared library across Linux, macOS, or Windows."""
    if lib_path is None:
        sys_name = platform.system()
        if sys_name == "Windows":
            lib_path = _build_windows_dll_if_needed(C_ENGINE_DIR / "ssd_guard.dll")
        elif sys_name == "Darwin":
            lib_path = C_ENGINE_DIR / "libssd_guard.dylib"
        else:
            lib_path = C_ENGINE_DIR / "libssd_guard.so"
            if not lib_path.exists():
                subprocess.run(
                    [
                        os.environ.get("CC", "gcc"),
                        "-std=c11",
                        "-O3",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-pedantic",
                        "-fno-math-errno",
                        "-shared",
                        "-fPIC",
                        "-o",
                        str(lib_path),
                        str(C_ENGINE_DIR / "ssd_guard.c"),
                    ],
                    check=True,
                    cwd=str(REPO_ROOT),
                )

    lib = ctypes.CDLL(str(lib_path))

    lib.ssd_guard_init.argtypes = [ctypes.POINTER(SsdGuardCtx)]
    lib.ssd_guard_init.restype = None

    lib.ssd_guard_reset_carry.argtypes = [ctypes.POINTER(SsdGuardCtx)]
    lib.ssd_guard_reset_carry.restype = None

    lib.ssd_guard_infer_window.argtypes = [
        ctypes.POINTER(SsdGuardCtx),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_bool,
        ctypes.POINTER(SsdGuardResult),
    ]
    lib.ssd_guard_infer_window.restype = None

    lib.ssd_guard_sizeof_ctx.argtypes = []
    lib.ssd_guard_sizeof_ctx.restype = ctypes.c_size_t

    lib.ssd_guard_sizeof_weights.argtypes = []
    lib.ssd_guard_sizeof_weights.restype = ctypes.c_size_t

    lib.ssd_guard_total_sram_bytes.argtypes = []
    lib.ssd_guard_total_sram_bytes.restype = ctypes.c_size_t

    c_ctx_size = int(lib.ssd_guard_sizeof_ctx())
    py_ctx_size = ctypes.sizeof(SsdGuardCtx)
    assert c_ctx_size == py_ctx_size, (
        f"ABI struct size mismatch: C sizeof(ssd_guard_ctx_t)={c_ctx_size} vs ctypes={py_ctx_size}"
    )
    return lib


class CSsdGuardEngine:
    """Stateful wrapper around bare-metal C11 `ssd_guard_infer_window`."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        self.lib = load_ssd_guard_cdll(lib_path)
        self.ctx = SsdGuardCtx()
        self.lib.ssd_guard_init(ctypes.byref(self.ctx))

    @property
    def sizeof_ctx(self) -> int:
        return int(self.lib.ssd_guard_sizeof_ctx())

    @property
    def sizeof_weights(self) -> int:
        return int(self.lib.ssd_guard_sizeof_weights())

    @property
    def total_sram_bytes(self) -> int:
        return int(self.lib.ssd_guard_total_sram_bytes())

    @property
    def carry(self) -> np.ndarray:
        return np.ctypeslib.as_array(self.ctx.carry).copy()

    def reset_state(self) -> None:
        self.lib.ssd_guard_reset_carry(ctypes.byref(self.ctx))

    def close(self) -> None:
        """Unload native shared library handle on Windows so rebuilds never hit LNK1104."""
        if getattr(self, "lib", None) is not None and platform.system() == "Windows":
            handle = getattr(self.lib, "_handle", None)
            if handle:
                ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(handle))
            self.lib = None

    def infer_fast(self, x_win: np.ndarray, update_state: bool = True) -> SsdGuardResult:
        """Fast C inference returning only the 8 logits and calibrated u16 probability."""
        x_contig = np.ascontiguousarray(x_win, dtype=np.int8)
        assert x_contig.shape == (SEQ_LEN, D_IN)
        res = SsdGuardResult()
        x_ptr = x_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
        self.lib.ssd_guard_infer_window(
            ctypes.byref(self.ctx),
            x_ptr,
            bool(update_state),
            ctypes.byref(res),
        )
        return res

    def forward_window(self, x_win: np.ndarray, update_state: bool = True) -> ForwardTrace:
        """Run C11 inference and extract every internal layer tensor into a ForwardTrace."""
        x_contig = np.ascontiguousarray(x_win, dtype=np.int8)
        assert x_contig.shape == (SEQ_LEN, D_IN)

        saved_carry = np.ctypeslib.as_array(self.ctx.carry).copy()
        res = SsdGuardResult()
        x_ptr = x_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

        # Commit carry to read r_w; if update_state is False, verify non-update mode too
        self.lib.ssd_guard_infer_window(
            ctypes.byref(self.ctx),
            x_ptr,
            True,
            ctypes.byref(res),
        )
        r_w = np.ctypeslib.as_array(self.ctx.carry).copy()

        if not update_state:
            np.ctypeslib.as_array(self.ctx.carry)[:] = saved_carry
            res_no_upd = SsdGuardResult()
            self.lib.ssd_guard_infer_window(
                ctypes.byref(self.ctx),
                x_ptr,
                False,
                ctypes.byref(res_no_upd),
            )
            assert np.array_equal(np.ctypeslib.as_array(self.ctx.carry), saved_carry)
            assert int(res_no_upd.prob_attack_u16) == int(res.prob_attack_u16)

        h1 = np.ctypeslib.as_array(self.ctx.h1).copy()
        h2 = np.ctypeslib.as_array(self.ctx.h2).copy()
        q = np.ctypeslib.as_array(self.ctx.q).copy()
        k = np.ctypeslib.as_array(self.ctx.k).copy()
        v = np.ctypeslib.as_array(self.ctx.v).copy()
        ctx_arr = np.ctypeslib.as_array(self.ctx.ctx).copy()
        h3 = np.ctypeslib.as_array(self.ctx.h3).copy()
        u_w = np.ctypeslib.as_array(self.ctx.u_w).copy()
        h4 = np.ctypeslib.as_array(self.ctx.h4).copy()
        logits = np.ctypeslib.as_array(self.ctx.logits).copy()

        return ForwardTrace(
            h1=h1,
            h2=h2,
            q=q,
            k=k,
            v=v,
            ctx=ctx_arr,
            a_out=h3[:, 0:64].copy(),
            r_out=h3[:, 64:96].copy(),
            c_out=h3[:, 96:112].copy(),
            h3=h3,
            u_w=u_w,
            r_w=r_w,
            h4=h4,
            logits=logits,
            prob_u16=int(res.prob_attack_u16),
        )
