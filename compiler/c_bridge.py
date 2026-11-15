"""Python ctypes bridge to the bare-metal C11 engine (libssd_guard.so / ssd_guard.dll).

Maps `ssd_guard_ctx_t` directly to NumPy arrays to verify bit-for-bit parity
across Layers 1-4 and executes native inference during FTL evaluation.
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
from compiler.python_ref_model import (
    ForwardTrace,
    register_active_c_lib,
    unregister_active_c_lib,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
C_ENGINE_DIR = REPO_ROOT / "c_engine"

_GCC_C11_FLAGS = (
    "-std=c11",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-pedantic",
    "-fno-math-errno",
    "-shared",
)
_VS_ROOTS = (
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022",
    r"C:\Program Files\Microsoft Visual Studio\2022",
)
_VS_EDITIONS = ("BuildTools", "Community", "Enterprise", "Professional")
_VCVARS_REL = r"VC\Auxiliary\Build\vcvars64.bat"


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


def _is_dll_fresh(dll_path: Path, sources: tuple[Path, ...]) -> bool:
    if not dll_path.exists():
        return False
    dll_mtime = dll_path.stat().st_mtime
    return all(dll_mtime >= src.stat().st_mtime for src in sources)


def _try_gcc_windows_dll(
    cc_bin: str, c_src: Path, candidates: tuple[Path, ...]
) -> Optional[Path]:
    for candidate in candidates:
        cmd = [cc_bin, *_GCC_C11_FLAGS, "-o", str(candidate), str(c_src)]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        if proc.returncode == 0:
            return candidate
    return None


def _find_vcvars64() -> Optional[Path]:
    for vs_root in _VS_ROOTS:
        for edition in _VS_EDITIONS:
            candidate = Path(vs_root) / edition / _VCVARS_REL
            if candidate.exists():
                return candidate
    return None


def _build_msvc_windows_dll(
    vcvars: Path, c_src: Path, candidates: tuple[Path, ...]
) -> Path:
    obj_path = C_ENGINE_DIR / "ssd_guard.obj"
    last_proc: Optional[subprocess.CompletedProcess[str]] = None
    for candidate in candidates:
        cmd = (
            f'call "{vcvars}" >nul && '
            f'cl.exe /nologo /std:c11 /O2 /arch:AVX2 /W4 /LD "{c_src}" '
            f'/Fe:"{candidate}" /Fo:"{obj_path}"'
        )
        proc = subprocess.run(
            cmd, shell=True, cwd=str(REPO_ROOT), capture_output=True, text=True
        )
        if proc.returncode == 0:
            return candidate
        last_proc = proc

    stdout = last_proc.stdout if last_proc else ""
    stderr = last_proc.stderr if last_proc else ""
    raise RuntimeError(f"Windows DLL build failed:\n{stdout}\n{stderr}")


def _build_windows_dll_if_needed(dll_path: Path) -> Path:
    """Build `ssd_guard.dll` natively on Windows via GCC/Clang (-O3) or MSVC BuildTools."""
    c_src = C_ENGINE_DIR / "ssd_guard.c"
    sources = (c_src, C_ENGINE_DIR / "weights_blob.h", C_ENGINE_DIR / "ssd_guard.h")
    if _is_dll_fresh(dll_path, sources):
        return dll_path

    candidates = (dll_path, C_ENGINE_DIR / f"ssd_guard_{os.getpid()}.dll")
    cc_bin = shutil.which(os.environ.get("CC", "gcc")) or shutil.which("clang")
    if cc_bin is not None:
        built = _try_gcc_windows_dll(cc_bin, c_src, candidates)
        if built is not None:
            return built

    vcvars = _find_vcvars64()
    if vcvars is None:
        raise RuntimeError(f"Cannot find GCC/Clang or MSVC vcvars64.bat for {dll_path}")
    return _build_msvc_windows_dll(vcvars, c_src, candidates)


def _resolve_default_lib_path() -> Path:
    sys_name = platform.system()
    if sys_name == "Windows":
        return _build_windows_dll_if_needed(C_ENGINE_DIR / "ssd_guard.dll")
    if sys_name == "Darwin":
        return C_ENGINE_DIR / "libssd_guard.dylib"

    so_path = C_ENGINE_DIR / "libssd_guard.so"
    if not so_path.exists():
        cc_bin = os.environ.get("CC", "gcc")
        c_src = C_ENGINE_DIR / "ssd_guard.c"
        cmd = [cc_bin, *_GCC_C11_FLAGS, "-fPIC", "-o", str(so_path), str(c_src)]
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
    return so_path


def _bind_cdll_signatures(lib: ctypes.CDLL) -> None:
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

    lib.ssd_guard_dma_repeat_body_hits.argtypes = [ctypes.c_char_p]
    lib.ssd_guard_dma_repeat_body_hits.restype = ctypes.c_uint16
    lib.ssd_guard_dma_repeat_prefix2k_hits.argtypes = [ctypes.c_char_p]
    lib.ssd_guard_dma_repeat_prefix2k_hits.restype = ctypes.c_uint16


def load_ssd_guard_cdll(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    """Load the compiled C11 shared library across Linux, macOS, or Windows."""
    resolved_path = lib_path if lib_path is not None else _resolve_default_lib_path()
    lib = ctypes.CDLL(str(resolved_path))
    _bind_cdll_signatures(lib)

    c_ctx_size = int(lib.ssd_guard_sizeof_ctx())
    py_ctx_size = ctypes.sizeof(SsdGuardCtx)
    assert c_ctx_size == py_ctx_size, (
        f"ABI struct size mismatch: C={c_ctx_size} vs ctypes={py_ctx_size}"
    )
    return lib


def _extract_forward_trace(
    ctx: SsdGuardCtx, carry_out: np.ndarray, prob_u16: int
) -> ForwardTrace:
    layer3_full = np.ctypeslib.as_array(ctx.h3).copy()
    attn_end = ATTN_DIM
    res_end = ATTN_DIM + (L3_OUT - ATTN_DIM - 16)

    return ForwardTrace(
        h1=np.ctypeslib.as_array(ctx.h1).copy(),
        h2=np.ctypeslib.as_array(ctx.h2).copy(),
        q=np.ctypeslib.as_array(ctx.q).copy(),
        k=np.ctypeslib.as_array(ctx.k).copy(),
        v=np.ctypeslib.as_array(ctx.v).copy(),
        ctx=np.ctypeslib.as_array(ctx.ctx).copy(),
        a_out=layer3_full[:, :attn_end].copy(),
        r_out=layer3_full[:, attn_end:res_end].copy(),
        c_out=layer3_full[:, res_end:L3_OUT].copy(),
        h3=layer3_full,
        u_w=np.ctypeslib.as_array(ctx.u_w).copy(),
        r_w=carry_out,
        h4=np.ctypeslib.as_array(ctx.h4).copy(),
        logits=np.ctypeslib.as_array(ctx.logits).copy(),
        prob_u16=prob_u16,
    )


class CSsdGuardEngine:
    """Stateful wrapper around bare-metal C11 `ssd_guard_infer_window`."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        self.lib = load_ssd_guard_cdll(lib_path)
        self.ctx = SsdGuardCtx()
        self.lib.ssd_guard_init(ctypes.byref(self.ctx))
        register_active_c_lib(self.lib)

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
        """Unload native shared library handle on Windows so rebuilds avoid LNK1104."""
        loaded_lib = getattr(self, "lib", None)
        if loaded_lib is None:
            return

        unregister_active_c_lib(loaded_lib)
        self.lib = None
        if platform.system() != "Windows":
            return

        handle = getattr(loaded_lib, "_handle", None)
        if handle:
            ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(handle))

    def infer_fast(self, x_win: np.ndarray, update_state: bool = True) -> SsdGuardResult:
        """Run C inference returning the 8 logits and calibrated u16 probability."""
        x_contig = np.ascontiguousarray(x_win, dtype=np.int8)
        assert x_contig.shape == (SEQ_LEN, D_IN)

        result = SsdGuardResult()
        x_ptr = x_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
        self.lib.ssd_guard_infer_window(
            ctypes.byref(self.ctx),
            x_ptr,
            bool(update_state),
            ctypes.byref(result),
        )
        return result

    def forward_window(self, x_win: np.ndarray, update_state: bool = True) -> ForwardTrace:
        """Run C11 inference and extract every internal layer tensor into a ForwardTrace."""
        x_contig = np.ascontiguousarray(x_win, dtype=np.int8)
        assert x_contig.shape == (SEQ_LEN, D_IN)

        saved_carry = np.ctypeslib.as_array(self.ctx.carry).copy()
        result = SsdGuardResult()
        x_ptr = x_contig.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

        self.lib.ssd_guard_infer_window(
            ctypes.byref(self.ctx), x_ptr, True, ctypes.byref(result)
        )
        carry_out = np.ctypeslib.as_array(self.ctx.carry).copy()

        if not update_state:
            np.ctypeslib.as_array(self.ctx.carry)[:] = saved_carry
            res_frozen = SsdGuardResult()
            self.lib.ssd_guard_infer_window(
                ctypes.byref(self.ctx), x_ptr, False, ctypes.byref(res_frozen)
            )
            assert np.array_equal(np.ctypeslib.as_array(self.ctx.carry), saved_carry)
            assert int(res_frozen.prob_attack_u16) == int(result.prob_attack_u16)

        return _extract_forward_trace(self.ctx, carry_out, int(result.prob_attack_u16))
