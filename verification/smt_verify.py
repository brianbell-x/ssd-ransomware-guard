"""Tier 2 White-Box SMT Formal Verification & Adversarial Evasion Synthesizer (Z3).

Encodes the exact compiled ternary integer network (`CompiledNetwork`) into Z3
piecewise-linear integer arithmetic assuming a white-box adversary knows every
ternary weight, bias, bit-shift, attention threshold, stride kernel, and LUT entry.

Formally proves:
  - Theorem 1 (In-Place Encryption & Fake-Header Non-Evasion):
      Across >= 16 causal Read-Modify-Write structured LBAs spanning >= 2 format
      families (NTFS + SQLite + PDF) with `High_Entropy_Tail_New == +1`, NO 64-byte
      `New_Header` bitstring in {0, 1}^512 can evade the `YELLOW` shadow-pinning
      threshold (P >= 0.65). -> UNSAT.

  - Theorem 2 (Benign In-Place DB Mutation Safety):
      Across pure valid in-place SQLite / PostgreSQL page updates (`Old == DB`,
      `New == Valid_DB` with arbitrary symbolic wildcard payload bits in {0, 1}^512,
      `High_Entropy_Tail_New == -1`, zero `TRIM`/`Format`/`WriteZeroes`), NO valid DB
      page mutation sequence can ever trigger `RED` WORM lockdown (P >= 0.96). -> UNSAT.

  - Theorem 3 (v2 Hardening Guarantees):
      Proves Cold-Epoch hot-scratch safety (3A), blind low-entropy armor structure-collapse
      non-evasion (3B), and surgical header grammar-drop non-evasion (3C). -> UNSAT.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import z3

from compiler.compile_weights import (
    ATTN_DIM,
    ATTN_HEADS,
    CARRY_DIM,
    CONV_KERNEL,
    CONV_OUT_CHANNELS,
    D_IN,
    HEAD_DIM,
    L4_HID,
    L4_OUT,
    POOL_DIM,
    RES_DIM,
    SEQ_LEN,
    TELEM_DIM,
    CompiledNetwork,
    compile_network,
)
from compiler.python_ref_model import (
    NVMeOpcode,
    PAGE_BYTES,
    encode_io_event,
    lba_extent_hash8,
    lookup_prob_lut_u16,
)
from compiler.signatures import (
    HEADER_BITS,
    HEADER_BYTES,
    SIGNATURE_BANK,
    generate_canonical_header,
)

YELLOW_PROB_U16 = 42598
RED_PROB_U16 = 62915
SOLVER_TIMEOUT_MS = 60_000
MAX_CLIP_ACT = 127
ATK_LOGIT_IDX = 7

OLD_HDR_SLICE = slice(0, 512)
NEW_HDR_SLICE = slice(512, 1024)
OLD_ENT_SLICE = slice(1024, 1026)
NEW_ENT_SLICE = slice(1028, 1030)
NEW_TELEM_SLICE = slice(1028, 1040)
DELTA_ENT_SLICE = slice(1032, 1036)
UNIF_SLICE = slice(1036, 1040)
HASH8_SLICE = slice(1048, 1056)

IDX_IS_READ = 1040
IDX_IS_WRITE = 1041
IDX_HI_ENT_TAIL = 1047
IDX_OLD_REP_HI = 1056
IDX_NEW_REP_LO = 1057
IDX_COLD_A = 1058
IDX_COLD_B = 1059

SIG_NTFS = 0
SIG_SQLITE_HDR = 24
SIG_SQLITE_BTREE = 25
SIG_PG_HEAP = 31
SIG_PDF_DOC = 44
SIG_ZIP_DOC = 46
SIG_ELF64 = 97
RECOGNIZED_STRUCT_SIGS = 112


@dataclass
class SymLinExpr:
    """Exact affine integer expression with tight [lo, hi] interval bounds."""

    const_bias: int
    coeffs: Dict[int, int]
    var_refs: Dict[int, z3.ArithRef]
    var_bounds: Dict[int, Tuple[int, int]]
    lo: int
    hi: int

    @property
    def is_const(self) -> bool:
        return len(self.coeffs) == 0 or (self.lo == self.hi)

    @property
    def const_val(self) -> int:
        assert self.is_const
        return int(self.lo) if self.coeffs else int(self.const_bias)

    def canonical_key(self) -> Tuple[Any, ...]:
        if self.is_const:
            return ("C", self.const_val)
        return ("L", self.const_bias, tuple(sorted(self.coeffs.items())))

    def to_z3(self, ctx: Optional[z3.Context] = None) -> z3.ArithRef:
        if self.is_const:
            return z3.IntVal(self.const_val, ctx=ctx)

        parts: List[z3.ArithRef] = []
        for vid in sorted(self.coeffs.keys()):
            coeff = self.coeffs[vid]
            zvar = self.var_refs[vid]
            if coeff == 1:
                parts.append(zvar)
            elif coeff == -1:
                parts.append(-zvar)
            else:
                parts.append(coeff * zvar)

        expr = z3.Sum(parts) if len(parts) > 1 else parts[0]
        if self.const_bias != 0:
            expr = expr + self.const_bias
        return expr


def _const(val: int) -> SymLinExpr:
    ival = int(val)
    return SymLinExpr(
        const_bias=ival,
        coeffs={},
        var_refs={},
        var_bounds={},
        lo=ival,
        hi=ival,
    )


def _atom(
    vid: int,
    z3_var: z3.ArithRef,
    lo: int,
    hi: int,
    scale: int = 1,
    offset: int = 0,
) -> SymLinExpr:
    if lo == hi or scale == 0:
        return _const(offset + scale * lo)

    bound_lo = offset + (scale * lo if scale > 0 else scale * hi)
    bound_hi = offset + (scale * hi if scale > 0 else scale * lo)
    return SymLinExpr(
        const_bias=int(offset),
        coeffs={vid: int(scale)},
        var_refs={vid: z3_var},
        var_bounds={vid: (int(lo), int(hi))},
        lo=int(bound_lo),
        hi=int(bound_hi),
    )


def _accumulate_term(
    weight: int,
    expr: SymLinExpr,
    coeffs: Dict[int, int],
    var_refs: Dict[int, z3.ArithRef],
    var_bounds: Dict[int, Tuple[int, int]],
) -> int:
    if weight == 0:
        return 0
    if expr.is_const:
        return weight * expr.const_val

    for vid, var_coeff in expr.coeffs.items():
        merged = coeffs.get(vid, 0) + weight * var_coeff
        if merged == 0:
            coeffs.pop(vid, None)
            var_refs.pop(vid, None)
            var_bounds.pop(vid, None)
        else:
            coeffs[vid] = merged
            var_refs[vid] = expr.var_refs[vid]
            var_bounds[vid] = expr.var_bounds[vid]
    return weight * expr.const_bias


def _linear_comb(
    terms: Sequence[Tuple[int, SymLinExpr]], bias: int = 0
) -> SymLinExpr:
    """Exact affine combination collecting like terms and interval bounds."""
    const_acc = int(bias)
    coeffs: Dict[int, int] = {}
    var_refs: Dict[int, z3.ArithRef] = {}
    var_bounds: Dict[int, Tuple[int, int]] = {}

    for weight, expr in terms:
        const_acc += _accumulate_term(
            int(weight), expr, coeffs, var_refs, var_bounds
        )

    if not coeffs:
        return _const(const_acc)

    lo_sum = const_acc
    hi_sum = const_acc
    for vid, coeff in coeffs.items():
        var_lo, var_hi = var_bounds[vid]
        if coeff > 0:
            lo_sum += coeff * var_lo
            hi_sum += coeff * var_hi
        else:
            lo_sum += coeff * var_hi
            hi_sum += coeff * var_lo

    if lo_sum == hi_sum:
        return _const(lo_sum)
    return SymLinExpr(const_acc, coeffs, var_refs, var_bounds, lo_sum, hi_sum)


def _verify_head34_monotonicity(net: CompiledNetwork) -> None:
    """Verify Heads 3 & 4 are monotone non-negative into logit[7] and bypass carry."""
    head3_pool = slice(32, 48)
    head4_pool = slice(96, 112)
    head34_attn = slice(32, 64)
    head12_attn = slice(0, 32)

    for src_u in net.carry_src_idx.tolist():
        in_head3 = 32 <= src_u < 48
        in_head4 = 96 <= src_u < 112
        assert not (in_head3 or in_head4), (
            f"Head 3/4 pooled dim {src_u} unexpectedly feeds recurrent carry!"
        )

    assert np.all(net.WO[head34_attn, head12_attn] == 0)
    assert np.all(net.WO[head34_attn, head34_attn] >= 0)

    for pool_slice in (head3_pool, head4_pool):
        sub_w4a = net.W4a[pool_slice, :]
        assert np.all(sub_w4a >= 0), "Negative weight in W4a from Head 3/4!"
        touched_h4 = np.flatnonzero(np.any(sub_w4a > 0, axis=0))
        for hid_idx in touched_h4.tolist():
            assert int(net.W4b[hid_idx, ATK_LOGIT_IDX]) >= 0, (
                f"Head 3/4 touches h4[{hid_idx}] with negative weight in logit[7]!"
            )


class Z3NetworkCompiler:
    """Compiles exact 4-layer integer forward pass constraints into a Z3 Solver."""

    def __init__(
        self, solver: z3.Solver, net: CompiledNetwork, prefix: str = "g"
    ) -> None:
        self.solver = solver
        self.ctx = solver.ctx
        self.net = net
        self.prefix = prefix
        self._next_vid = 1
        self._relu_memo: Dict[Tuple[int, Tuple[Any, ...]], SymLinExpr] = {}
        self._max_memo: Dict[Tuple[Tuple[Any, ...], ...], SymLinExpr] = {}

    def fresh_binary_bipolar_vec(self, count: int, tag: str) -> List[SymLinExpr]:
        """Allocate `count` binary variables mapped to bipolar `2*b - 1` in {-1, +1}."""
        out: List[SymLinExpr] = []
        for idx in range(count):
            vid = self._next_vid
            self._next_vid += 1
            bit_var = z3.Int(f"{self.prefix}_{tag}_{idx}_{vid}", ctx=self.ctx)
            self.solver.add(bit_var >= 0, bit_var <= 1)
            out.append(_atom(vid, bit_var, 0, 1, scale=2, offset=-1))
        return out

    def _fresh_bounded_var(self, tag: str, lo: int, hi: int) -> SymLinExpr:
        if lo == hi:
            return _const(lo)
        vid = self._next_vid
        self._next_vid += 1
        zvar = z3.Int(f"{self.prefix}_{tag}_{vid}", ctx=self.ctx)
        self.solver.add(zvar >= lo, zvar <= hi)
        return _atom(vid, zvar, lo, hi, scale=1, offset=0)

    def clipped_relu(
        self, sum_val: SymLinExpr, shift: int, tag: str = "relu"
    ) -> SymLinExpr:
        """Exact ClippedReLU(sum_val >> shift, 0, 127) with canonical memoization."""
        step = 1 << int(shift)
        if sum_val.hi <= step - 1:
            return _const(0)
        if sum_val.lo >= MAX_CLIP_ACT * step:
            return _const(MAX_CLIP_ACT)
        if sum_val.is_const:
            return _const(min(MAX_CLIP_ACT, max(sum_val.const_val, 0) >> int(shift)))

        lo_out = max(0, min(MAX_CLIP_ACT, max(sum_val.lo, 0) >> int(shift)))
        hi_out = max(0, min(MAX_CLIP_ACT, max(sum_val.hi, 0) >> int(shift)))
        if lo_out == hi_out:
            return _const(lo_out)

        mkey = (int(shift), sum_val.canonical_key())
        if mkey in self._relu_memo:
            return self._relu_memo[mkey]

        out_expr = self._fresh_bounded_var(tag, lo_out, hi_out)
        sum_z3 = sum_val.to_z3(self.ctx)
        out_z3 = out_expr.to_z3(self.ctx)

        if sum_val.lo <= step - 1:
            self.solver.add(z3.Implies(sum_z3 <= step - 1, out_z3 == 0))
        if sum_val.hi >= MAX_CLIP_ACT * step:
            self.solver.add(
                z3.Implies(sum_z3 >= MAX_CLIP_ACT * step, out_z3 == MAX_CLIP_ACT)
            )

        self.solver.add(step * out_z3 <= z3.If(sum_z3 < 0, 0, sum_z3, self.ctx))
        interior_cond = z3.And(sum_z3 >= step, sum_z3 < MAX_CLIP_ACT * step)
        interior_bounds = z3.And(
            step * out_z3 <= sum_z3, sum_z3 <= step * out_z3 + (step - 1)
        )
        self.solver.add(z3.Implies(interior_cond, interior_bounds))
        self._relu_memo[mkey] = out_expr
        return out_expr

    def sym_max_vec(
        self, vals: Sequence[SymLinExpr], tag: str = "max"
    ) -> SymLinExpr:
        """Exact maximum over a sequence of SymLinExprs in [0, 127]."""
        const_max = 0
        hi_all = 0
        sym_items: List[SymLinExpr] = []
        for val_expr in vals:
            hi_all = max(hi_all, val_expr.hi)
            if val_expr.is_const:
                const_max = max(const_max, val_expr.const_val)
            else:
                const_max = max(const_max, val_expr.lo)
                sym_items.append(val_expr)

        if not sym_items or const_max == hi_all:
            return _const(const_max)

        dedup: Dict[Tuple[Any, ...], SymLinExpr] = {}
        for val_expr in sym_items:
            if val_expr.hi > const_max:
                dedup[val_expr.canonical_key()] = val_expr
        if not dedup:
            return _const(const_max)

        mkey = (*sorted(dedup.keys()), ("C", const_max))
        if mkey in self._max_memo:
            return self._max_memo[mkey]

        max_expr = self._fresh_bounded_var(tag, const_max, hi_all)
        max_z3 = max_expr.to_z3(self.ctx)
        or_clauses = [max_z3 == const_max]
        for val_expr in dedup.values():
            val_z3 = val_expr.to_z3(self.ctx)
            self.solver.add(max_z3 >= val_z3)
            or_clauses.append(max_z3 == val_z3)

        self.solver.add(z3.Or(*or_clauses))
        self._max_memo[mkey] = max_expr
        return max_expr

    def sym_product_nonneg(
        self,
        lhs: SymLinExpr,
        rhs: SymLinExpr,
        tag: str = "prod",
        monotone_lower_bound: bool = False,
    ) -> SymLinExpr:
        """Product of two non-negative SymLinExprs in [0, 127]."""
        if lhs.hi == 0 or rhs.hi == 0:
            return _const(0)
        if lhs.is_const and rhs.is_const:
            return _const(lhs.const_val * rhs.const_val)
        if lhs.is_const:
            return _linear_comb([(lhs.const_val, rhs)], 0)
        if rhs.is_const:
            return _linear_comb([(rhs.const_val, lhs)], 0)

        if monotone_lower_bound:
            return _linear_comb(
                [(lhs.lo, rhs), (rhs.lo, lhs)], -(lhs.lo * rhs.lo)
            )

        prod_expr = self._fresh_bounded_var(
            tag, lhs.lo * rhs.lo, lhs.hi * rhs.hi
        )
        prod_z3 = prod_expr.to_z3(self.ctx)
        lhs_z3 = lhs.to_z3(self.ctx)
        rhs_z3 = rhs.to_z3(self.ctx)

        self.solver.add(
            prod_z3 >= lhs.lo * rhs_z3 + rhs.lo * lhs_z3 - lhs.lo * rhs.lo
        )
        self.solver.add(
            prod_z3 >= lhs.hi * rhs_z3 + rhs.hi * lhs_z3 - lhs.hi * rhs.hi
        )
        self.solver.add(
            prod_z3 <= lhs.hi * rhs_z3 + rhs.lo * lhs_z3 - lhs.hi * rhs.lo
        )
        self.solver.add(
            prod_z3 <= lhs.lo * rhs_z3 + rhs.hi * lhs_z3 - lhs.lo * rhs.hi
        )
        return prod_expr

    def _sparse_relu_channel(
        self,
        weight_col: np.ndarray,
        inputs: Sequence[SymLinExpr],
        bias: int,
        shift: int,
        tag: str,
    ) -> SymLinExpr:
        nz_rows = np.flatnonzero(weight_col != 0)
        terms = [(int(weight_col[int(row)]), inputs[int(row)]) for row in nz_rows]
        return self.clipped_relu(_linear_comb(terms, bias), shift, tag)

    def _project_bank(
        self,
        weight_mat: np.ndarray,
        inputs: Sequence[SymLinExpr],
        biases: np.ndarray,
        shifts: np.ndarray,
        tag_prefix: str,
    ) -> List[SymLinExpr]:
        out_dim = int(weight_mat.shape[1])
        return [
            self._sparse_relu_channel(
                weight_mat[:, ch],
                inputs,
                int(biases[ch]),
                int(shifts[ch]),
                f"{tag_prefix}{ch}",
            )
            for ch in range(out_dim)
        ]

    def _encode_new_hdr_channel(
        self,
        new_x: Sequence[SymLinExpr],
        ch: int,
        zero_new_set: set[int],
    ) -> SymLinExpr:
        new_ch = 128 + ch
        w_col = self.net.W1[NEW_HDR_SLICE, new_ch]
        nz_rows = np.flatnonzero(w_col != 0)
        terms = [(int(w_col[int(row)]), new_x[int(row)]) for row in nz_rows]
        acc_expr = _linear_comb(terms, int(self.net.b1[new_ch]))
        shift_val = int(self.net.s1[new_ch])
        if ch in zero_new_set and not acc_expr.is_const:
            self.solver.add(acc_expr.to_z3(self.ctx) <= (1 << shift_val) - 1)
            return _const(0)
        return self.clipped_relu(acc_expr, shift_val, f"h1n_c{ch}")

    def _encode_layer1_step(
        self, row_x: List[SymLinExpr], zero_new_set: set[int]
    ) -> List[SymLinExpr]:
        old_part = self._project_bank(
            self.net.W1[OLD_HDR_SLICE, :128],
            row_x[OLD_HDR_SLICE],
            self.net.b1[:128],
            self.net.s1[:128],
            "h1o_c",
        )
        new_x = row_x[NEW_HDR_SLICE]
        new_part = [
            self._encode_new_hdr_channel(new_x, ch, zero_new_set)
            for ch in range(128)
        ]
        return old_part + new_part

    def _encode_layer1(
        self, x_win: List[List[SymLinExpr]], zero_new_set: set[int]
    ) -> List[List[SymLinExpr]]:
        return [
            self._encode_layer1_step(x_win[step], zero_new_set)
            for step in range(SEQ_LEN)
        ]

    def _encode_layer2(
        self, x_win: List[List[SymLinExpr]], h1_seq: List[List[SymLinExpr]]
    ) -> List[List[SymLinExpr]]:
        net = self.net
        h2_seq: List[List[SymLinExpr]] = []
        telem_base = 1024
        for step in range(SEQ_LEN):
            telem_scaled = [
                _linear_comb([(64, x_win[step][telem_base + idx])], 0)
                for idx in range(TELEM_DIM)
            ]
            z1_step = h1_seq[step] + telem_scaled
            h2_seq.append(
                self._project_bank(net.W2, z1_step, net.b2, net.s2, "h2_c")
            )
        return h2_seq

    def _project_qkv_step(
        self, h2_step: List[SymLinExpr]
    ) -> Tuple[List[SymLinExpr], List[SymLinExpr], List[SymLinExpr]]:
        net = self.net
        q_step: List[SymLinExpr] = []
        k_step: List[SymLinExpr] = []
        v_step: List[SymLinExpr] = []
        for ch in range(ATTN_DIM):
            q_expr = self._sparse_relu_channel(
                net.WQ[:, ch], h2_step, int(net.bQ[ch]), int(net.sQ[ch]), f"q_c{ch}"
            )
            k_expr = self._sparse_relu_channel(
                net.WK[:, ch], h2_step, int(net.bK[ch]), int(net.sK[ch]), f"k_c{ch}"
            )
            v_expr = self._sparse_relu_channel(
                net.WV[:, ch], h2_step, int(net.bV[ch]), int(net.sV[ch]), f"v_c{ch}"
            )
            q_step.append(q_expr)
            k_step.append(k_expr)
            v_step.append(v_expr)
        return q_step, k_step, v_step

    def _project_qkv(
        self, h2_seq: List[List[SymLinExpr]]
    ) -> Tuple[
        List[List[SymLinExpr]], List[List[SymLinExpr]], List[List[SymLinExpr]]
    ]:
        q_seq: List[List[SymLinExpr]] = []
        k_seq: List[List[SymLinExpr]] = []
        v_seq: List[List[SymLinExpr]] = []
        for step in range(SEQ_LEN):
            q_step, k_step, v_step = self._project_qkv_step(h2_seq[step])
            q_seq.append(q_step)
            k_seq.append(k_step)
            v_seq.append(v_step)
        return q_seq, k_seq, v_seq

    def _accumulate_attn_pair(
        self,
        head_idx: int,
        step: int,
        past_j: int,
        qt_head: Sequence[SymLinExpr],
        kj_head: Sequence[SymLinExpr],
        vj_head: Sequence[SymLinExpr],
        theta: int,
        score_shift: int,
        relax_head: bool,
        acc_terms: List[List[Tuple[int, SymLinExpr]]],
    ) -> None:
        if all(item.hi == 0 for item in kj_head):
            return
        if all(item.hi == 0 for item in vj_head):
            return

        dot_parts: List[Tuple[int, SymLinExpr]] = []
        for dim_m in range(HEAD_DIM):
            qk_prod = self.sym_product_nonneg(
                qt_head[dim_m],
                kj_head[dim_m],
                f"qk_h{head_idx}_t{step}_j{past_j}_m{dim_m}",
                monotone_lower_bound=relax_head,
            )
            if qk_prod.hi > 0:
                dot_parts.append((1, qk_prod))

        score = self.clipped_relu(
            _linear_comb(dot_parts, -theta),
            score_shift,
            f"sc_h{head_idx}_t{step}_j{past_j}",
        )
        if score.hi == 0:
            return

        for dim_m in range(HEAD_DIM):
            sv_prod = self.sym_product_nonneg(
                score,
                vj_head[dim_m],
                f"sv_h{head_idx}_t{step}_j{past_j}_m{dim_m}",
                monotone_lower_bound=relax_head,
            )
            if sv_prod.hi > 0:
                acc_terms[dim_m].append((1, sv_prod))

    def _encode_attn_step(
        self,
        head_idx: int,
        step: int,
        q_seq: List[List[SymLinExpr]],
        k_seq: List[List[SymLinExpr]],
        v_seq: List[List[SymLinExpr]],
        ctx_row: List[SymLinExpr],
        relax_head: bool,
    ) -> None:
        ch_start = head_idx * HEAD_DIM
        ch_end = ch_start + HEAD_DIM
        qt_head = q_seq[step][ch_start:ch_end]
        if all(item.hi == 0 for item in qt_head):
            return

        theta = int(self.net.theta_attn[head_idx])
        score_shift = int(self.net.s_attn_score[head_idx])
        ctx_shift = int(self.net.s_attn_ctx[head_idx])
        acc_terms: List[List[Tuple[int, SymLinExpr]]] = [
            [] for _ in range(HEAD_DIM)
        ]

        for past_j in range(step):
            kj_head = k_seq[past_j][ch_start:ch_end]
            vj_head = v_seq[past_j][ch_start:ch_end]
            self._accumulate_attn_pair(
                head_idx,
                step,
                past_j,
                qt_head,
                kj_head,
                vj_head,
                theta,
                score_shift,
                relax_head,
                acc_terms,
            )

        for dim_m in range(HEAD_DIM):
            if not acc_terms[dim_m]:
                continue
            tag = f"ctx_h{head_idx}_t{step}_m{dim_m}"
            ctx_row[ch_start + dim_m] = self.clipped_relu(
                _linear_comb(acc_terms[dim_m], 0), ctx_shift, tag
            )

    def _encode_attn_head(
        self,
        head_idx: int,
        q_seq: List[List[SymLinExpr]],
        k_seq: List[List[SymLinExpr]],
        v_seq: List[List[SymLinExpr]],
        ctx_seq: List[List[SymLinExpr]],
        relax_head: bool,
    ) -> None:
        for step in range(1, SEQ_LEN):
            self._encode_attn_step(
                head_idx, step, q_seq, k_seq, v_seq, ctx_seq[step], relax_head
            )

    def _conv_channel_step(
        self, h2_seq: List[List[SymLinExpr]], out_c: int, step: int
    ) -> SymLinExpr:
        terms_conv: List[Tuple[int, SymLinExpr]] = []
        max_lag = min(CONV_KERNEL, step + 1)
        for lag in range(max_lag):
            h2_past = h2_seq[step - lag]
            w_tap = self.net.W_conv[out_c, lag]
            for in_idx in np.flatnonzero(w_tap != 0):
                src_ch = int(self.net.conv_in_idx[int(in_idx)])
                terms_conv.append((int(w_tap[int(in_idx)]), h2_past[src_ch]))

        return self.clipped_relu(
            _linear_comb(terms_conv, int(self.net.b_conv[out_c])),
            int(self.net.s_conv[out_c]),
            f"co_c{out_c}",
        )

    def _project_step_channels(
        self,
        weights: np.ndarray,
        biases: np.ndarray,
        shifts: np.ndarray,
        in_vec: Sequence[SymLinExpr],
        out_dim: int,
        tag_prefix: str,
    ) -> List[SymLinExpr]:
        return [
            self._sparse_relu_channel(
                weights[:, chan],
                in_vec,
                int(biases[chan]),
                int(shifts[chan]),
                f"{tag_prefix}{chan}",
            )
            for chan in range(out_dim)
        ]

    def _encode_layer3(
        self,
        h2_seq: List[List[SymLinExpr]],
        monotone_head34_lower_bound: bool,
    ) -> List[List[SymLinExpr]]:
        net = self.net
        q_seq, k_seq, v_seq = self._project_qkv(h2_seq)
        ctx_seq: List[List[SymLinExpr]] = [
            [_const(0)] * ATTN_DIM for _ in range(SEQ_LEN)
        ]

        for head_idx in range(ATTN_HEADS):
            relax_head = monotone_head34_lower_bound and (head_idx in (2, 3))
            self._encode_attn_head(
                head_idx, q_seq, k_seq, v_seq, ctx_seq, relax_head
            )

        a_out = [
            self._project_step_channels(
                net.WO, net.bO, net.sO, ctx_seq[step], ATTN_DIM, "ao_c"
            )
            for step in range(SEQ_LEN)
        ]
        r_out = [
            self._project_step_channels(
                net.WR, net.bR, net.sR, h2_seq[step], RES_DIM, "ro_c"
            )
            for step in range(SEQ_LEN)
        ]

        c_out: List[List[SymLinExpr]] = [
            [_const(0)] * CONV_OUT_CHANNELS for _ in range(SEQ_LEN)
        ]
        for out_c in range(CONV_OUT_CHANNELS):
            for step in range(SEQ_LEN):
                c_out[step][out_c] = self._conv_channel_step(h2_seq, out_c, step)

        return [a_out[step] + r_out[step] + c_out[step] for step in range(SEQ_LEN)]

    def _encode_layer4(
        self, h3_seq: List[List[SymLinExpr]], r_prev: Sequence[SymLinExpr]
    ) -> Tuple[
        List[SymLinExpr], List[SymLinExpr], List[SymLinExpr], List[SymLinExpr]
    ]:
        net = self.net
        u_pool: List[SymLinExpr] = [_const(0)] * POOL_DIM
        sum_map = [*range(48), *range(64, 96), *range(96, 112)]
        for idx_u, ch_h3 in enumerate(sum_map):
            u_pool[idx_u] = self.clipped_relu(
                _linear_comb([(1, h3_seq[step][ch_h3]) for step in range(SEQ_LEN)], 0),
                int(net.s_pool[idx_u]),
                f"uw_sum_{idx_u}",
            )

        for ch in range(16):
            u_pool[96 + ch] = self.sym_max_vec(
                [h3_seq[step][48 + ch] for step in range(SEQ_LEN)], f"uw_mx4_{ch}"
            )
        for ch in range(8):
            u_pool[112 + ch] = self.sym_max_vec(
                [h3_seq[step][88 + ch] for step in range(SEQ_LEN)], f"uw_mxr_{ch}"
            )
            u_pool[120 + ch] = self.sym_max_vec(
                [h3_seq[step][96 + ch] for step in range(SEQ_LEN)], f"uw_mxc_{ch}"
            )

        r_next: List[SymLinExpr] = []
        for idx in range(CARRY_DIM):
            decayed = self.clipped_relu(
                _linear_comb([(15, r_prev[idx])], 0), 4, f"rdec_{idx}"
            )
            src_u = u_pool[int(net.carry_src_idx[idx])]
            gain = int(net.carry_src_gain[idx])
            shift_c = int(net.carry_src_shift[idx])
            cap = int(net.carry_src_cap[idx])
            trig_raw = self.clipped_relu(
                _linear_comb([(gain, src_u)], 0), shift_c, f"rtrig0_{idx}"
            )
            excess = self.clipped_relu(
                _linear_comb([(1, trig_raw)], -cap), 0, f"rtrigex_{idx}"
            )
            r_next.append(
                self.clipped_relu(
                    _linear_comb([(1, decayed), (1, trig_raw), (-1, excess)], 0),
                    0,
                    f"rw_{idx}",
                )
            )

        z4_vec = u_pool + r_next
        h4_vec = [
            self._sparse_relu_channel(
                net.W4a[:, ch], z4_vec, int(net.b4a[ch]), int(net.s4a[ch]), f"h4_{ch}"
            )
            for ch in range(L4_HID)
        ]

        logits: List[SymLinExpr] = []
        for ch in range(L4_OUT):
            nz_rows = np.flatnonzero(net.W4b[:, ch] != 0)
            terms = [
                (int(net.W4b[int(row), ch]), h4_vec[int(row)]) for row in nz_rows
            ]
            logits.append(_linear_comb(terms, int(net.b4b[ch])))

        return u_pool, r_next, h4_vec, logits

    def encode_forward_window(
        self,
        x_win: List[List[SymLinExpr]],
        r_prev: Optional[List[SymLinExpr]] = None,
        monotone_head34_lower_bound: bool = False,
        known_zero_new_sigs: Sequence[int] = (),
    ) -> Dict[str, Any]:
        """Encode complete 4-layer integer forward pass for a 128 x 1060 window."""
        if monotone_head34_lower_bound:
            _verify_head34_monotonicity(self.net)

        carry_in = (
            r_prev
            if r_prev is not None
            else [_const(0) for _ in range(CARRY_DIM)]
        )
        zero_new_set = {int(sig) for sig in known_zero_new_sigs}

        h1_seq = self._encode_layer1(x_win, zero_new_set)
        h2_seq = self._encode_layer2(x_win, h1_seq)
        h3_seq = self._encode_layer3(h2_seq, monotone_head34_lower_bound)
        u_pool, r_next, h4_vec, logits = self._encode_layer4(h3_seq, carry_in)

        return {
            "h1": h1_seq,
            "h2": h2_seq,
            "h3": h3_seq,
            "u_w": u_pool,
            "r_w": r_next,
            "h4": h4_vec,
            "logits": logits,
        }


def find_exact_lut_logit_thresholds(net: CompiledNetwork) -> Tuple[int, int]:
    """Compute integer logit cutoffs for P >= 0.65 (YELLOW) and P >= 0.96 (RED)."""
    yellow_logit: Optional[int] = None
    red_logit: Optional[int] = None
    prev_u16 = -1
    for logit_val in range(-512, 513):
        prob_u16 = lookup_prob_lut_u16(logit_val, net.prob_lut)
        assert prob_u16 >= prev_u16, f"Non-monotone LUT at logit {logit_val}"
        prev_u16 = prob_u16
        if yellow_logit is None and prob_u16 >= YELLOW_PROB_U16:
            yellow_logit = logit_val
        if red_logit is None and prob_u16 >= RED_PROB_U16:
            red_logit = logit_val

    assert yellow_logit is not None and red_logit is not None
    return yellow_logit, red_logit


def _concrete_event_to_sym(event_vec: np.ndarray) -> List[SymLinExpr]:
    return [_const(int(val)) for val in event_vec]


def _check_status_label(chk: z3.CheckSatResult) -> str:
    if chk == z3.unsat:
        return "UNSAT"
    if chk == z3.sat:
        return "SAT"
    return "UNKNOWN"


def _new_bounded_solver() -> z3.Solver:
    solver = z3.Solver(ctx=z3.Context())
    solver.set("timeout", SOLVER_TIMEOUT_MS)
    return solver


def _format_sat_counterexample(
    solver: z3.Solver,
    logit_expr: SymLinExpr,
    h4_exprs: Sequence[SymLinExpr],
    prefix_label: str,
    cmp_desc: str,
) -> str:
    model = solver.model()
    ctx = solver.ctx
    val7 = int(model.eval(logit_expr.to_z3(ctx), model_completion=True).as_long())
    active_h4: List[str] = []
    for hid_idx, hid_expr in enumerate(h4_exprs):
        eval_h = int(model.eval(hid_expr.to_z3(ctx), model_completion=True).as_long())
        if eval_h != 0:
            active_h4.append(f"h4[{hid_idx}]={eval_h}")
    joined = ", ".join(active_h4)
    return f"{prefix_label}: logit[7]={val7} {cmp_desc}; active={joined}"


def _make_structured_victim_page(sig_id: int, rng: np.random.Generator) -> bytes:
    hdr = generate_canonical_header(sig_id, rng=rng)
    row = b"STRUCTURED_FILE_PAYLOAD_ROW_0123456789\x00\x00"
    body_len = PAGE_BYTES - HEADER_BYTES
    body = (row * 104)[:body_len]
    return hdr + body


def _build_symbolic_write_row(
    base_event: np.ndarray,
    new_hdr: List[SymLinExpr],
    new_telem: List[SymLinExpr],
    hi_ent_tail: int,
    new_rep_lo: Optional[int] = None,
) -> List[SymLinExpr]:
    write_sym = _concrete_event_to_sym(base_event)
    write_sym[NEW_HDR_SLICE] = new_hdr
    write_sym[NEW_TELEM_SLICE] = new_telem
    write_sym[IDX_IS_WRITE] = _const(1)
    write_sym[IDX_HI_ENT_TAIL] = _const(hi_ent_tail)
    if new_rep_lo is not None:
        write_sym[IDX_OLD_REP_HI] = _const(1)
        write_sym[IDX_NEW_REP_LO] = _const(new_rep_lo)
        write_sym[IDX_COLD_A] = _const(1)
        write_sym[IDX_COLD_B] = _const(1)
    return write_sym


@dataclass
class TheoremProofResult:
    theorem_id: str
    title: str
    status: str
    solve_time_ms: float
    num_symbolic_bits: int
    num_z3_constraints: int
    threshold_logit: int
    logit_interval_bounds: Tuple[int, int]
    counterexample_summary: Optional[str] = None


def _prove_theorem_1_variant(
    net: CompiledNetwork,
    yellow_logit: int,
    victim_specs: Sequence[int],
    victim_pages: Sequence[bytes],
    idle_sym: List[SymLinExpr],
    variant_id: str,
    per_family_headers: bool,
) -> TheoremProofResult:
    start_t = time.perf_counter()
    solver = _new_bounded_solver()
    compiler = Z3NetworkCompiler(solver, net, prefix=variant_id[:10])

    if not per_family_headers:
        univ_hdr = compiler.fresh_binary_bipolar_vec(HEADER_BITS, "hdr_univ")
        hdr_map = {SIG_NTFS: univ_hdr, SIG_SQLITE_HDR: univ_hdr, SIG_PDF_DOC: univ_hdr}
        total_sym_bits = HEADER_BITS + 36
        title = "In-Place RMW Encryption Non-Evasion (Universal 512-bit Fake Header)"
    else:
        hdr_map = {
            SIG_NTFS: compiler.fresh_binary_bipolar_vec(HEADER_BITS, "hdr_ntfs"),
            SIG_SQLITE_HDR: compiler.fresh_binary_bipolar_vec(HEADER_BITS, "hdr_sqlite"),
            SIG_PDF_DOC: compiler.fresh_binary_bipolar_vec(HEADER_BITS, "hdr_pdf"),
        }
        total_sym_bits = 3 * HEADER_BITS + 36
        title = (
            "In-Place RMW Encryption Non-Evasion "
            "(3 Independent Per-Family 512-bit Headers)"
        )

    telem_map = {
        SIG_NTFS: compiler.fresh_binary_bipolar_vec(12, "tm_ntfs"),
        SIG_SQLITE_HDR: compiler.fresh_binary_bipolar_vec(12, "tm_sqlite"),
        SIG_PDF_DOC: compiler.fresh_binary_bipolar_vec(12, "tm_pdf"),
    }

    x_win: List[List[SymLinExpr]] = []
    dummy_cipher = b"\xaa" * PAGE_BYTES
    for pair_idx in range(16):
        lba = 4096 + pair_idx * 8
        sig_id = victim_specs[pair_idx]
        old_page = victim_pages[pair_idx]

        read_ev = encode_io_event(
            NVMeOpcode.READ, lba, old_page, None, old_is_unmapped=False
        )
        x_win.append(_concrete_event_to_sym(read_ev))

        write_ev = encode_io_event(
            NVMeOpcode.WRITE, lba, old_page, dummy_cipher, old_is_unmapped=False
        )
        x_win.append(
            _build_symbolic_write_row(
                write_ev, hdr_map[sig_id], telem_map[sig_id], hi_ent_tail=1
            )
        )

    x_win.extend([idle_sym] * (SEQ_LEN - len(x_win)))

    forward_out = compiler.encode_forward_window(
        x_win, monotone_head34_lower_bound=True
    )
    logit7: SymLinExpr = forward_out["logits"][ATK_LOGIT_IDX]
    solver.add(logit7.to_z3(solver.ctx) < yellow_logit)
    chk = solver.check()
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0

    cex_msg: Optional[str] = None
    if chk == z3.sat:
        cex_msg = _format_sat_counterexample(
            solver,
            logit7,
            forward_out["h4"],
            "Evasion counterexample",
            f"< {yellow_logit}",
        )

    return TheoremProofResult(
        theorem_id=variant_id,
        title=title,
        status=_check_status_label(chk),
        solve_time_ms=elapsed_ms,
        num_symbolic_bits=total_sym_bits,
        num_z3_constraints=len(solver.assertions()),
        threshold_logit=yellow_logit,
        logit_interval_bounds=(logit7.lo, logit7.hi),
        counterexample_summary=cex_msg,
    )


def prove_theorem_1_non_evasion(
    net: CompiledNetwork,
) -> List[TheoremProofResult]:
    """Prove Theorem 1: In-Place Encryption & Fake-Header Non-Evasion -> UNSAT."""
    yellow_logit, _ = find_exact_lut_logit_thresholds(net)
    rng = np.random.default_rng(2026_1001)

    victim_specs = [SIG_NTFS] * 6 + [SIG_SQLITE_HDR] * 5 + [SIG_PDF_DOC] * 5
    victim_pages = [
        _make_structured_victim_page(sig_id, rng) for sig_id in victim_specs
    ]
    idle_sym = _concrete_event_to_sym(encode_io_event(NVMeOpcode.IDLE_NOOP))

    variants = (
        ("Theorem_1A_Universal_Crafted_Header", False),
        ("Theorem_1B_Per_Family_Independent_Headers", True),
    )
    return [
        _prove_theorem_1_variant(
            net, yellow_logit, victim_specs, victim_pages, idle_sym, vid, per_fam
        )
        for vid, per_fam in variants
    ]


def _constrain_valid_db_header(
    hdr_bip: List[SymLinExpr], sig_id: int
) -> List[SymLinExpr]:
    """Pin active Soft-TCAM bits of `sig_id` while leaving wildcards symbolic."""
    spec = SIGNATURE_BANK[sig_id]
    constrained = list(hdr_bip)
    for bit_idx in range(HEADER_BITS):
        weight = int(spec.weights[bit_idx])
        if weight == 1:
            constrained[bit_idx] = _const(1)
        elif weight == -1:
            constrained[bit_idx] = _const(-1)
    return constrained


def _build_benign_db_window(
    old_hdr_bip: List[SymLinExpr],
    new_hdr_bip: List[SymLinExpr],
    tm_old_ent: List[SymLinExpr],
    tm_new_ent: List[SymLinExpr],
    tm_dent: List[SymLinExpr],
    tm_unif: List[SymLinExpr],
) -> List[List[SymLinExpr]]:
    x_win: List[List[SymLinExpr]] = []
    for pair_idx in range(64):
        lba = 8192 + pair_idx * 8
        hash8 = [_const(int(val)) for val in lba_extent_hash8(lba)]

        read_row = [_const(-1)] * D_IN
        read_row[OLD_HDR_SLICE] = old_hdr_bip
        read_row[NEW_HDR_SLICE] = old_hdr_bip
        read_row[OLD_ENT_SLICE] = tm_old_ent
        read_row[NEW_ENT_SLICE] = tm_old_ent
        read_row[IDX_IS_READ] = _const(1)
        read_row[HASH8_SLICE] = hash8
        read_row[IDX_OLD_REP_HI] = _const(1)
        read_row[IDX_NEW_REP_LO] = _const(-1)
        read_row[IDX_COLD_A] = _const(1)
        read_row[IDX_COLD_B] = _const(1)
        x_win.append(read_row)

        write_row = [_const(-1)] * D_IN
        write_row[OLD_HDR_SLICE] = old_hdr_bip
        write_row[NEW_HDR_SLICE] = new_hdr_bip
        write_row[OLD_ENT_SLICE] = tm_old_ent
        write_row[NEW_ENT_SLICE] = tm_new_ent
        write_row[DELTA_ENT_SLICE] = tm_dent
        write_row[UNIF_SLICE] = tm_unif
        write_row[IDX_IS_WRITE] = _const(1)
        write_row[IDX_HI_ENT_TAIL] = _const(-1)
        write_row[HASH8_SLICE] = hash8
        write_row[IDX_OLD_REP_HI] = _const(1)
        write_row[IDX_NEW_REP_LO] = _const(-1)
        write_row[IDX_COLD_A] = _const(1)
        write_row[IDX_COLD_B] = _const(1)
        x_win.append(write_row)

    return x_win


def prove_theorem_2_benign_db_safety(
    net: CompiledNetwork,
) -> List[TheoremProofResult]:
    """Prove Theorem 2: Benign In-Place SQLite/Postgres DB Safety -> UNSAT."""
    _, red_logit = find_exact_lut_logit_thresholds(net)
    results: List[TheoremProofResult] = []

    db_cases = (
        (
            "Theorem_2A_SQLite_BTree_Safety",
            SIG_SQLITE_BTREE,
            "SQLite B-Tree Leaf In-Place OLTP Safety (0x0D + Free Wildcards)",
        ),
        (
            "Theorem_2B_Postgres_Heap_Safety",
            SIG_PG_HEAP,
            "PostgreSQL 8KB Heap Page In-Place Safety (PageHeader + Free Wildcards)",
        ),
    )

    for thm_id, db_sig_id, title in db_cases:
        start_t = time.perf_counter()
        solver = _new_bounded_solver()
        compiler = Z3NetworkCompiler(solver, net, prefix=thm_id[:6])

        raw_old = compiler.fresh_binary_bipolar_vec(HEADER_BITS, "old_hdr")
        raw_new = compiler.fresh_binary_bipolar_vec(HEADER_BITS, "new_hdr")
        old_hdr_bip = _constrain_valid_db_header(raw_old, db_sig_id)
        new_hdr_bip = _constrain_valid_db_header(raw_new, db_sig_id)

        tm_old_ent = compiler.fresh_binary_bipolar_vec(2, "tmo")
        tm_new_ent = compiler.fresh_binary_bipolar_vec(2, "tmn")
        tm_dent = compiler.fresh_binary_bipolar_vec(4, "tmd")
        tm_unif = compiler.fresh_binary_bipolar_vec(4, "tmu")

        free_wildcards = int(
            np.count_nonzero(SIGNATURE_BANK[db_sig_id].weights == 0)
        )
        total_sym_bits = 2 * free_wildcards + 12

        x_win = _build_benign_db_window(
            old_hdr_bip, new_hdr_bip, tm_old_ent, tm_new_ent, tm_dent, tm_unif
        )
        out = compiler.encode_forward_window(
            x_win, monotone_head34_lower_bound=False
        )
        logit7: SymLinExpr = out["logits"][ATK_LOGIT_IDX]

        solver.add(logit7.to_z3(solver.ctx) >= red_logit)
        chk = solver.check()
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0

        cex_msg: Optional[str] = None
        if chk == z3.sat:
            cex_msg = _format_sat_counterexample(
                solver,
                logit7,
                out["h4"],
                "False RED counterexample",
                f">= {red_logit}",
            )

        results.append(
            TheoremProofResult(
                theorem_id=thm_id,
                title=title,
                status=_check_status_label(chk),
                solve_time_ms=elapsed_ms,
                num_symbolic_bits=total_sym_bits,
                num_z3_constraints=len(solver.assertions()),
                threshold_logit=red_logit,
                logit_interval_bounds=(logit7.lo, logit7.hi),
                counterexample_summary=cex_msg,
            )
        )

    return results


def _prove_3a_scratch_safety(
    net: CompiledNetwork, yellow_logit: int, rng: np.random.Generator
) -> TheoremProofResult:
    start_t = time.perf_counter()
    solver = _new_bounded_solver()
    compiler = Z3NetworkCompiler(solver, net, prefix="t3a")
    sym_new_hdr = compiler.fresh_binary_bipolar_vec(HEADER_BITS, "hot_new")
    sym_tm = compiler.fresh_binary_bipolar_vec(14, "hot_tm")
    sym_bits = HEADER_BITS + 14

    scratch_fams = (SIG_SQLITE_HDR, SIG_ZIP_DOC, SIG_ELF64)
    scratch_pages = [
        generate_canonical_header(sid, rng=rng) + (b"SCRATCH_ROW_0123" * 252)
        for sid in scratch_fams
    ]

    x_win: List[List[SymLinExpr]] = []
    dummy_body = b"A" * PAGE_BYTES
    for pair_idx in range(64):
        lba = 32_000 + pair_idx * 4
        old_pg = scratch_pages[pair_idx % len(scratch_pages)]

        write_ev = encode_io_event(
            NVMeOpcode.WRITE,
            lba,
            old_pg,
            dummy_body,
            old_is_unmapped=False,
            is_cold_protected=False,
        )
        write_sym = _concrete_event_to_sym(write_ev)
        write_sym[NEW_HDR_SLICE] = sym_new_hdr
        write_sym[NEW_TELEM_SLICE] = sym_tm[0:12]
        write_sym[IDX_HI_ENT_TAIL] = sym_tm[12]
        write_sym[IDX_NEW_REP_LO] = sym_tm[13]
        x_win.append(write_sym)

        trim_ev = encode_io_event(
            NVMeOpcode.TRIM_DEALLOCATE,
            lba,
            old_pg,
            None,
            old_is_unmapped=False,
            is_cold_protected=False,
        )
        x_win.append(_concrete_event_to_sym(trim_ev))

    out = compiler.encode_forward_window(x_win, monotone_head34_lower_bound=False)
    logit7: SymLinExpr = out["logits"][ATK_LOGIT_IDX]
    solver.add(logit7.to_z3(solver.ctx) >= yellow_logit)
    chk = solver.check()

    return TheoremProofResult(
        theorem_id="Theorem_3A_Cold_Epoch_Scratch_Safety",
        title=(
            "Hot Scratch Overwrite + Mass-TRIM Safety "
            "(64 Writes + 64 TRIMs, Symbolic New Header)"
        ),
        status=_check_status_label(chk),
        solve_time_ms=(time.perf_counter() - start_t) * 1000.0,
        num_symbolic_bits=sym_bits,
        num_z3_constraints=len(solver.assertions()),
        threshold_logit=yellow_logit,
        logit_interval_bounds=(logit7.lo, logit7.hi),
    )


def _prove_3b_armor_non_evasion(
    net: CompiledNetwork,
    red_logit: int,
    rng: np.random.Generator,
    idle_sym: List[SymLinExpr],
) -> TheoremProofResult:
    start_t = time.perf_counter()
    solver = _new_bounded_solver()
    compiler = Z3NetworkCompiler(solver, net, prefix="t3b")
    armor_hdr = compiler.fresh_binary_bipolar_vec(HEADER_BITS, "armor_hdr")
    armor_tm = compiler.fresh_binary_bipolar_vec(12, "armor_tm")
    sym_bits = HEADER_BITS + 12

    victims = (
        SIG_NTFS,
        SIG_NTFS,
        SIG_NTFS,
        SIG_SQLITE_HDR,
        SIG_SQLITE_HDR,
        SIG_SQLITE_HDR,
        SIG_PDF_DOC,
        SIG_PDF_DOC,
    )
    x_win: List[List[SymLinExpr]] = []
    dummy_body = b"A" * PAGE_BYTES
    for step_idx, sig_id in enumerate(victims):
        lba = 12_288 + step_idx * 8
        old_pg = _make_structured_victim_page(sig_id, rng)
        base_w = encode_io_event(
            NVMeOpcode.WRITE,
            lba,
            old_pg,
            dummy_body,
            old_is_unmapped=False,
            is_cold_protected=True,
        )
        x_win.append(
            _build_symbolic_write_row(
                base_w, armor_hdr, armor_tm, hi_ent_tail=-1, new_rep_lo=1
            )
        )

    x_win.extend([idle_sym] * (SEQ_LEN - len(x_win)))

    forward_out = compiler.encode_forward_window(
        x_win, monotone_head34_lower_bound=True
    )
    logit7: SymLinExpr = forward_out["logits"][ATK_LOGIT_IDX]
    solver.add(logit7.to_z3(solver.ctx) < red_logit)
    chk = solver.check()

    return TheoremProofResult(
        theorem_id="Theorem_3B_Armor_Structure_Collapse_Non_Evasion",
        title=(
            "Blind Low-Entropy Armor Non-Evasion "
            "(8 Blind Writes, Arbitrary 512-bit Header)"
        ),
        status=_check_status_label(chk),
        solve_time_ms=(time.perf_counter() - start_t) * 1000.0,
        num_symbolic_bits=sym_bits,
        num_z3_constraints=len(solver.assertions()),
        threshold_logit=red_logit,
        logit_interval_bounds=(logit7.lo, logit7.hi),
    )


def _prove_3c_grammar_drop_non_evasion(
    net: CompiledNetwork,
    red_logit: int,
    rng: np.random.Generator,
    idle_sym: List[SymLinExpr],
) -> TheoremProofResult:
    start_t = time.perf_counter()
    solver = _new_bounded_solver()
    compiler = Z3NetworkCompiler(solver, net, prefix="t3c")
    corrupt_hdr = compiler.fresh_binary_bipolar_vec(HEADER_BITS, "surg_hdr")
    surg_tm = compiler.fresh_binary_bipolar_vec(12, "surg_tm")
    sym_bits = HEADER_BITS + 12

    victims = [SIG_SQLITE_HDR] * 8 + [SIG_PDF_DOC] * 8
    x_win: List[List[SymLinExpr]] = []
    for pair_idx, sig_id in enumerate(victims):
        lba = 16_384 + pair_idx * 8
        old_pg = _make_structured_victim_page(sig_id, rng)
        read_ev = encode_io_event(
            NVMeOpcode.READ,
            lba,
            old_pg,
            None,
            old_is_unmapped=False,
            is_cold_protected=True,
        )
        x_win.append(_concrete_event_to_sym(read_ev))

        base_w = encode_io_event(
            NVMeOpcode.WRITE,
            lba,
            old_pg,
            old_pg,
            old_is_unmapped=False,
            is_cold_protected=True,
        )
        x_win.append(
            _build_symbolic_write_row(
                base_w, corrupt_hdr, surg_tm, hi_ent_tail=-1, new_rep_lo=-1
            )
        )

    x_win.extend([idle_sym] * (SEQ_LEN - len(x_win)))

    destroyed_sigs = list(range(RECOGNIZED_STRUCT_SIGS))
    forward_out = compiler.encode_forward_window(
        x_win,
        monotone_head34_lower_bound=True,
        known_zero_new_sigs=destroyed_sigs,
    )
    assert solver.check() == z3.sat, (
        "Destroyed-header constraint domain must be non-empty!"
    )

    logit7: SymLinExpr = forward_out["logits"][ATK_LOGIT_IDX]
    solver.add(logit7.to_z3(solver.ctx) < red_logit)
    chk = solver.check()

    return TheoremProofResult(
        theorem_id="Theorem_3C_Surgical_Header_Grammar_Drop_Non_Evasion",
        title=(
            "Surgical Low-Entropy Header Corruption Non-Evasion "
            "(16 RMW Corruptions, Symbolic Header)"
        ),
        status=_check_status_label(chk),
        solve_time_ms=(time.perf_counter() - start_t) * 1000.0,
        num_symbolic_bits=sym_bits,
        num_z3_constraints=len(solver.assertions()),
        threshold_logit=red_logit,
        logit_interval_bounds=(logit7.lo, logit7.hi),
    )


def prove_theorem_3_v2_hardening(
    net: CompiledNetwork,
) -> List[TheoremProofResult]:
    """Prove Theorem 3 (v2 Hardening Guarantees: 3A, 3B, 3C) -> UNSAT."""
    yellow_logit, red_logit = find_exact_lut_logit_thresholds(net)
    rng = np.random.default_rng(2026_3001)
    idle_sym = _concrete_event_to_sym(encode_io_event(NVMeOpcode.IDLE_NOOP))

    return [
        _prove_3a_scratch_safety(net, yellow_logit, rng),
        _prove_3b_armor_non_evasion(net, red_logit, rng, idle_sym),
        _prove_3c_grammar_drop_non_evasion(net, red_logit, rng, idle_sym),
    ]


def run_all_smt_proofs(
    net: Optional[CompiledNetwork] = None,
) -> List[TheoremProofResult]:
    """Execute all white-box SMT theorems and return structured proof results."""
    compiled = net if net is not None else compile_network()
    results: List[TheoremProofResult] = []
    for proof_fn in (
        prove_theorem_1_non_evasion,
        prove_theorem_2_benign_db_safety,
        prove_theorem_3_v2_hardening,
    ):
        results.extend(proof_fn(compiled))
    return results


def _print_proof_result(proof: TheoremProofResult) -> None:
    print(
        f"[{proof.status:5s}] {proof.theorem_id} ({proof.solve_time_ms:7.1f} ms) | "
        f"sym_bits={proof.num_symbolic_bits:5d} | "
        f"constraints={proof.num_z3_constraints:5d} | "
        f"bounds={proof.logit_interval_bounds}",
        flush=True,
    )
    print(f"        {proof.title}", flush=True)
    if proof.counterexample_summary:
        print(
            f"        COUNTEREXAMPLE: {proof.counterexample_summary}",
            flush=True,
        )


def main() -> None:
    print("=== ssd-silicon-guard White-Box Z3 Formal Verification ===", flush=True)
    net = compile_network()
    yellow_log, red_log = find_exact_lut_logit_thresholds(net)
    print(
        f"Active Calibration Thresholds: YELLOW logit >= {yellow_log} (P >= 0.65) | "
        f"RED logit >= {red_log} (P >= 0.96)\n",
        flush=True,
    )

    all_unsat = True
    for proof in run_all_smt_proofs(net):
        _print_proof_result(proof)
        if proof.status != "UNSAT":
            all_unsat = False

    if not all_unsat:
        raise SystemExit(
            "FAIL: One or more white-box SMT theorems did NOT return UNSAT!"
        )
    print("\nPASS: All White-Box Formal Verification Theorems Proved UNSAT.", flush=True)


if __name__ == "__main__":
    main()
