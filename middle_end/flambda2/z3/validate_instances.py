#!/usr/bin/env python3
"""Check the Cmm the compiler emits for rewrite-rule instances, constant
operands and fused pairs of scalar primitives against the z3 model of
algebraic_rules.py.

validate_lowering.py proves the Cmm of each primitive applied to run-time
arguments.  A known operand takes other paths: Simplify may rewrite the
primitive (algebraic_rules.py proves each rewrite against the model), and
Cmm_helpers specialises constant operands (div_int and unsigned_div_int turn
a division by a constant into a multiply-high with divimm_parameters or
udivimm_parameters, mod_int a power-of-two modulus into shifts and a mask,
mul_int a multiplication by a power of two into a shift, lsl_int, lsr_int
and asr_int fold constant shifts) and combines adjacent operations (mk_not,
tag_int, untag_int, add_const, cmp_int, ...).  This script compiles OCaml
functions with known constants, equal operands and pairs of primitives, and
proves that the Cmm of each computes the model's value of the unsimplified
expression, for every run-time input.  The instances come in four families,
generated from the rule data and the model:

  Rule    every rule read by algebraic_rules.py, at its constant: the
          left-hand side, e.g. [x * 1], [(-1) asr n], [compare x y < 0],
          [(x < y) == false], [x <. nan].  A rule that cannot be turned
          into an instance stops the script; Invalid rules (division by a
          known zero) and the src = dst conversions are listed as excluded.
          -dflambda shows whether Simplify rewrote the instance.
  Const   every binary primitive of validate_lowering.py with one operand a
          literal, for each constant of a fixed set per width (CONSTANTS:
          small values, divisors that take each branch of div_int and
          unsigned_div_int, 2^k and 2^k +- 1 up to the width, min and max),
          on each side; shift counts from SHIFT_COUNTS; float constants
          from FLOATS.
  Fusion  pairs of primitives that To_cmm and Cmm_helpers combine, in
          groups named after the combining function; three groups follow
          the code that oxcaml #347 (untag_int of a shift), #227 (eq of a
          constant minus a variable) and #7111 (add_const of an or) fixed.
  Equal   every binary primitive applied to the same variable twice.

Each instance is compiled at each level (default -O3, default, -Oclassic;
at -Oclassic flambda2 does not run Simplify, so the unsimplified primitive
reaches To_cmm), and its -dcmm body is translated with the translator of
validate_lowering.py, extended with float constants and float arithmetic
on them.  The model's value of the instance is built from the same z3
functions algebraic_rules.py uses (INT_OP, run_time_shift, comparison,
compare3, FLOAT_COMP), under validate_lowering.py's calling convention, and
z3 looks for inputs on which the two differ.  "proved" means there are none.

Two encodings.  A query is posed over 64-bit bit-vectors, as in
validate_lowering.py, unless the Cmm multiplies or divides (*, *h, *hu, /,
mod, /u, modu): bit-blasting those does not finish (a 64-bit x / 7 was
still open after 600 s), so such queries are posed in linear integer
arithmetic.  There a Cmm word is any integer congruent to it modulo 2^64,
brought into [-2^63, 2^63) or [0, 2^64) only where an operator depends on
more than the residue (right shifts, multiply-high, division, comparisons,
conditions, the result); +, -, multiplication and shifts by a constant,
multiply-high and division by a constant, masks of the form 2^k - 1 and
-2^k get their exact integer meaning, each rounding or wrap a fresh
variable with the linear constraints that define it.  Every term carries an
interval computed from the parameters' ranges, so a wrap or rounding that
the interval decides needs no variable and every fresh variable is bounded.
Division by a run-time value is an uninterpreted function, the same symbol
in the Cmm and in the model, constrained only by true facts (its value for
the divisors 1 and -1, its sign, bounds on its magnitude): a proof holds for
the real division, and a counterexample is reported only after the
bit-vector encoding, with the inputs fixed to it, confirms it.  The model's
Div and Mod are the truncating division of SMT-LIB's bvsdiv/bvudiv/bvsrem/
bvurem, and its shifts by a known count c (taken modulo 64, as
run_time_shift does) a product with 2^c or a floor division by 2^c.  An
expression outside the fragment falls back to bit-vectors.  The integer
encoding is a second hand-written semantics, so it is cross-checked: every
query proved with bit-vectors whose Cmm and model are linear is proved again
in integers (with a short time limit), and the bit-vector claim of every
integer proof is evaluated at fixed inputs (the boundary values of each
parameter, their pairs and seeded random values); a disagreement is an
error.  Proofs are cached on (instance, alpha-renamed
Cmm), so a level whose Cmm is the same as another's reuses its proof.

-dcmm prints floats with 12 significant digits, so a float literal in the
Cmm is read as the constant of FLOATS that prints the same way, and any
other literal is not translatable.

A counterexample is compiled into a program and run natively and in
bytecode, and the results are printed next to the model's and the Cmm's
(with --harness-ocamlopt, also natively with the instance compiled by that
compiler: the reference when the checked compiler is a variant of it).
OCaml leaves shifts by a count outside [0, width) unspecified, and the
bytecode interpreter computes them differently from the model's masked
64-bit shift, which is what native code does.

Trusted, not checked: as for validate_lowering.py (instruction selection
and below, the Cmm operator meanings, the calling convention, the
-dflambda printer), plus the integer meaning of the linear Cmm operators
written here (cross-checked as above) and the reading of float literals.

Usage:
  python3 validate_instances.py --ocamlopt PATH/TO/ocamlopt [--jobs N] > out
  diff out validate_instances.expect-output
Exit status: 0 every instance proved at every level; 1 an instance differs,
is not translatable, or z3 gives up, or the two encodings disagree, or the
compiler fails on an instance (a module the compiler fails on is compiled
again one instance at a time, and the instances it fails on are reported as
compile-error); 2 setup error (compiler, dumps, a rule that cannot be
instantiated, or a level at which the module without instances fails).
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3 import *

import algebraic_rules as A
import extract_rules as X
import validate_lowering as V

WORD = 64
W = 1 << WORD
IMM = A.IMMEDIATE_WIDTH[V.MACHINE_WIDTH]
BV_TIMEOUT_MS = 300000
INT_TIMEOUT_MS = 300000
CROSS_TIMEOUT_MS = 5000
CHUNK = 1500  # functions per compiled module


class NotLinear(Exception):
    pass


SetupError = V.SetupError
NotTranslatable = V.NotTranslatable

# ------------------------------------------------------------ the kinds

TY = {k: V.KIND_SOURCE[k][0] for k in X.INT_KINDS}  # kind -> OCaml type
KIND_OF = {ty: k for k, ty in TY.items()}
PRE = {k: V.KIND_SOURCE[k][1] for k in X.INT_KINDS}  # primitive prefix
FTY = {w: V.FLOAT_SOURCE[w][0] for w in A.FLOAT_SORT}
FPRE = {w: V.FLOAT_SOURCE[w][1] for w in A.FLOAT_SORT}
WIDTH_OF_FTY = {ty: w for w, ty in FTY.items()}
SUFFIX = {  # unboxed integer literal suffixes (typecore.ml, constant_integer)
    "Tagged_immediate": "",
    "Naked_immediate": "m",
    "Naked_int8": "s",
    "Naked_int16": "S",
    "Naked_int32": "l",
    "Naked_int64": "L",
    "Naked_nativeint": "n",
}


def width(kind):
    return A.width(kind, V.MACHINE_WIDTH)


def signed(v, w):
    return V.signed(v, w)


# ------------------------------------------------- the constant sets

# Divisors that take the branches of Cmm_helpers.div_int (signed: magic
# number m < 0 with d > 0 adds the dividend: 25, 100; m >= 0 with d < 0
# subtracts it: -3; shift 0 after the multiply-high: 3, 6) and of
# unsigned_div_int (the "a" fix-up: 7, 25, 100, 1000; shift 0: 274177).
DIVISORS = [3, 5, 6, 7, 10, 25, 100, 641, 1000, 274177, -3, -7, -10]


def constants(w):
    """The literals tried for a w-bit operand, as signed w-bit values."""
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    vals = {0, 1, -1, 2, -2, lo, lo + 1, hi, hi - 1}
    vals |= {signed(d, w) for d in DIVISORS}
    for k in sorted({2, 3, w // 2, w - 2, w - 1}):
        if 1 <= k < w:
            vals |= {signed((1 << k) + d, w) for d in (-1, 0, 1)}
            vals.add(signed(-(1 << k), w))
    return sorted(vals)


# Shift counts: in and out of [0, 64) and of the kind's width (to_cmm masks
# the count to 6 bits on amd64; the model reads it modulo 64).
SHIFT_COUNTS = [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 62, 63, 64, 65, 127, -1, -64]


def shift_counts(w):
    return sorted(set(SHIFT_COUNTS) | {w - 1, w, w + 1})


# Float literals: name -> value.  Every value prints exactly with -dcmm's
# 12 digits.
FLOATS = {
    "0.": 0.0,
    "-0.": -0.0,
    "1.": 1.0,
    "-1.": -1.0,
    "0.5": 0.5,
    "1.5": 1.5,
    "-1.5": -1.5,
    "1024.": 1024.0,
    "infinity": float("inf"),
    "neg_infinity": float("-inf"),
    "nan": float("nan"),
}


def fp_const(name, width):
    sort = FPSort(*A.FLOAT_SORT[width])
    v = FLOATS[name]
    if v != v:
        return fpNaN(sort)
    if v in (float("inf"), float("-inf")):
        return fpPlusInfinity(sort) if v > 0 else fpMinusInfinity(sort)
    if v == 0:
        return fpMinusZero(sort) if str(v).startswith("-") else fpPlusZero(sort)
    return FPVal(v, sort)


# ------------------------------------------------------ expressions
#
# An instance is an expression over the model's primitives (nested tuples):
#   ("var", ty, i)              parameter i, of OCaml type ty
#   ("int", kind, v)            integer literal (signed value of the kind)
#   ("float", width, name)      float literal (FLOATS)
#   ("bool", b)
#   ("arith", kind, op, checked, a, b)   op a key of A.INT_OP
#   ("neg", kind, a)  ("lnot", kind, a)
#   ("shift", kind, op, a, n)   n a tagged int count
#   ("cmp", kind, op, a, b)     -> bool, op a key of V.COMPARISON
#   ("cmp3", kind, sg, a, b)    -> int
#   ("fcmp", width, op, a, b)   -> bool, op a key of V.FLOAT_COMPARISON
#   ("physeq", op, a, b)        a, b int or bool -> bool
#   ("not", a)  ("untag", a)  ("tag", a)  ("ite", c, a, b)


def ty_of(e, params):
    h = e[0]
    if h == "var":
        return e[1]
    if h in ("int", "arith", "neg", "lnot", "shift"):
        return TY[e[1]]
    if h == "float":
        return FTY[e[1]]
    if h in ("bool", "cmp", "fcmp", "physeq", "not"):
        return "bool"
    if h in ("cmp3", "tag"):
        return "int"
    if h == "untag":
        return "int#"
    if h == "ite":
        return ty_of(e[2], params)
    raise SetupError(f"expression {e!r}")


def prim_of(e):
    """The flambda2 primitive the head of e becomes, as -dflambda prints it
    (validate_lowering.py's tables)."""
    h = e[0]
    if h == "arith":
        return V.ARITH[e[2]][1] + e[1]
    if h == "shift":
        return V.SHIFT[e[2]]
    if h == "cmp":
        return e[1] + V.COMPARISON[e[2]][1]
    if h == "cmp3":
        return e[1] + V.COMPARE3[e[2]][1]
    if h == "fcmp":
        return V.FLOAT_COMPARISON[e[2]][1]
    if h == "physeq":
        return f"(Phys_equal {e[1]})"
    if h == "not":
        return "Boolean_not"
    if h == "neg":
        return "-" + e[1]
    if h == "lnot":
        return "not"
    if h == "ite":  # Simplify rewrote it if the condition's primitive is gone
        return prim_of(e[1])
    return {"untag": "Untag_imm", "tag": "Tag_imm"}[h]


SYM = {
    "Add": "+",
    "Sub": "-",
    "Mul": "*",
    "Div Signed": "/",
    "Div Unsigned": "/u",
    "Mod Signed": "mod",
    "Mod Unsigned": "modu",
    "And": "land",
    "Or": "lor",
    "Xor": "lxor",
}
CMP_SYM = {
    "Eq": "=",
    "Neq": "<>",
    "Lt Signed": "<",
    "Gt Signed": ">",
    "Le Signed": "<=",
    "Ge Signed": ">=",
    "Lt Unsigned": "<u",
    "Gt Unsigned": ">u",
    "Le Unsigned": "<=u",
    "Ge Unsigned": ">=u",
}


def show(e):
    """A short form of an expression for the report."""
    h = e[0]
    if h == "var":
        return "xyz"[e[2]]
    if h in ("int",):
        return str(e[2])
    if h == "float":
        return e[2]
    if h == "bool":
        return "true" if e[1] else "false"
    if h == "arith":
        op = SYM[e[2]] + ("!" if e[3] else "")
        return f"({show(e[4])} {op} {show(e[5])})"
    if h == "neg":
        return f"(- {show(e[2])})"
    if h == "lnot":
        return f"(lnot {show(e[2])})"
    if h == "shift":
        return f"({show(e[3])} {e[2].lower()} {show(e[4])})"
    if h == "cmp":
        return f"({show(e[3])} {CMP_SYM[e[2]]} {show(e[4])})"
    if h == "cmp3":
        f = "compare" if e[2] == "Signed" else "ucompare"
        return f"({f} {show(e[3])} {show(e[4])})"
    if h == "fcmp":
        return f"({show(e[3])} {V.FLOAT_COMPARISON[e[2]][1]} {show(e[4])})"
    if h == "physeq":
        return f"({show(e[2])} {'==' if e[1] == 'Eq' else '!='} {show(e[3])})"
    if h in ("not", "untag", "tag"):
        return f"({h} {show(e[1])})"
    if h == "ite":
        return f"(if {show(e[1])} then {show(e[2])} else {show(e[3])})"
    raise SetupError(f"expression {e!r}")


# ---------------------------------------------------------- instances


class Inst:
    """family: Rule, Const, Fusion or Equal; group: the line of the report
    it is counted on; top: the flambda2 primitive whose absence from the
    simplified body means Simplify rewrote the instance."""

    def __init__(self, iid, family, group, expr, params, top=None):
        self.iid, self.family, self.group, self.expr = iid, family, group, expr
        self.params, self.top = params, top or prim_of(expr)
        self.res = ty_of(expr, params)
        self.fname = None
        self.skip = {}  # level -> why the instance is not checked there
        if uses_poly_neq(expr):
            self.skip["-Oclassic"] = (
                "Float_comp Neq exists only through Simplify_extcall's specialisation"
                " of caml_notequal, which -Oclassic does not run (the Cmm calls it)"
            )


def uses_poly_neq(e):
    if not isinstance(e, tuple):
        return False
    if e[0] == "fcmp" and e[2] == "Neq":
        return True
    return any(uses_poly_neq(x) for x in e[1:] if isinstance(x, tuple))


def var(ty, i):
    return ("var", ty, i)


def rule_instances(rules):
    """-> (instances, [(rule id, reason)] excluded).  Stops (SetupError) on
    a rule it cannot instantiate."""
    out, excluded = [], []
    nan = {w: ("float", w, "nan") for w in A.FLOAT_SORT}
    for r in sorted(rules, key=lambda r: r.id):
        fam = r.id.split(".")[0]
        o = r.outcome[0]
        if o == "Invalid":
            excluded.append((r.id, "Invalid: division by a known zero (unreachable)"))
            continue
        if fam == "NumConv":
            excluded.append((r.id, "src = dst conversion: no known operand"))
            continue
        if isinstance(r.const, tuple):
            raise SetupError(f"rule {r.id}: constant {r.const} has no instance")
        if fam == "IntArith":
            x, c = var(TY[r.kind], 0), ("int", r.kind, A.CONST[r.const])
            a, b = (x, c) if r.side == "rhs_known" else (c, x)
            e = ("arith", r.kind, r.op, False, a, b)
            out.append(Inst(r.id, "Rule", fam, e, [TY[r.kind]]))
        elif fam == "IntShift":
            if r.side == "rhs_known":  # x shift k
                e = (
                    "shift",
                    r.kind,
                    r.op,
                    var(TY[r.kind], 0),
                    ("int", "Tagged_immediate", A.CONST[r.const]),
                )
                params = [TY[r.kind]]
            else:  # k shift n
                e = (
                    "shift",
                    r.kind,
                    r.op,
                    ("int", r.kind, A.CONST[r.const]),
                    var("int", 0),
                )
                params = ["int"]
            out.append(Inst(r.id, "Rule", fam, e, params))
        elif fam == "CompareRecovery":
            prim, _, op = r.op.partition(" ")
            sg = r.const.split()[1]
            c3 = ("cmp3", r.kind, sg, var(TY[r.kind], 0), var(TY[r.kind], 1))
            zero = ("int", "Tagged_immediate", 0)
            a, b = (c3, zero) if r.side == "c_op_0" else (zero, c3)
            if prim == "Int_comp":
                e = ("cmp", "Tagged_immediate", op, a, b)
            elif prim == "Phys_equal":
                e = ("physeq", op, a, b)
            else:
                raise SetupError(f"rule {r.id}: primitive {prim}")
            out.append(
                Inst(r.id, "Rule", fam, e, [TY[r.kind]] * 2, top=c3_prim(r.kind, sg))
            )
        elif fam == "PhysEqual":
            k = ("bool", r.const == "true")
            # the boolean comes from a comparison (the rule needs Simplify to
            # know it is a boolean), and, separately, from a bool parameter
            for tag, b, params in (
                (
                    "",
                    (
                        "cmp",
                        "Tagged_immediate",
                        "Lt Signed",
                        var("int", 0),
                        var("int", 1),
                    ),
                    ["int", "int"],
                ),
                (".bool_parameter", var("bool", 0), ["bool"]),
            ):
                a, bb = (b, k) if r.side == "rhs_known" else (k, b)
                out.append(
                    Inst(r.id + tag, "Rule", fam, ("physeq", r.op, a, bb), params)
                )
        elif fam == "FloatComp":
            if r.outcome[0] != "Exactly":
                raise SetupError(f"rule {r.id}: outcome {r.outcome}")
            x = var(FTY[r.kind], 0)
            a, b = (x, nan[r.kind]) if r.side == "rhs_known" else (nan[r.kind], x)
            out.append(
                Inst(r.id, "Rule", fam, ("fcmp", r.kind, r.op, a, b), [FTY[r.kind]])
            )
        else:
            raise SetupError(f"rule {r.id}: family {fam} has no instance")
    return out, excluded


def c3_prim(kind, sg):
    return kind + V.COMPARE3[sg][1]


def binary_units():
    """validate_lowering.py's units with two operands, as (family, kind, op,
    checked): IntArith, IntShift, IntComp, Compare3, FloatComp, PhysEqual."""
    out = []
    for u in V.all_units():
        if u.family in (
            "IntArith",
            "IntShift",
            "IntComp",
            "Compare3",
            "FloatComp",
            "PhysEqual",
        ):
            out.append(u)
    return out


def unit_expr(u, a, b):
    if u.family == "IntArith":
        return ("arith", u.kind, u.op, u.safe, a, b)
    if u.family == "IntShift":
        return ("shift", u.kind, u.op, a, b)
    if u.family == "IntComp":
        return ("cmp", u.kind, u.op, a, b)
    if u.family == "Compare3":
        return ("cmp3", u.kind, u.op, a, b)
    if u.family == "FloatComp":
        return ("fcmp", u.kind, u.op, a, b)
    if u.family == "PhysEqual":
        return ("physeq", u.op, a, b)
    raise SetupError(u.uid)


def operand_tys(u):
    if u.family == "IntShift":
        return TY[u.kind], "int"
    if u.family == "FloatComp":
        return FTY[u.kind], FTY[u.kind]
    if u.family == "PhysEqual":
        return "int", "int"
    return TY[u.kind], TY[u.kind]


def literal(ty, v):
    if ty in WIDTH_OF_FTY:
        return ("float", WIDTH_OF_FTY[ty], v)
    return ("int", KIND_OF[ty], v)


def const_instances():
    """-> (instances, [(group, constant, reason)] excluded)."""
    out, excluded = [], []
    for u in binary_units():
        ta, tb = operand_tys(u)
        for side in ("lhs", "rhs"):
            ty = ta if side == "lhs" else tb
            other = tb if side == "lhs" else ta
            if ty in WIDTH_OF_FTY:
                vals = list(FLOATS)
            elif u.family == "IntShift" and side == "rhs":
                vals = shift_counts(width(u.kind))
            else:
                vals = constants(width(KIND_OF[ty]))
            group = f"{u.uid}, constant {side}"
            for v in vals:
                c, x = literal(ty, v), var(other, 0)
                a, b = (c, x) if side == "lhs" else (x, c)
                if (
                    u.family == "IntArith"
                    and u.op.startswith(("Div", "Mod"))
                    and side == "rhs"
                    and v == 0
                    and not u.safe
                ):
                    excluded.append(
                        (
                            group,
                            v,
                            "outside the model's domain (unchecked division by 0)",
                        )
                    )
                    continue
                out.append(
                    Inst(f"{group} {v}", "Const", group, unit_expr(u, a, b), [other])
                )
    return out, excluded


def equal_instances():
    out = []
    for u in binary_units():
        ta, tb = operand_tys(u)
        if ta != tb:
            if u.family == "IntShift" and u.kind == "Tagged_immediate":
                ta = tb = "int"
            else:
                continue
        x = var(ta, 0)
        out.append(
            Inst(
                f"{u.uid}, x op x",
                "Equal",
                f"Equal {u.family}",
                unit_expr(u, x, x),
                [ta],
            )
        )
    return out


# Fusions: (group, combining functions in cmm_helpers.ml / to_cmm, builder).
def fusion_instances():
    out = []

    seen = set()

    def add(group, e, params):
        iid = f"{group}: {show(e)} [{', '.join(params)}]"
        if iid not in seen:  # some templates repeat for other constants
            seen.add(iid)
            out.append(Inst(iid, "Fusion", group, e, params))

    T = "Tagged_immediate"
    # Boolean_not of a comparison: To_cmm boolean_not -> Cmm_helpers.mk_not
    # (negate_integer_comparison / negate_float_comparison).
    for kind in X.INT_KINDS:
        ty = TY[kind]
        for op in V.COMPARISON:
            add(
                "not of an integer comparison (mk_not)",
                ("not", ("cmp", kind, op, var(ty, 0), var(ty, 1))),
                [ty, ty],
            )
    for w in A.FLOAT_SORT:
        ty = FTY[w]
        for op in V.FLOAT_COMPARISON:
            if op == "Neq":
                continue
            add(
                "not of a float comparison (mk_not)",
                ("not", ("fcmp", w, op, var(ty, 0), var(ty, 1))),
                [ty, ty],
            )
    add(
        "not of not (mk_not)",
        ("not", ("not", ("cmp", T, "Lt Signed", var("int", 0), var("int", 1)))),
        ["int", "int"],
    )
    # A three-way compare against a non-zero constant (mk_compare_ints_untagged,
    # tag_int, cmp_int; Comparison_result only handles 0).
    for kind in ("Tagged_immediate", "Naked_int64", "Naked_int8"):
        ty = TY[kind]
        for sg in ("Signed", "Unsigned"):
            c3 = ("cmp3", kind, sg, var(ty, 0), var(ty, 1))
            for k in (-1, 1, 2):
                for op in (
                    "Eq",
                    "Neq",
                    "Lt Signed",
                    "Gt Signed",
                    "Le Signed",
                    "Ge Unsigned",
                ):
                    add(
                        "compare result against a constant (tag_int, cmp_int)",
                        ("cmp", T, op, c3, ("int", T, k)),
                        [ty, ty],
                    )
                add(
                    "compare result against a constant (tag_int, cmp_int)",
                    ("physeq", "Eq", c3, ("int", T, k)),
                    [ty, ty],
                )
    # Additions of constants feeding an addition, a subtraction, a
    # multiplication, a shift or a comparison (add_const, add_int, sub_int,
    # mul_int's Caddi case, lsl_int's Caddi case, eq's Csubi case,
    # mul_int_caml / add_int_caml / sub_int_caml for tagged integers).
    for kind in ("Tagged_immediate", "Naked_immediate", "Naked_int8", "Naked_int64"):
        ty, w = TY[kind], width(kind)
        lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
        x, y = var(ty, 0), var(ty, 1)

        def k(v):
            return ("int", kind, signed(v, w))

        for c1, c2 in ((1, 2), (3, -5), (hi, 1), (lo, -1), (1, hi), (-1, lo), (7, 100)):
            inner_add = ("arith", kind, "Add", False, x, k(c1))
            inner_sub = ("arith", kind, "Sub", False, x, k(c1))
            g = "constant additions feeding arithmetic (add_const, sub_int, mul_int)"
            add(g, ("arith", kind, "Add", False, inner_add, k(c2)), [ty])
            add(g, ("arith", kind, "Sub", False, inner_add, k(c2)), [ty])
            add(g, ("arith", kind, "Add", False, inner_sub, k(c2)), [ty])
            add(g, ("arith", kind, "Sub", False, k(c2), inner_add), [ty])
            add(g, ("arith", kind, "Mul", False, inner_add, k(c2)), [ty])
            add(g, ("arith", kind, "Mul", False, k(c2), inner_sub), [ty])
            add(g, ("arith", kind, "Add", False, inner_add, y), [ty, ty])
            g = "constant additions feeding a comparison (eq, cmp_int)"
            for op in ("Eq", "Neq", "Lt Signed", "Ge Unsigned"):
                add(g, ("cmp", kind, op, inner_add, k(c2)), [ty])
                add(
                    g,
                    ("cmp", kind, op, k(c2), ("arith", kind, "Sub", False, k(c1), x)),
                    [ty],
                )
            g = "constant additions feeding a shift (lsl_int, lsl_int_caml_raw)"
            for n in (1, 3):
                add(g, ("shift", kind, "Lsl", inner_add, ("int", T, n)), [ty])
    # Shifts by constants feeding shifts (lsl_int, lsr_int, asr_int nesting,
    # sign_extend / zero_extend for small kinds, low_bits).
    for kind in ("Tagged_immediate", "Naked_int64", "Naked_int32", "Naked_int8"):
        ty = TY[kind]
        for op1 in SHIFT_OPS:
            for op2 in SHIFT_OPS:
                for c1, c2 in (
                    (1, 1),
                    (3, 60),
                    (31, 32),
                    (62, 1),
                    (63, 63),
                    (2, 62),
                    (7, 1),
                ):
                    inner = ("shift", kind, op1, var(ty, 0), ("int", T, c1))
                    add(
                        "constant shifts feeding shifts (lsl_int, lsr_int, asr_int)",
                        ("shift", kind, op2, inner, ("int", T, c2)),
                        [ty],
                    )
    # Shifts and masks (lsr_int / asr_int / lsl_int on Cand, Cor, Cxor with
    # a constant; and_const; low_bits).
    for kind in ("Tagged_immediate", "Naked_int64", "Naked_int16"):
        ty, w = TY[kind], width(kind)
        x = var(ty, 0)
        for m in (1, 255, -8, (1 << (w - 1)) - 1):
            km = ("int", kind, signed(m, w))
            for c in (1, 8, w - 2):
                kc = ("int", T, c)
                g = "shifts and masks (lsr_int, asr_int, lsl_int, and_const)"
                add(
                    g,
                    ("arith", kind, "And", False, ("shift", kind, "Lsr", x, kc), km),
                    [ty],
                )
                add(
                    g,
                    ("arith", kind, "And", False, ("shift", kind, "Lsl", x, kc), km),
                    [ty],
                )
                add(
                    g,
                    ("shift", kind, "Lsr", ("arith", kind, "And", False, x, km), kc),
                    [ty],
                )
                add(
                    g,
                    ("shift", kind, "Asr", ("arith", kind, "And", False, x, km), kc),
                    [ty],
                )
                add(
                    g,
                    ("shift", kind, "Lsr", ("arith", kind, "Or", False, x, km), kc),
                    [ty],
                )
                add(
                    g,
                    ("shift", kind, "Asr", ("arith", kind, "Or", False, x, km), kc),
                    [ty],
                )
                add(
                    g,
                    ("shift", kind, "Lsl", ("arith", kind, "Xor", False, x, km), kc),
                    [ty],
                )
    # Bitwise operations with constants feeding each other (xor_const,
    # or_const, and_const, not_int).
    for kind in ("Tagged_immediate", "Naked_int64", "Naked_int8"):
        ty, w = TY[kind], width(kind)
        x = var(ty, 0)
        for c1, c2 in ((5, 3), (-1, 7), (255, -256)):
            k1, k2 = ("int", kind, signed(c1, w)), ("int", kind, signed(c2, w))
            g = "bitwise constants feeding bitwise operations (xor_const, or_const, and_const, not_int)"
            for op in ("And", "Or", "Xor"):
                add(
                    g,
                    ("arith", kind, op, False, ("arith", kind, op, False, x, k1), k2),
                    [ty],
                )
            add(g, ("lnot", kind, ("arith", kind, "Xor", False, x, k1)), [ty])
            add(g, ("arith", kind, "Xor", False, ("lnot", kind, x), k1), [ty])
    # lnot on both sides of a comparison, or on one side against a constant
    # (cmp_int swaps the comparison).
    for kind in (
        "Naked_immediate",
        "Naked_int64",
        "Naked_nativeint",
        "Naked_int32",
        "Tagged_immediate",
    ):
        ty = TY[kind]
        x, y = var(ty, 0), var(ty, 1)
        for op in V.COMPARISON:
            g = "lnot in comparisons (cmp_int)"
            add(g, ("cmp", kind, op, ("lnot", kind, x), ("lnot", kind, y)), [ty, ty])
            add(g, ("cmp", kind, op, ("lnot", kind, x), ("int", kind, 5)), [ty])
            add(g, ("cmp", kind, op, ("int", kind, -6), ("lnot", kind, x)), [ty])
    # Tagging and untagging around shifts and additions (tag_int,
    # untag_int, the Tagged_immediate shift lowerings).
    x, n = var("int", 0), var("int#", 0)
    for c in (1, 2, 62):
        kc = ("int", T, c)
        g = "tag / untag round trips (tag_int, untag_int)"
        add(g, ("untag", ("shift", T, "Asr", x, kc)), ["int"])
        add(g, ("untag", ("shift", T, "Lsr", x, kc)), ["int"])
        add(g, ("untag", ("shift", T, "Lsl", x, kc)), ["int"])
        add(g, ("tag", ("shift", "Naked_immediate", "Asr", n, kc)), ["int#"])
        add(g, ("tag", ("shift", "Naked_immediate", "Lsr", n, kc)), ["int#"])
        add(g, ("tag", ("shift", "Naked_immediate", "Lsl", n, kc)), ["int#"])
        add(g, ("untag", ("arith", T, "Add", False, x, ("int", T, c))), ["int"])
        add(
            g,
            (
                "tag",
                (
                    "arith",
                    "Naked_immediate",
                    "Add",
                    False,
                    n,
                    ("int", "Naked_immediate", c),
                ),
            ),
            ["int#"],
        )
    add("tag / untag round trips (tag_int, untag_int)", ("tag", ("untag", x)), ["int"])
    add("tag / untag round trips (tag_int, untag_int)", ("untag", ("tag", n)), ["int#"])
    # An or of a shifted value and a constant, then an addition: add_const,
    # add_int and sub_int read (or (<< e k) n) with n < 2^k as (+ (<< e k) n)
    # (prefer_add), and add_const's result is compared with add_const''s by
    # check_equal_3 (oxcaml #7111: the compiler stopped on [+ 0], which only
    # -Oclassic leaves for Cmm_helpers).  Constants 1 and 6 are below 2^k for
    # some k, 8 is not.
    g = "an or of a shifted value feeding an addition (add_const, prefer_add)"
    for kind in ("Tagged_immediate", "Naked_int64", "Naked_nativeint", "Naked_int32"):
        ty, w = TY[kind], width(kind)
        x, y = var(ty, 0), var(ty, 1)

        def k(v):
            return ("int", kind, signed(v, w))

        for sh in (1, 3, w - 1):
            for c in (1, 6, 8):
                e = ("shift", kind, "Lsl", x, ("int", T, sh))
                e = ("arith", kind, "Or", False, e, k(c))
                for n in (0, 5):
                    add(g, ("arith", kind, "Add", False, e, k(n)), [ty])
                    add(g, ("arith", kind, "Sub", False, e, k(n)), [ty])
                add(g, ("arith", kind, "Add", False, k(0), e), [ty])
                add(g, ("arith", kind, "Add", False, e, y), [ty, ty])
                add(g, ("arith", kind, "Sub", False, y, e), [ty, ty])
                add(g, ("arith", kind, "Sub", False, e, y), [ty, ty])
    # A tagged shift result consumed untagged: untag_int of
    # (or (>>u x n) 1) or (or (>>s x n) 1) becomes one shift by n + 1, which
    # must stay below 64 (oxcaml #347: (x lsr 63) mod 2).  Untag_imm, the
    # signed division and modulus (div_int_caml, mod_int_caml), the
    # multiplication (mul_int_caml untags its second operand) and a shift
    # count all untag.
    x, y = var("int", 0), var("int", 1)
    g = "untagging a shift result (untag_int)"
    for op in ("Lsr", "Asr"):
        for c in (1, 62, 63):
            sh = ("shift", T, op, x, ("int", T, c))
            add(g, ("untag", sh), ["int"])
            add(g, ("arith", T, "Mod Signed", False, sh, ("int", T, 2)), ["int"])
            add(g, ("arith", T, "Div Signed", False, sh, ("int", T, 3)), ["int"])
            add(g, ("arith", T, "Mul", False, y, sh), ["int", "int"])
            add(g, ("shift", T, "Lsl", y, sh), ["int", "int"])
    # An equality between a constant and a constant minus a variable: eq
    # rewrites [n = m - c] to [c = m - n], and m - n must not overflow the
    # compiler's 63-bit integers (oxcaml #227).  The constants: the pairs of
    # #227's test, and pairs at the edges of each width.
    g = "equality with a constant minus a variable (eq)"
    for kind in (
        "Tagged_immediate",
        "Naked_immediate",
        "Naked_int64",
        "Naked_nativeint",
    ):
        ty, w = TY[kind], width(kind)
        lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
        x = var(ty, 0)
        pairs = [
            (1 << (w - 3), -(1 << (w - 2))),
            (-(1 << (w - 3)), (1 << (w - 2)) - 1),
            ((1 << (w - 2)) - 1, -(1 << (w - 2))),
            (-(1 << (w - 2)), (1 << (w - 2)) - 1),
            (hi, lo),
            (lo, hi),
            (hi, -1),
            (lo, 1),
        ]
        if kind == "Tagged_immediate":
            pairs.append((0x1000_0000_0000_0000, -0x4000_0000_0000_0000))
        if kind == "Naked_int64":
            pairs.append((0x2000_0000_0000_0000, -0x4000_0000_0000_0000))
        for m, n in pairs:
            km, kn = ("int", kind, signed(m, w)), ("int", kind, signed(n, w))
            sub = ("arith", kind, "Sub", False, km, x)
            for op in ("Eq", "Neq"):
                add(g, ("cmp", kind, op, sub, kn), [ty])
                add(g, ("cmp", kind, op, kn, sub), [ty])
    # Chains on small integers (low_bits drops the inner sign extension;
    # div and mod need sign-extended operands).
    for kind in ("Naked_int8", "Naked_int16", "Naked_int32"):
        ty = TY[kind]
        x, y, z = var(ty, 0), var(ty, 1), var(ty, 2)
        g = "small-integer chains (low_bits, sign_extend)"
        add(
            g,
            ("arith", kind, "Add", False, ("arith", kind, "Add", False, x, y), z),
            [ty] * 3,
        )
        add(
            g,
            ("arith", kind, "Add", False, ("arith", kind, "Mul", False, x, y), z),
            [ty] * 3,
        )
        add(
            g,
            (
                "arith",
                kind,
                "Div Signed",
                False,
                ("arith", kind, "Add", False, x, y),
                z,
            ),
            [ty] * 3,
        )
        add(
            g,
            (
                "arith",
                kind,
                "Mod Unsigned",
                False,
                ("arith", kind, "Mul", False, x, y),
                z,
            ),
            [ty] * 3,
        )
        add(
            g,
            (
                "shift",
                kind,
                "Lsr",
                ("arith", kind, "Mul", False, x, ("int", kind, 3)),
                ("int", T, 2),
            ),
            [ty],
        )
        add(
            g,
            (
                "shift",
                kind,
                "Asr",
                ("arith", kind, "Add", False, x, ("int", kind, 100)),
                ("int", T, 1),
            ),
            [ty],
        )
        add(
            g,
            ("cmp", kind, "Lt Unsigned", ("arith", kind, "Sub", False, x, y), z),
            [ty] * 3,
        )
    # Equality-guarded selections (Cmm_helpers.csel's equal-arms case).
    for kind in ("Tagged_immediate", "Naked_int64"):
        ty = TY[kind]
        x, y = var(ty, 0), var(ty, 1)
        g = "selections guarded by an equality (csel)"
        add(g, ("ite", ("cmp", kind, "Eq", x, y), x, y), [ty, ty])
        add(g, ("ite", ("cmp", kind, "Neq", x, y), x, y), [ty, ty])
        add(
            g,
            ("ite", ("cmp", kind, "Eq", x, ("int", kind, 5)), ("int", kind, 5), x),
            [ty],
        )
    return out


SHIFT_OPS = ["Lsl", "Lsr", "Asr"]


def all_instances(rules):
    rule_insts, rule_excluded = rule_instances(rules)
    const_insts, const_excluded = const_instances()
    insts = rule_insts + const_insts + fusion_instances() + equal_instances()
    seen = set()
    for i, inst in enumerate(insts):
        if inst.iid in seen:
            raise SetupError(f"two instances named {inst.iid}")
        seen.add(inst.iid)
        inst.fname = f"t{i}"
    return insts, rule_excluded, const_excluded


# ------------------------------------------------------- OCaml source

PRELUDE = [
    "(* Generated by validate_instances.py. *)",
    'external unbox_float : float -> float# = "%unbox_float"',
    'external unbox_float32 : float32 -> float32_u = "%unbox_float32"',
    'external box_float : float# -> float = "%box_float"',
    'external box_float32 : float32_u -> float32 = "%box_float32"',
    'external fdiv : float -> float -> float = "%divfloat"',
    'external fdiv32 : float32 -> float32 -> float32 = "%divfloat32"',
    "external notequal : 'a -> 'a -> bool = \"%notequal\"",
    "let[@inline always] poly_notequal a b = notequal a b",
    "external phys_eq : 'a -> 'a -> bool = \"%eq\"",
    "external phys_neq : 'a -> 'a -> bool = \"%noteq\"",
    'external boolnot : bool -> bool = "%boolnot"',
    'external untag_int : int -> int# = "%int#_of_int"',
    'external tag_int : int# -> int = "%int_of_int#"',
]


class Source:
    def __init__(self):
        self.externals = {}

    def ext(self, prim, sig):
        name = "e_" + re.sub(r"[^a-z0-9_]", "", prim.replace("#", "u"))
        old = self.externals.setdefault(name, (prim, sig))
        if old != (prim, sig):
            raise SetupError(f"external {name}: {old} and {(prim, sig)}")
        return name

    def int_lit(self, kind, v):
        w = width(kind)
        if not -(1 << (w - 1)) <= v < (1 << (w - 1)):
            raise SetupError(f"literal {v} out of range for {kind}")
        body = str(v) if v >= 0 else hex(v % (1 << w))  # no negative # literals
        return f"({'' if kind == 'Tagged_immediate' else '#'}{body}{SUFFIX[kind]})"

    def float_lit(self, wd, name):
        """A float# / float32# literal: #1.5, (unbox_float (-1.5)) (no negative
        # literals), (unbox_float (fdiv 0. 0.)) for NaN and the infinities."""
        unbox, div, s = (
            ("unbox_float32", "fdiv32", "s")
            if wd == "Float32"
            else ("unbox_float", "fdiv", "")
        )
        made = {"nan": "0.", "infinity": "1.", "neg_infinity": "(-1.{s})"}
        if name in made:
            return f"({unbox} ({div} {made[name].format(s=s)}{s if name != 'neg_infinity' else ''} 0.{s}))"
        if name.startswith("-"):
            return f"({unbox} ({name}{s}))"
        return f"#{name}{s}"

    def ml(self, e):
        h = e[0]
        if h == "var":
            return f"p{e[2]}"
        if h == "int":
            return self.int_lit(e[1], e[2])
        if h == "float":
            return self.float_lit(e[1], e[2])
        if h == "bool":
            return "true" if e[1] else "false"
        if h == "arith":
            kind, op, checked = e[1], e[2], e[3]
            suffix = V.ARITH[op][0]
            if op.startswith(("Div", "Mod")) and not checked:
                suffix = "unsafe_" + suffix
            t = TY[kind]
            f = self.ext(f"%{PRE[kind]}_{suffix}", f"{t} -> {t} -> {t}")
            return f"({f} {self.ml(e[4])} {self.ml(e[5])})"
        if h in ("neg", "lnot"):
            t = TY[e[1]]
            name = "neg" if h == "neg" else "not"
            f = self.ext(f"%{PRE[e[1]]}_{name}", f"{t} -> {t}")
            return f"({f} {self.ml(e[2])})"
        if h == "shift":
            t = TY[e[1]]
            f = self.ext(f"%{PRE[e[1]]}_{V.SHIFT[e[2]]}", f"{t} -> int -> {t}")
            return f"({f} {self.ml(e[3])} {self.ml(e[4])})"
        if h == "cmp":
            t = TY[e[1]]
            f = self.ext(f"%{PRE[e[1]]}_{V.COMPARISON[e[2]][0]}", f"{t} -> {t} -> bool")
            return f"({f} {self.ml(e[3])} {self.ml(e[4])})"
        if h == "cmp3":
            t = TY[e[1]]
            f = self.ext(f"%{PRE[e[1]]}_{V.COMPARE3[e[2]][0]}", f"{t} -> {t} -> int")
            return f"({f} {self.ml(e[3])} {self.ml(e[4])})"
        if h == "fcmp":
            wd, op = e[1], e[2]
            if op == "Neq":  # see validate_lowering.py: via polymorphic (<>)
                box = "box_float32" if wd == "Float32" else "box_float"
                return (
                    f"(poly_notequal ({box} {self.ml(e[3])}) ({box} {self.ml(e[4])}))"
                )
            t = FTY[wd]
            f = self.ext(
                f"%{FPRE[wd]}_{V.FLOAT_COMPARISON[op][0]}", f"{t} -> {t} -> bool"
            )
            return f"({f} {self.ml(e[3])} {self.ml(e[4])})"
        if h == "physeq":
            f = "phys_eq" if e[1] == "Eq" else "phys_neq"
            return f"({f} {self.ml(e[2])} {self.ml(e[3])})"
        if h == "not":
            return f"(boolnot {self.ml(e[1])})"
        if h == "untag":
            return f"(untag_int {self.ml(e[1])})"
        if h == "tag":
            return f"(tag_int {self.ml(e[1])})"
        if h == "ite":
            return f"(if {self.ml(e[1])} then {self.ml(e[2])} else {self.ml(e[3])})"
        raise SetupError(f"expression {e!r}")

    def module(self, insts):
        body = []
        for inst in insts:
            ps = " ".join(f"(p{i} : {t})" for i, t in enumerate(inst.params))
            body.append(f"let {inst.fname} {ps} = {self.ml(inst.expr)}")
        exts = [
            f'external {n} : {sig} = "{p}"'
            for n, (p, sig) in sorted(self.externals.items())
        ]
        return "\n".join(PRELUDE + exts + body) + "\n"


# ------------------------------------------------------ compiling


def compile_chunk(args):
    """Compile one chunk at one level -> (path of the dump, error or None)."""
    ocamlopt, flags, d, name, text = args
    with open(os.path.join(d, name + ".ml"), "w") as f:
        f.write(text)
    p = subprocess.run(
        [ocamlopt] + flags + ["-c", "-dcmm", "-dflambda", name + ".ml"],
        cwd=d,
        capture_output=True,
        text=True,
    )
    dump = os.path.join(d, name + ".dumps")
    with open(dump, "w") as f:
        f.write(p.stdout + p.stderr)
    if p.returncode != 0:
        return (
            dump,
            f"compiling {name}.ml failed (status {p.returncode}):\n{(p.stdout + p.stderr)[-2000:]}",
        )
    return dump, None


def compiler_message(output):
    """The error a failed compilation printed (its output after the dumps):
    a fatal error with its next line, else the first line naming an error."""
    m = re.search(r"^>> (Fatal error: .*)\n(.*)", output, re.M)
    if m:
        return " ".join((m.group(1) + " " + m.group(2)).split())[:300]
    lines = [l.strip() for l in output.split("\n") if l.strip()]
    hits = [l for l in lines if re.search(r"error|exception", l, re.I)]
    return ((hits or lines[-1:] or ["no output"])[0])[:300]


def split_dumps(dump, module):
    """-> ({fname: Cmm function text}, {fname: [flambda2 primitive heads]},
    {fname: problem}).  Works for both -O3/default (code ids end in _code,
    "After simplify") and -Oclassic (no _code suffix, "After raw")."""
    cmm, fl, bad = {}, {}, {}
    name_re = re.compile(rf"caml{module}__(t\d+)_\d+_\d+(?:_code)?\b")
    cut = dump.find("\n(function")
    flambda, cmm_text = (dump[:cut], dump[cut:]) if cut >= 0 else (dump, "")
    starts = [m.start() + 1 for m in re.finditer(r"\n\(function", cmm_text)]
    for s, e in zip(starts, starts[1:] + [len(cmm_text)]):
        block = cmm_text[s:e]
        m = name_re.search(block.split("\n", 1)[0])
        if not m:
            continue
        fname = m.group(1)
        if fname in cmm:
            bad[fname] = "two Cmm functions"
        cmm[fname] = block.rstrip()
    head = re.compile(rf"^( *)\(?caml{module}__(t\d+)_\d+_\d+(?:_code)? =", re.M)
    for m in head.finditer(flambda):
        # the code block runs to the next line indented no deeper than its header
        stop = re.compile(rf"\n {{0,{len(m.group(1))}}}\S").search(flambda, m.end())
        block = flambda[m.end() : stop.start() if stop else len(flambda)]
        if block.lstrip().startswith("(Deleted)"):
            continue
        fname = m.group(2)
        if fname in fl:
            bad[fname] = "two -dflambda code blocks"
        fl[fname] = re.findall(r"#One =\s*\(\((\([^()]*\)|[^\s()]+)", block)
    return cmm, fl, bad


# ------------------------------------------------------- the model (z3)


class BVModel:
    """The model's value of an expression over z3 bit-vectors, with the
    parameters encoded as validate_lowering.py's calling convention says."""

    def __init__(self, params):
        self.ins, self.words, self.pre, self.vals = [], [], [], []
        self.raises = None
        for i, ty in enumerate(params):
            if ty in KIND_OF:
                k = KIND_OF[ty]
                x = BitVec(f"x{i}", width(k))
                self.ins.append(x)
                self.words.append(V.encode(k, x))
                self.vals.append(("i", k, x))
            elif ty == "bool":
                b = BitVec(f"x{i}", IMM)
                self.ins.append(b)
                self.words.append(V.encode("Tagged_immediate", b))
                self.pre.append(Or(b == 0, b == 1))
                self.vals.append(("b", b == 1))
            elif ty in WIDTH_OF_FTY:
                wd = WIDTH_OF_FTY[ty]
                eb, sb = A.FLOAT_SORT[wd]
                xb = BitVec(f"x{i}", eb + sb)
                fp = fpBVToFP(xb, FPSort(eb, sb))
                self.ins.append(xb)
                self.words.append(fp)
                self.vals.append(("f", wd, fp))
            else:
                raise SetupError(f"parameter type {ty}")

    def ev(self, e, top=True):
        h = e[0]
        if h == "var":
            return self.vals[e[2]]
        if h == "int":
            return ("i", e[1], BitVecVal(e[2] % (1 << width(e[1])), width(e[1])))
        if h == "float":
            return ("f", e[1], fp_const(e[2], e[1]))
        if h == "bool":
            return ("b", BoolVal(e[1]))
        if h == "arith":
            kind, op, checked = e[1], e[2], e[3]
            a, b = self.int(e[4], kind), self.int(e[5], kind)
            if op.startswith(("Div", "Mod")):
                if checked:
                    if not top or self.raises is not None:
                        raise SetupError("a checked division below the top")
                    self.raises = b == 0
                else:
                    self.pre.append(b != 0)
            return ("i", kind, A.INT_OP[op](a, b))
        if h == "neg":
            a = self.int(e[2], e[1])
            return ("i", e[1], A.int_outcome(("Negation_of_the_other_side",), a))
        if h == "lnot":
            return ("i", e[1], ~self.int(e[2], e[1]))
        if h == "shift":
            kind = e[1]
            ((R, w),) = [t for t in A.SHIFT_TARGETS[kind] if t[0] == WORD]
            a, n = self.int(e[3], kind), self.int(e[4], "Tagged_immediate")
            return ("i", kind, A.run_time_shift(kind, e[2], a, n, R, masked=True))
        if h == "cmp":
            return ("b", A.comparison(e[2], self.int(e[3], e[1]), self.int(e[4], e[1])))
        if h == "cmp3":
            a, b = self.int(e[3], e[1]), self.int(e[4], e[1])
            return ("i", "Tagged_immediate", A.compare3(a, b, e[2], IMM))
        if h == "fcmp":
            a, b = self.ev(e[3], False), self.ev(e[4], False)
            return ("b", A.FLOAT_COMP[e[2]](a[2], b[2]))
        if h == "physeq":
            a, b = self.imm(e[2]), self.imm(e[3])
            return ("b", A.comparison(e[1], a, b))
        if h == "not":
            return ("b", Not(self.bool(e[1])))
        if h == "untag":
            return ("i", "Naked_immediate", self.int(e[1], "Tagged_immediate"))
        if h == "tag":
            return ("i", "Tagged_immediate", self.int(e[1], "Naked_immediate"))
        if h == "ite":
            c = self.bool(e[1])
            a, b = self.ev(e[2], False), self.ev(e[3], False)
            if a[0] != "i" or a[:2] != b[:2]:
                raise SetupError(f"ite of {a[:2]} and {b[:2]}")
            return ("i", a[1], If(c, a[2], b[2]))
        raise SetupError(f"expression {e!r}")

    def int(self, e, kind):
        v = self.ev(e, False)
        if v[0] != "i" or v[1] != kind:
            raise SetupError(f"{show(e)} is not a {kind}")
        return v[2]

    def imm(self, e):
        v = self.ev(e, False)
        if v[0] == "b":
            return If(v[1], BitVecVal(1, IMM), BitVecVal(0, IMM))
        if v[0] == "i" and v[1] == "Tagged_immediate":
            return v[2]
        raise SetupError(f"{show(e)} is not an immediate")

    def bool(self, e):
        v = self.ev(e, False)
        if v[0] != "b":
            raise SetupError(f"{show(e)} is not a bool")
        return v[1]

    def spec(self, e):
        """-> (inputs, words, preconditions, expected) as in
        validate_lowering.spec: expected ('val', word) or ('checked',
        divisor is zero, word)."""
        v = self.ev(e)
        word = V.encode_bool(v[1]) if v[0] == "b" else V.encode(v[1], v[2])
        if self.raises is not None:
            return self.ins, self.words, self.pre, ("checked", self.raises, word)
        return self.ins, self.words, self.pre, ("val", word)


class LinearDefs:
    """Fresh integer variables with the linear constraints that define them
    (each has exactly one solution for any value of its arguments).  Every
    term gets an interval (bounds) from the parameters' ranges; a wrap or a
    rounding whose argument's interval makes it exact is not given a fresh
    variable, and every fresh variable is bounded."""

    def __init__(self, prefix):
        self.defs, self.n, self.prefix = [], 0, prefix
        self.vb, self.memo = {}, {}

    def fresh(self, lo=None, hi=None):
        self.n += 1
        v = Int(f"{self.prefix}{self.n}")
        self.declare(v, lo, hi)
        return v

    def declare(self, v, lo, hi):
        self.vb[str(v)] = (lo, hi)
        if lo is not None:
            self.defs.append(v >= lo)
        if hi is not None:
            self.defs.append(v <= hi)

    def bounds(self, t):
        """An interval [lo, hi] containing every value of t (None: unbounded)."""
        key = t.get_id()
        if key in self.memo:
            return self.memo[key][0]
        if is_int_value(t):
            r = (t.as_long(), t.as_long())
        elif is_const(t):
            r = self.vb.get(str(t), (None, None))
        else:
            k, ch = t.decl().kind(), t.children()
            bs = [self.bounds(c) for c in ch] if k != Z3_OP_ITE else None
            if k == Z3_OP_ADD:
                r = (add_b([x[0] for x in bs]), add_b([x[1] for x in bs]))
            elif k == Z3_OP_SUB:
                lo = add_b([bs[0][0]] + [neg_b(x[1]) for x in bs[1:]])
                hi = add_b([bs[0][1]] + [neg_b(x[0]) for x in bs[1:]])
                r = (lo, hi)
            elif k == Z3_OP_UMINUS:
                r = (neg_b(bs[0][1]), neg_b(bs[0][0]))
            elif k == Z3_OP_MUL and sum(c[0] is None or c[0] != c[1] for c in bs) <= 1:
                r = (1, 1)
                for c in bs:
                    if c[0] is not None and c[0] == c[1]:
                        r = (
                            (r[0] * c[0], r[1] * c[0])
                            if c[0] >= 0
                            else (r[1] * c[0], r[0] * c[0])
                        )
                for c in bs:
                    if not (c[0] is not None and c[0] == c[1]):
                        r = mul_b(c, r[0])
            elif k == Z3_OP_ITE:
                (l1, h1), (l2, h2) = self.bounds(ch[1]), self.bounds(ch[2])
                r = (
                    None if l1 is None or l2 is None else min(l1, l2),
                    None if h1 is None or h2 is None else max(h1, h2),
                )
            else:
                r = (None, None)
        # Keep t alive with its bounds: z3 reuses the id of a freed term.
        self.memo[key] = (r, t)
        return r

    def floordiv(self, t, k):
        """floor(t / k) for a constant k > 0."""
        if k == 1:
            return t
        lo, hi = self.bounds(t)
        qlo = None if lo is None else lo // k
        qhi = None if hi is None else hi // k
        if qlo is not None and qlo == qhi:
            return IntVal(qlo)
        q = self.fresh(qlo, qhi)
        self.defs += [q * k <= t, t < q * k + k]
        return q

    def mod(self, t, k):
        return t - k * self.floordiv(t, k)

    def wrap(self, t, bits, signed_range):
        """t modulo 2^bits, in [-2^(bits-1), 2^(bits-1)) or [0, 2^bits)."""
        m = 1 << bits
        base = -(m >> 1) if signed_range else 0
        lo, hi = self.bounds(t)
        jlo = None if lo is None else (lo - base) // m
        jhi = None if hi is None else (hi - base) // m
        if jlo is not None and jlo == jhi:
            return t if jlo == 0 else t - jlo * m
        r, k = self.fresh(base, base + m - 1), self.fresh(jlo, jhi)
        self.defs.append(r == t - m * k)
        return r

    def tdiv(self, t, d):
        """Division of t by the constant d != 0, truncated toward zero."""
        lo, hi = self.bounds(t)
        big = None if lo is None or hi is None else max(abs(lo), abs(hi)) // abs(d)
        q = self.fresh(None if big is None else -big, big)
        r = t - d * q
        ad = abs(d)
        self.defs.append(If(t >= 0, And(r >= 0, r < ad), And(r <= 0, r > -ad)))
        return q

    def unsigned(self, v, w):
        """v modulo 2^w, for v in [-2^w, 2^w)."""
        lo, hi = self.bounds(v)
        if lo is not None and hi is not None and lo >= 0 and hi < 1 << w:
            return v
        if lo is not None and hi is not None and lo >= -(1 << w) and hi < 0:
            return v + (1 << w)
        r = If(v < 0, v + (1 << w), v)
        self.memo[r.get_id()] = ((0, (1 << w) - 1), r)
        return r

    def signed(self, v, w):
        """The signed w-bit value of v, for v in [-2^(w-1), 2^w) (a value
        in [0, 2^w), or one already in the signed range)."""
        lo, hi = self.bounds(v)
        h = 1 << (w - 1)
        if hi is not None and hi < h:
            return v
        if lo is not None and lo >= h:
            return v - (1 << w)
        r = If(v >= h, v - (1 << w), v)
        self.memo[r.get_id()] = ((-h, h - 1), r)
        return r

    def uf_div(self, name, a, b):
        """Division or remainder by a variable: an uninterpreted function
        (the same symbol in the Cmm and the model, so only congruence is
        used), with true facts about it: its value for the divisors 1 and
        -1, its sign, and bounds on its magnitude.  A proof holds for every
        function with these properties, the real one among them; a
        counterexample may not, so the caller confirms it."""
        f = Function(name, IntSort(), IntSort(), IntSort())
        lo, hi = self.bounds(a)
        big = None if lo is None or hi is None else max(abs(lo), abs(hi))
        if name in ("udiv", "urem"):
            q = self.fresh(0, hi)
        else:
            q = self.fresh(None if big is None else -big, big)
        self.defs.append(Implies(b != 0, q == f(a, b)))
        one = {"tdiv": a, "udiv": a, "trem": IntVal(0), "urem": IntVal(0)}[name]
        self.defs.append(Implies(b == 1, q == one))
        nz = b != 0
        if name == "tdiv":
            self.defs.append(Implies(b == -1, q == -a))
            self.defs.append(Implies(nz, If((a >= 0) == (b > 0), q >= 0, q <= 0)))
            self.defs.append(
                Implies(nz, And(q <= If(a >= 0, a, -a), q >= -If(a >= 0, a, -a)))
            )
        if name == "trem":
            self.defs.append(Implies(b == -1, q == 0))
            self.defs.append(Implies(nz, If(a >= 0, q >= 0, q <= 0)))
            self.defs.append(
                Implies(nz, And(q < If(b > 0, b, -b), q > -If(b > 0, b, -b)))
            )
        if name == "udiv":
            self.defs.append(Implies(nz, q <= a))
        if name == "urem":
            self.defs.append(Implies(nz, And(q < b, q <= a)))
        return q


def add_b(xs):
    return None if any(x is None for x in xs) else sum(xs)


def neg_b(x):
    return None if x is None else -x


def mul_b(b, c):
    """[lo, hi] * c for a constant c."""
    lo, hi = b
    if c == 0:
        return (0, 0)
    if lo is None or hi is None:
        return (None, None)
    return (lo * c, hi * c) if c > 0 else (hi * c, lo * c)


def const_of(v):
    """The integer value of a z3 Int term that is a numeral, or None."""
    v = simplify(v)
    return v.as_long() if is_int_value(v) else None


def low_mask_bits(c, bits):
    """k when c = 2^k - 1 (0 < k <= bits), else None."""
    c %= 1 << bits
    k = (c + 1).bit_length() - 1
    return k if c == (1 << k) - 1 and k > 0 else None


class IntModel(LinearDefs):
    """The model's value in linear integer arithmetic: an integer of a kind
    is its signed value; Div and Mod are SMT-LIB's bvsdiv/bvudiv/bvsrem/
    bvurem written as truncating integer division.  Raises NotLinear
    outside that fragment."""

    def __init__(self, params):
        super().__init__("m")
        self.ins, self.words, self.pre, self.vals = [], [], [], []
        self.raises = None
        for i, ty in enumerate(params):
            if ty in KIND_OF:
                k = KIND_OF[ty]
                w = width(k)
                x = Int(f"x{i}")
                self.ins.append((x, w))
                self.declare(x, -(1 << (w - 1)), (1 << (w - 1)) - 1)
                self.words.append(self.word(k, x))
                self.vals.append(("i", k, x))
            elif ty == "bool":
                b = Int(f"x{i}")
                self.ins.append((b, IMM))
                self.declare(b, 0, 1)
                self.words.append(If(b == 1, IntVal(3), IntVal(1)))
                self.vals.append(("b", b == 1))
            else:
                raise NotLinear(f"parameter of type {ty}")

    def u(self, v, w):
        return self.unsigned(v, w)

    def s(self, v, w):
        return self.signed(v, w)

    def word(self, kind, v):
        """The word as a signed integer (the integer encoding's words)."""
        if kind == "Tagged_immediate":
            return 2 * v + 1
        return v

    def ev(self, e, top=True):
        h = e[0]
        if h == "var":
            return self.vals[e[2]]
        if h == "int":
            return ("i", e[1], IntVal(e[2]))
        if h == "bool":
            return ("b", BoolVal(e[1]))
        if h == "arith":
            kind, op, checked = e[1], e[2], e[3]
            w = width(kind)
            a, b = self.int(e[4], kind), self.int(e[5], kind)
            ca, cb = const_of(a), const_of(b)
            if op in ("Add", "Sub"):
                return ("i", kind, self.wrap(a + b if op == "Add" else a - b, w, True))
            if op == "Mul":
                if ca is None and cb is None:
                    raise NotLinear("product of two variables")
                return ("i", kind, self.wrap(a * b, w, True))
            if op.startswith(("Div", "Mod")) and cb is None:
                if checked:
                    if not top or self.raises is not None:
                        raise SetupError("a checked division below the top")
                    self.raises = b == 0
                else:
                    self.pre.append(b != 0)
                if op == "Div Signed":
                    return ("i", kind, self.wrap(self.uf_div("tdiv", a, b), w, True))
                if op == "Mod Signed":
                    return ("i", kind, self.uf_div("trem", a, b))
                ua, ub = self.u(a, w), self.u(b, w)
                r = self.uf_div("udiv" if op == "Div Unsigned" else "urem", ua, ub)
                return ("i", kind, self.s(r, w))
            if op.startswith(("Div", "Mod")):
                if checked:
                    if not top or self.raises is not None:
                        raise SetupError("a checked division below the top")
                    self.raises = BoolVal(cb == 0)
                    if cb == 0:
                        return ("i", kind, IntVal(0))
                elif cb == 0:
                    raise SetupError("unchecked division by 0")
                if op == "Div Signed":
                    return ("i", kind, self.wrap(self.tdiv(a, cb), w, True))
                if op == "Mod Signed":
                    return ("i", kind, a - cb * self.tdiv(a, cb))
                ua, ub = self.u(a, w), cb % (1 << w)
                q = self.floordiv(ua, ub)
                r = q if op == "Div Unsigned" else ua - ub * q
                return ("i", kind, self.s(r, w))
            if op == "And":
                c, x = (ca, b) if ca is not None else (cb, a)
                if c is None:
                    raise NotLinear("and of two variables")
                k = low_mask_bits(c, w)
                if c % (1 << w) == (1 << w) - 1:
                    return ("i", kind, x)
                if k is not None:
                    return ("i", kind, self.s(self.mod(self.u(x, w), 1 << k), w))
                k = low_mask_bits(~c, w)
                if c % (1 << w) == 0:
                    return ("i", kind, IntVal(0))
                if k is not None:
                    return ("i", kind, x - self.mod(self.u(x, w), 1 << k))
                raise NotLinear(f"and with {c}")
            raise NotLinear(f"{op}")
        if h == "shift":
            # A.run_time_shift (masked, on a 64-bit register) for a known
            # count c: the low 6 bits of c are used; for a tagged x the
            # untagged result is the same as for a 63-bit x.
            kind, op = e[1], e[2]
            c = const_of(self.int(e[4], "Tagged_immediate"))
            if c is None:
                raise NotLinear("shift by a variable count")
            c, w, x = c % WORD, width(kind), self.int(e[3], kind)
            if op == "Lsl":
                return ("i", kind, self.wrap(x * (1 << c), w, True))
            if op == "Asr":
                return ("i", kind, self.floordiv(x, 1 << c))
            return ("i", kind, self.s(self.floordiv(self.u(x, w), 1 << c), w))
        if h == "neg":
            return ("i", e[1], self.wrap(-self.int(e[2], e[1]), width(e[1]), True))
        if h == "lnot":
            return ("i", e[1], -1 - self.int(e[2], e[1]))
        if h == "cmp":
            kind, op = e[1], e[2]
            a, b = self.int(e[3], kind), self.int(e[4], kind)
            if op.endswith("Unsigned"):
                a, b = self.u(a, width(kind)), self.u(b, width(kind))
            name = op.split()[0]
            return (
                "b",
                {
                    "Eq": a == b,
                    "Neq": a != b,
                    "Lt": a < b,
                    "Gt": a > b,
                    "Le": a <= b,
                    "Ge": a >= b,
                }[name],
            )
        if h == "cmp3":
            kind, sg = e[1], e[2]
            a, b = self.int(e[3], kind), self.int(e[4], kind)
            if sg == "Unsigned":
                a, b = self.u(a, width(kind)), self.u(b, width(kind))
            return (
                "i",
                "Tagged_immediate",
                If(a < b, IntVal(-1), If(a == b, IntVal(0), IntVal(1))),
            )
        if h == "physeq":
            a, b = self.imm(e[2]), self.imm(e[3])
            return ("b", a == b if e[1] == "Eq" else a != b)
        if h == "not":
            return ("b", Not(self.bool(e[1])))
        if h == "untag":
            return ("i", "Naked_immediate", self.int(e[1], "Tagged_immediate"))
        if h == "tag":
            return ("i", "Tagged_immediate", self.int(e[1], "Naked_immediate"))
        if h == "ite":
            c = self.bool(e[1])
            a, b = self.ev(e[2], False), self.ev(e[3], False)
            if a[0] != "i" or a[:2] != b[:2]:
                raise NotLinear("ite")
            return ("i", a[1], If(c, a[2], b[2]))
        raise NotLinear(h)

    int = BVModel.int
    bool = BVModel.bool

    def imm(self, e):
        v = self.ev(e, False)
        if v[0] == "b":
            return If(v[1], IntVal(1), IntVal(0))
        if v[0] == "i" and v[1] == "Tagged_immediate":
            return v[2]
        raise SetupError(f"{show(e)} is not an immediate")

    def spec(self, e):
        v = self.ev(e)
        word = If(v[1], IntVal(3), IntVal(1)) if v[0] == "b" else self.word(v[1], v[2])
        if self.raises is not None:
            return self.ins, self.words, self.pre, ("checked", self.raises, word)
        return self.ins, self.words, self.pre, ("val", word)


# ----------------------------------------------------- Cmm -> z3 terms

FLOAT_ARITH = {
    "+f": fpAdd,
    "-f": fpSub,
    "*f": fpMul,
    "/f": fpDiv,
    "+f32": fpAdd,
    "-f32": fpSub,
    "*f32": fpMul,
    "/f32": fpDiv,
}


def float_atoms():
    """-dcmm spelling of each float literal (%F, and %Fs for float32)."""
    table = {}
    for name in FLOATS:
        for wd, suf in (("Float64", ""), ("Float32", "s")):
            table[name + suf] = fp_const(name, wd)
    return table


FLOAT_ATOMS = float_atoms()


class BVTranslator(V.Translator):
    """validate_lowering.py's translator, plus float literals and float
    arithmetic (classic mode keeps (/f 0. 0.) for a NaN literal)."""

    def atom(self, a, env):
        if a in FLOAT_ATOMS:
            return FLOAT_ATOMS[a]
        if re.fullmatch(r"-?(\d+\.\d*(e[-+]?\d+)?|infinity|neg_infinity|nan)s?", a):
            raise NotTranslatable(f"float literal {a} is not one of FLOATS")
        return super().atom(a, env)

    def ev(self, e, env, g):
        if isinstance(e, list) and e and isinstance(e[0], str):
            h = V.strip_annot(e[0])
            if h in FLOAT_ARITH or h in ("~f", "~f32"):
                partial, other = self.args(e[1:], env, g)
                res = list(other)
                for gg, vs in partial:
                    if not all(is_fp(v) for v in vs):
                        raise NotTranslatable(f"{h} on operands that are not floats")
                    if h.startswith("~"):
                        res.append((gg, "val", fpNeg(vs[0])))
                    else:
                        res.append((gg, "val", FLOAT_ARITH[h](RNE(), vs[0], vs[1])))
                return self.merge(res)
        return super().ev(e, env, g)


class IntTranslator(V.Translator, LinearDefs):
    """The Cmm words as integers: a word is represented by any integer
    congruent to it modulo 2^64, and brought to [-2^63, 2^63) or [0, 2^64)
    only where an operator depends on more than its residue (a right
    shift, a division, a comparison, a condition, the result); the
    intervals of LinearDefs make that free when the integer is already in
    range.  Each operator has its exact meaning in linear integer
    arithmetic, with fresh variables for roundings.  Raises NotLinear on an
    operator outside that fragment."""

    def __init__(self, bounds_of):
        V.Translator.__init__(self)
        LinearDefs.__init__(self, "c")
        self.vb.update(bounds_of)

    def atom(self, a, env):
        if re.fullmatch(r"-?\d+", a):
            return IntVal(int(a))
        if a in env:
            return env[a]
        if a in FLOAT_ATOMS:
            raise NotLinear("float literal")
        raise NotTranslatable(f"atom {a!r}")

    def as_int(self, v, what):
        if not is_int(v):
            raise NotLinear(f"{what}: operand is not an integer word")
        return self.sv(v) if what in ("if condition", "csel") else v

    def ev(self, e, env, g):
        if isinstance(e, list) and e and isinstance(e[0], str):
            h = V.strip_annot(e[0])
            if (
                h in FLOAT_ARITH
                or h in ("~f", "~f32")
                or re.fullmatch(V.FLOAT_CMP_OP, h)
            ):
                raise NotLinear(f"float operation {h}")
        return super().ev(e, env, g)

    def sv(self, a):
        return self.signed(self.wrap(a, WORD, True), WORD)

    def uv(self, a):
        return self.wrap(a, WORD, False)

    def op(self, h, vs, exprs, g):
        if len(vs) == 1 and h == "not":
            return -1 - self.as_int(vs[0], h)
        if len(vs) != 2:
            raise NotTranslatable(f"Cmm operation '{h}' with {len(vs)} operands")
        a, b = self.as_int(vs[0], h), self.as_int(vs[1], h)
        ca, cb = const_of(a), const_of(b)
        if h == "+":
            return a + b
        if h == "-":
            return a - b
        if h in ("*", "*h", "*hu"):
            if ca is None and cb is None:
                raise NotLinear(f"'{h}' of two variables")
            if h == "*":
                return a * b
            x, c = (b, ca) if ca is not None else (a, cb)
            if h == "*hu":
                return self.floordiv(self.uv(x) * (c % W), W)
            return self.floordiv(self.sv(x) * signed(c % W, WORD), W)
        if h in ("<<", ">>u", ">>s"):
            if cb is None:
                raise NotLinear(f"'{h}' by a variable count")
            n = cb & 63
            if h == "<<":
                return a * (1 << n)
            if h == ">>u":
                return self.floordiv(self.uv(a), 1 << n)
            return self.floordiv(self.sv(a), 1 << n)
        if h in ("and", "or", "xor"):
            if ca is not None and cb is not None:
                x, y = ca % W, cb % W
                return IntVal({"and": x & y, "or": x | y, "xor": x ^ y}[h])
            c, x = (ca, b) if ca is not None else (cb, a)
            if c is None:
                raise NotLinear(f"'{h}' of two variables")
            c %= W
            if c == 0:
                return {"and": IntVal(0), "or": x, "xor": x}[h]
            if c == W - 1:
                return {"and": x, "or": IntVal(-1), "xor": -1 - x}[h]
            k = low_mask_bits(c, WORD)
            if k is not None:
                low = self.mod(x, 1 << k)
                return {"and": low, "or": x - low + c, "xor": x - low + (c - low)}[h]
            k = low_mask_bits(W - 1 - c, WORD)
            if k is not None and h == "and":
                return x - self.mod(x, 1 << k)
            raise NotLinear(f"'{h}' with {c}")
        if h in ("/", "mod"):
            sa, sb = self.sv(a), (
                IntVal(signed(cb % W, WORD)) if cb is not None else self.sv(b)
            )
            self.obligations.append(
                (
                    g,
                    And(sb != 0, Not(And(sa == -(1 << 63), sb == -1))),
                    f"'{h}' does not trap",
                )
            )
            if cb is None:
                return self.uf_div("tdiv" if h == "/" else "trem", sa, sb)
            d = signed(cb % W, WORD)
            if d == 0:
                return IntVal(0)
            q = self.tdiv(sa, d)
            return q if h == "/" else sa - d * q
        if h in ("/u", "modu"):
            ua = self.uv(a)
            ub = self.uv(b) if cb is None else IntVal(cb % W)
            self.obligations.append((g, ub != 0, f"'{h}' does not trap"))
            if cb is None:
                return self.uf_div("udiv" if h == "/u" else "urem", ua, ub)
            d = cb % W
            if d == 0:
                return IntVal(0)
            q = self.floordiv(ua, d)
            return q if h == "/u" else ua - d * q
        if h in V.INT_CMP:
            if h in ("==", "!="):
                a, b = self.sv(a), self.sv(b)
            elif h.endswith("s"):
                a, b = self.sv(a), self.sv(b)
            else:
                a, b = self.uv(a), self.uv(b)
            r = {"==": a == b, "!=": a != b}.get(h)
            if r is None:
                r = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[h.rstrip("su")]
            return If(r, IntVal(1), IntVal(0))
        raise NotLinear(f"Cmm operation '{h}'")


def translate(text, cls, model=None):
    """-> (parameter terms, outcomes, obligations, definitions) of the Cmm
    function in [text].  With IntTranslator the parameters are the model's
    words (signed integers) themselves."""
    funs = V.cmm_functions("\n" + text)
    if len(funs) != 1:
        raise NotTranslatable("cannot read the Cmm function")
    ((params, ret, body),) = funs.values()
    tr = cls(model.vb) if cls is IntTranslator else cls()
    env, terms = {}, []
    if cls is IntTranslator and len(params) != len(model.words):
        raise NotTranslatable(
            f"{len(params)} Cmm parameters for {len(model.words)} arguments"
        )
    for i, (name, ty) in enumerate(params):
        if cls is IntTranslator:
            if ty != "int":
                raise NotLinear(f"parameter of machtype {ty}")
            v = model.words[i]
        elif ty == "int":
            v = BitVec(f"w{i}", WORD)
        elif ty in V.FLOAT_SORTS:
            v = FP(f"w{i}", V.FLOAT_SORTS[ty])
        else:
            raise NotTranslatable(f"parameter of machtype {ty}")
        env[name] = v
        terms.append(v)
    outs = tr.seq(body, env, BoolVal(True))
    outs = [(g, "val" if t == ("exit", "*return*") else t, p) for g, t, p in outs]
    if cls is IntTranslator:
        outs = [(g, t, tr.sv(p) if t == "val" else p) for g, t, p in outs]
    return terms, V.Translator.merge(outs), tr.obligations, getattr(tr, "defs", [])


# -------------------------------------------------------------- proving


def restart_schedule(total):
    """Time limits (ms) of successive attempts, adding up to total."""
    steps, used = [], 0
    for limit in (5000, 20000):
        if used + limit < total:
            steps.append(limit)
            used += limit
    return steps + [total - used]


def subst(t, sub):
    return substitute(t, *sub) if sub else t


def solve(text, expr, params, encoding, timeout, fix=None, points=None):
    """-> (verdict, detail, counterexample).  verdict: proved, differs,
    not-translatable, unknown, not-linear.  [fix]: the inputs (unsigned
    bits), to check a single point.  [points] (bit-vectors only): instead of
    solving, evaluate the claim at each of these inputs; verdict 'holds' or
    'fails' (detail: the number of points evaluated, or the failing one)."""
    try:
        if encoding == "bv":
            terms, outs, obligations, defs = translate(text, BVTranslator)
            model = BVModel(params)
            ins, words, pre, expected = model.spec(expr)
            if len(terms) != len(words):
                return (
                    "not-translatable",
                    f"{len(terms)} Cmm parameters for {len(words)} arguments",
                    None,
                )
            sub = list(zip(terms, words))
        else:
            model = IntModel(params)
            ins, words, pre, expected = model.spec(expr)
            terms, outs, obligations, defs = translate(text, IntTranslator, model)
            defs = defs + model.defs
            sub = []
    except NotLinear as e:
        return "not-linear", str(e), None
    except NotTranslatable as e:
        return "not-translatable", str(e), None
    val = [(g, p) for g, t, p in outs if t == "val"]
    raises = {t[1]: g for g, t, p in outs if isinstance(t, tuple) and t[0] == "raise"}
    others = [
        t
        for g, t, p in outs
        if t not in ("val", "invalid")
        and not (isinstance(t, tuple) and t[0] == "raise")
    ]
    # Cmm's (invalid ...) is undefined behaviour: it must be unreachable
    # (e.g. the division by a known 0 that follows the divisor check at
    # -Oclassic), so its guard is an obligation like a trap.
    obligations = obligations + [
        (g, BoolVal(False), "'invalid' is not reached")
        for g, t, p in outs
        if t == "invalid"
    ]
    if others:
        return "not-translatable", f"outcomes {others} at the top of the function", None
    zero = IntVal(0) if encoding == "int" else BitVecVal(0, WORD)
    vg, vv = val[0] if val else (BoolVal(False), zero)
    if encoding == "bv" and (not is_bv(vv) or vv.size() != WORD):
        return "not-translatable", "result is not an int word", None
    if encoding == "int" and not is_int(vv):
        return "not-linear", "result is not an integer word", None
    if expected[0] == "val":
        claim = And(vg, vv == expected[1])
    else:
        _, iszero, r = expected
        dz = raises.get("caml_exn_Division_by_zero", BoolVal(False))
        claim = If(iszero, dz, And(vg, vv == r))
    obl = (
        And([Implies(g, c) for g, c, _ in obligations])
        if obligations
        else BoolVal(True)
    )
    if points is not None:
        goal, pre_all, n = (
            subst(And(claim, obl), sub),
            And(pre) if pre else BoolVal(True),
            0,
        )
        for pt in points:
            at = [
                (v, BitVecVal(x % (1 << v.size()), v.size())) for v, x in zip(ins, pt)
            ]
            if not is_true(simplify(substitute(pre_all, *at))):
                continue
            r = simplify(substitute(goal, *at))
            if not is_true(r):
                return (
                    ("fails" if is_false(r) else "unknown"),
                    f"at inputs {list(pt)}",
                    None,
                )
            n += 1
        return "holds", str(n), None
    s = Solver()
    s.add(*pre)
    s.add(*[subst(d, sub) for d in defs])
    if fix is not None:
        for v, bits in zip(ins, fix):
            s.add(v == bits if encoding == "bv" else v[0] == signed(bits, v[1]))
    s.add(Not(subst(And(claim, obl), sub)))
    # Linear integer queries have heavy-tailed solving times that depend on
    # z3's term order (a query that takes 0.3 s alone took over 10 s in a
    # worker that had solved others), so they restart with a new random
    # seed and a longer limit; the limits add up to [timeout].
    steps = [timeout] if encoding == "bv" else restart_schedule(timeout)
    for seed, limit in enumerate(steps):
        s.set("timeout", limit)
        s.set("random_seed", seed)
        r = s.check()
        if r != unknown:
            break
    if r == unsat:
        return "proved", "", None
    if r != sat:
        return "unknown", f"z3 ({encoding}): {s.reason_unknown()}", None
    m = s.model()

    def num(t):
        return m.eval(t, model_completion=True).as_long()

    if encoding == "bv":
        inputs = [num(v) for v in ins]
        sizes = [v.size() for v in ins]
    else:
        inputs = [num(v) % (1 << w) for v, w in ins]
        sizes = [w for _, w in ins]
    cmm_ok = is_true(m.eval(subst(vg, sub), model_completion=True))
    cex = {
        "inputs": inputs,
        "sizes": sizes,
        "cmm": num(subst(vv, sub)) % W if cmm_ok else None,
        "raised": [
            k
            for k, g in raises.items()
            if is_true(m.eval(subst(g, sub), model_completion=True))
        ],
        "traps": [
            d
            for g, c, d in obligations
            if not is_true(m.eval(subst(Implies(g, c), sub), model_completion=True))
        ],
        "expected": num(expected[-1]) % W,
        "expected_raise": expected[0] == "checked"
        and is_true(m.eval(expected[1], model_completion=True)),
    }
    return "differs", f"({encoding})", cex


MULTIPLICATIVE = re.compile(r"\((\*|\*h|\*hu|/|mod|/u|modu)[\s{]")


def prove_task(task):
    """Worker: prove one (instance, Cmm) query; cross-check the encodings.
    Linear integer arithmetic goes first when the Cmm multiplies or
    divides (bit-vector multiplication and division are slow in z3), and
    bit-vectors otherwise or when the query is outside the linear
    fragment.  An integer counterexample is only reported once the
    bit-vector encoding, with the inputs fixed to it, agrees."""
    key, expr, params, text = task
    t0 = time.perf_counter()
    first = "int" if MULTIPLICATIVE.search(text) else "bv"
    v, d, cex = solve(
        text, expr, params, first, INT_TIMEOUT_MS if first == "int" else BV_TIMEOUT_MS
    )
    method = first
    if v == "not-linear":
        method = "bv"
        v, d, cex = solve(text, expr, params, "bv", BV_TIMEOUT_MS)
    if v == "differs" and method == "int":
        v2, d2, cex2 = solve(text, expr, params, "bv", BV_TIMEOUT_MS, fix=cex["inputs"])
        if v2 == "differs":
            cex, d = cex2, "(int, confirmed by bv)"
        else:
            v, d, cex = (
                "unknown",
                f"integer counterexample {cex['inputs']} not confirmed by bit-vectors ({v2})",
                None,
            )
    cross = "n/a"
    if v == "proved" and method == "int":
        v2, d2, _ = solve(
            text, expr, params, "bv", BV_TIMEOUT_MS, points=sample_points(params, key)
        )
        cross = {
            "holds": "bv holds at points",
            "fails": f"DISAGREE (bv fails {d2})",
        }.get(v2, "unknown")
    elif v in ("proved", "differs") and method == "bv":
        v2, _, _ = solve(text, expr, params, "int", CROSS_TIMEOUT_MS)
        if v2 in ("proved", "differs"):
            cross = "int agrees" if v2 == v else f"DISAGREE (int says {v2})"
        else:
            cross = "n/a" if v2 in ("not-linear", "not-translatable") else "unknown"
    elif v == "differs":
        cross = "bv confirms"
    return key, v, method, d, cex, cross, time.perf_counter() - t0


def sample_points(params, key):
    """Inputs (as integers, reduced modulo each width) at which an integer
    proof is cross-checked with the bit-vector encoding: the boundary values
    of each parameter, their pairs for two parameters, and seeded random
    values (the seed is the query, so the points are reproducible)."""
    rng = random.Random(zlib.crc32(repr(key).encode()))
    doms = []
    for ty in params:
        if ty == "bool":
            doms.append(([0, 1], lambda: rng.randrange(2)))
            continue
        w = width(KIND_OF[ty])
        lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
        doms.append(
            (
                [0, 1, -1, 2, -2, lo, lo + 1, hi, hi - 1],
                lambda w=w: rng.randrange(1 << w),
            )
        )
    pts = [tuple(d[0][i % len(d[0])] for d in doms) for i in range(9)]
    if len(doms) == 2:
        pts += [(a, b) for a in doms[0][0][:6] for b in doms[1][0][:6]]
    pts += [tuple(d[1]() for d in doms) for _ in range(23 if len(doms) == 1 else 40)]
    return pts


# ------------------------------------------------------------- replay

ARG = {
    "int": "({})",
    "int#": "(int_u_of_int ({}))",
    "int8#": "(int8_u_of_int ({}))",
    "int16#": "(int16_u_of_int ({}))",
    "int32_u": "(unbox_int32 ({}l))",
    "int64_u": "(unbox_int64 ({}L))",
    "nativeint_u": "(unbox_nativeint ({}n))",
}


def arg_literal(ty, bits, size):
    if ty == "float#":
        return f"(unbox_float (Int64.float_of_bits {signed(bits, 64)}L))"
    if ty == "float32_u":
        return f"(unbox_float32 (Stdlib_stable.Float32.of_bits {signed(bits, 32)}l))"
    if ty == "bool":
        return "true" if bits else "false"
    return ARG[ty].format(signed(bits, size))


def replay(failures, flags, ocamlopt, harness_ocamlopt, ocamlc, work):
    """failures: [(inst, cex)] -> {iid: {"native": str, "bytecode": str}}."""
    d = tempfile.mkdtemp(prefix="replay-", dir=work)
    insts = [i for i, _ in failures]
    with open(os.path.join(d, "vi_replay.ml"), "w") as f:
        f.write(Source().module(insts))
    lines = [V.HARNESS_PRELUDE, "let cases = [|"]
    for inst, cex in failures:
        args = " ".join(
            arg_literal(t, b, s)
            for t, b, s in zip(inst.params, cex["inputs"], cex["sizes"])
        )
        show_ = V.SHOW[inst.res][0].format(f"Vi_replay.{inst.fname} {args}")
        lines.append(f"  (fun () -> show_exn (fun () -> {show_}));")
    lines += ["|]", "let () = cases.(int_of_string Sys.argv.(1)) ()"]
    with open(os.path.join(d, "replay.ml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    V.run([ocamlopt] + flags + ["-c", "vi_replay.ml"], d, "compiling the replay units")
    hd = os.path.join(d, "harness")
    os.mkdir(hd)
    shutil.copy(os.path.join(d, "vi_replay.cmi"), hd)
    shutil.copy(os.path.join(d, "replay.ml"), hd)
    V.run(
        [harness_ocamlopt, "-w", "-58", "-I", "+stdlib_stable", "-c", "replay.ml"],
        hd,
        "compiling the harness",
    )
    V.run(
        [
            harness_ocamlopt,
            "-I",
            "+stdlib_stable",
            "stdlib_stable.cmxa",
            "-o",
            "replay.exe",
            "vi_replay.cmx",
        ]
        + [os.path.join(hd, "replay.cmx")],
        d,
        "linking the replay",
    )
    ref = None
    if os.path.realpath(harness_ocamlopt) != os.path.realpath(ocamlopt):
        # The same program with the instance compiled by the harness
        # compiler: the reference when the checked compiler is a variant.
        rd = os.path.join(d, "reference")
        os.mkdir(rd)
        shutil.copy(os.path.join(d, "vi_replay.ml"), rd)
        V.run(
            [harness_ocamlopt] + flags + ["-c", "vi_replay.ml"],
            rd,
            "compiling the reference",
        )
        V.run(
            [
                harness_ocamlopt,
                "-I",
                "+stdlib_stable",
                "stdlib_stable.cmxa",
                "-o",
                "replay.exe",
                "vi_replay.cmx",
                os.path.join(hd, "replay.cmx"),
            ],
            rd,
            "linking the reference",
        )
        ref = [os.path.join(rd, "replay.exe")]
    byte = None
    if ocamlc:
        bd = os.path.join(d, "byte")
        os.mkdir(bd)
        for fn in ("vi_replay.ml", "replay.ml"):
            shutil.copy(os.path.join(d, fn), bd)
        V.run(
            [
                ocamlc,
                "-I",
                "+stdlib_stable",
                "stdlib_stable.cma",
                "-o",
                "replay.byte",
                "vi_replay.ml",
                "replay.ml",
            ],
            bd,
            "compiling the bytecode replay",
        )
        byte = [
            os.path.join(os.path.dirname(ocamlc), "ocamlrun"),
            os.path.join(bd, "replay.byte"),
        ]

    def one(cmd, i):
        p = subprocess.run(cmd + [str(i)], cwd=d, capture_output=True, text=True)
        if p.returncode < 0:
            return f"nothing (killed by signal {-p.returncode})"
        if p.returncode != 0:
            return f"nothing (exit {p.returncode}: {p.stderr.strip()[:80]})"
        return p.stdout.strip()

    out = {}
    for i, (inst, _) in enumerate(failures):
        out[inst.iid] = {"native": one([os.path.join(d, "replay.exe")], i)}
        if byte:
            out[inst.iid]["bytecode"] = one(byte, i)
        if ref:
            out[inst.iid]["reference"] = one(ref, i)
    return out


def describe(inst, cex):
    def arg(t, b, s):
        return f"0x{b:0{s // 4}x}" if t in WIDTH_OF_FTY else str(signed(b, s))

    xs = ", ".join(
        f"{'xyz'[i]}={arg(t, b, s)}"
        for i, (t, b, s) in enumerate(zip(inst.params, cex["inputs"], cex["sizes"]))
    )
    how = V.SHOW.get(inst.res, (None, "word"))[1]

    def out(word, raised):
        if raised:
            return "raise " + raised
        if word is None:
            return "no value"
        return f"{V.read_word(word, how)} (word 0x{word:016x})"

    exp = out(cex["expected"], "Division_by_zero" if cex["expected_raise"] else None)
    raised = cex["raised"]
    cmm = out(
        cex["cmm"],
        (
            (
                "Division_by_zero"
                if "caml_exn_Division_by_zero" in raised
                else ", ".join(raised)
            )
            if raised
            else None
        ),
    )
    if cex["traps"]:
        cmm = "traps (fails: " + ", ".join(cex["traps"]) + ")"
    return f"{xs}: model {exp}, Cmm {cmm}"


# --------------------------------------------------------------- main


def alpha(text):
    """The Cmm function text with its name removed and its variables
    renamed in order of appearance (the proof cache key)."""
    body = text.split("\n", 1)[1] if "\n" in text else text
    header = text.split("\n", 1)[0]
    params = header[header.find("(", header.find("caml")) :]
    names = {}

    def rn(m):
        return names.setdefault(m.group(0), f"v{len(names)}")

    text = re.sub(r"\{[^{}]*\.ml:[^{}]*\}", "", params + "\n" + body)  # debuginfo
    return re.sub(r"[A-Za-z_*][\w*']*/\d+", rn, text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ocamlopt", required=True, help="the compiler whose Cmm is checked"
    )
    ap.add_argument(
        "--harness-ocamlopt",
        help="compiler for the replay harness (default: --ocamlopt)",
    )
    ap.add_argument(
        "--ocamlc",
        help="bytecode compiler for replays (default: ocamlc next to --ocamlopt)",
    )
    ap.add_argument(
        "--opt",
        default="-O3,default,-Oclassic",
        help="comma-separated optimisation levels",
    )
    ap.add_argument("--simplify-dir", default=X.SIMPLIFY_DIR)
    ap.add_argument("--only", help="regexp: check only the instances whose id matches")
    ap.add_argument(
        "--family", help="comma-separated families to check (Rule,Const,Fusion,Equal)"
    )
    ap.add_argument(
        "--jobs", type=int, default=4, help="parallel compilations and z3 processes"
    )
    ap.add_argument(
        "--keep", help="directory for the generated files (default: a temporary one)"
    )
    ap.add_argument("--list", action="store_true", help="print the instances and exit")
    ap.add_argument(
        "--progress", action="store_true", help="progress and slowest queries on stderr"
    )
    args = ap.parse_args()
    t0 = time.perf_counter()
    if not args.ocamlc:
        guess = os.path.join(os.path.dirname(os.path.abspath(args.ocamlopt)), "ocamlc")
        args.ocamlc = guess if os.path.exists(guess) else None
    for name in ("ocamlopt", "harness_ocamlopt", "ocamlc"):
        path = getattr(args, name)
        if path:
            setattr(
                args,
                name,
                os.path.abspath(path) if os.sep in path else shutil.which(path) or path,
            )
    work = (
        os.path.abspath(args.keep)
        if args.keep
        else tempfile.mkdtemp(prefix="validate-instances-")
    )
    os.makedirs(work, exist_ok=True)
    levels = [l.strip() for l in args.opt.split(",")]
    try:
        cfg = V.run([args.ocamlopt, "-config"], work, "ocamlopt -config")
        arch = re.search(r"^architecture: (\S+)", cfg, re.M).group(1)
        if arch != "amd64" or "flambda2: true" not in cfg:
            raise SetupError(f"needs an amd64 flambda2 compiler (architecture {arch})")
        rules = V.all_rules(args.simplify_dir)
        X.check_ids(rules)
        insts, rule_excl, const_excl = all_instances(rules)
        if args.family:
            fams = set(args.family.split(","))
            insts = [i for i in insts if i.family in fams]
        if args.only:
            insts = [i for i in insts if re.search(args.only, i.iid)]
        if args.list:
            for i in insts:
                print(f"{i.fname}  {i.family}  {i.iid}  {show(i.expr)}")
            if not args.keep:
                shutil.rmtree(work, ignore_errors=True)
            return 0
        # compile every chunk at every level
        jobs = []
        chunks = [insts[i : i + CHUNK] for i in range(0, len(insts), CHUNK)]
        for lv in levels:
            d = os.path.join(work, "level" + (lv if lv != "default" else "-default"))
            os.makedirs(d, exist_ok=True)
            flags = [] if lv == "default" else [lv]
            for ci, chunk in enumerate(chunks):
                jobs.append(
                    (
                        lv,
                        ci,
                        (args.ocamlopt, flags, d, f"vi_{ci}", Source().module(chunk)),
                    )
                )
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            done = list(ex.map(lambda j: compile_chunk(j[2]), jobs))
        dumps, failed = {}, {}
        for (lv, ci, _), (dump, err) in zip(jobs, done):
            if err:
                failed[(lv, ci)] = err
                continue
            with open(dump) as f:
                dumps[(lv, ci)] = split_dumps(f.read(), f"Vi_{ci}")
        # A chunk the compiler fails on is compiled again one instance at a
        # time: a compiler crash is reported against the instances that cause
        # it (compile-error) and the others are still checked.  If the module
        # without instances fails too, the setup is broken.
        retry, tried = [], set()
        for lv, ci, (cc, flags, d, name, _) in jobs:
            if (lv, ci) in failed and lv not in tried:
                tried.add(lv)
                empty = (cc, flags, d, "vi_empty", Source().module([]))
                if compile_chunk(empty)[1]:
                    raise SetupError(failed[(lv, ci)])
            if (lv, ci) in failed:
                dumps[(lv, ci)] = ({}, {}, {})
                for k, inst in enumerate(chunks[ci]):
                    src = Source().module([inst])
                    retry.append((lv, ci, inst, (cc, flags, d, f"{name}_{k}", src)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            redone = list(ex.map(lambda j: compile_chunk(j[3]), retry))
        crashed = {}  # (fname, level) -> the compiler's message
        for (lv, ci, inst, job), (dump, err) in zip(retry, redone):
            if err:
                with open(dump) as f:
                    crashed[(inst.fname, lv)] = compiler_message(f.read())
                continue
            with open(dump) as f:
                parts = split_dumps(f.read(), job[3].capitalize())
            for into, part in zip(dumps[(lv, ci)], parts):
                into.update(part)
    except (SetupError, X.Unrecognised) as e:
        print(f"setup error: {e}")
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        return 2
    t_compile = time.perf_counter() - t0
    # the queries, deduplicated on (instance, alpha-renamed Cmm)
    per = {}  # (iid, level) -> key or (verdict, detail)
    rewritten = {}
    tasks = {}
    for ci, chunk in enumerate(chunks):
        for inst in chunk:
            for lv in levels:
                cmm, fl, bad = dumps[(lv, ci)]
                f = inst.fname
                if lv in inst.skip:
                    per[(inst.iid, lv)] = ("excluded", inst.skip[lv])
                    continue
                if (f, lv) in crashed:
                    per[(inst.iid, lv)] = ("compile-error", crashed[(f, lv)])
                    continue
                if f in bad or f not in cmm or f not in fl:
                    why = bad.get(f) or (
                        "no Cmm function" if f not in cmm else "no -dflambda code"
                    )
                    per[(inst.iid, lv)] = ("not-translatable", why)
                    continue
                rewritten[(inst.iid, lv)] = fl[f].count(inst.top) == 0
                key = (repr(inst.expr), tuple(inst.params), alpha(cmm[f]))
                tasks.setdefault(key, (key, inst.expr, inst.params, cmm[f]))
                per[(inst.iid, lv)] = key
    t1 = time.perf_counter()
    results = {}
    ctx = multiprocessing.get_context("spawn")
    times = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=ctx
    ) as ex:
        n, step = 0, max(1, len(tasks) // 20)
        for key, v, method, d, cex, cross, dt in ex.map(
            prove_task, tasks.values(), chunksize=8
        ):
            results[key] = (v, method, d, cex, cross)
            times.append((dt, key))
            n += 1
            if args.progress and n % step == 0:
                print(
                    f"# {n}/{len(tasks)} queries, {time.perf_counter() - t1:.0f} s",
                    file=sys.stderr,
                    flush=True,
                )
    t_prove = time.perf_counter() - t1
    if args.progress:
        for dt, key in sorted(times, reverse=True)[:5]:
            print(f"# slowest: {dt:.1f} s {key[0]} {key[1]}", file=sys.stderr)
    verdict = {}
    for k, p in per.items():
        if isinstance(p, tuple) and len(p) == 2:
            verdict[k] = (p[0], None, p[1], None, "n/a")
        else:
            verdict[k] = results[p]
    # replay every counterexample
    replays = {}
    harness = args.harness_ocamlopt or args.ocamlopt
    by_iid = {i.iid: i for i in insts}
    for lv in levels:
        fails = [
            (by_iid[iid], r[3])
            for (iid, l), r in sorted(verdict.items())
            if l == lv and r[0] == "differs"
        ]
        if not fails:
            continue
        try:
            res = replay(
                fails,
                [] if lv == "default" else [lv],
                args.ocamlopt,
                harness,
                args.ocamlc,
                work,
            )
        except SetupError as e:
            print(f"# replay at {lv} failed: {e}")
            continue
        for iid, r in res.items():
            replays[(iid, lv)] = r
    report(
        insts, levels, verdict, rewritten, replays, rule_excl, const_excl, len(tasks)
    )
    elapsed = time.perf_counter() - t0
    print(
        f"z3 {get_version_string()}, {elapsed:.1f} s (compile {t_compile:.1f} s, prove {t_prove:.1f} s,"
        f" {len(tasks)} queries, {args.jobs} jobs), work dir {work}",
        file=sys.stderr,
    )
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    bad = any(
        r[0] not in ("proved", "excluded") or r[4].startswith("DISAGREE")
        for r in verdict.values()
    )
    return 1 if bad else 0


def report(insts, levels, verdict, rewritten, replays, rule_excl, const_excl, nqueries):
    lv_s = ", ".join(levels)
    print(
        f"# Cmm of rule instances, constant operands, fused pairs and equal operands against the model; amd64; levels {lv_s}"
    )
    print(
        "# Rule lines: verdict per level, then per level R if Simplify rewrote the instance (its primitive is gone"
    )
    print(
        "# from -dflambda) or - if the primitive reached To_cmm; the rule id; the instance."
    )
    print(
        "# Other lines: proofs at all levels / (instances x levels), and how many (instance, level) Simplify rewrote."
    )
    totals = {}
    method_n = {}
    cross_n = {}
    for (iid, lv), r in verdict.items():
        totals[r[0]] = totals.get(r[0], 0) + 1
        if r[1]:
            method_n[r[1]] = method_n.get(r[1], 0) + 1
        cross_n[r[4]] = cross_n.get(r[4], 0) + 1

    def details(inst):
        out = []
        for lv in levels:
            v, method, d, cex, cross = verdict[(inst.iid, lv)]
            if v == "excluded":
                out.append(f"    {lv}: excluded: {d}")
            elif v != "proved" or cross.startswith("DISAGREE"):
                line = f"    {lv}: {v}"
                if d:
                    line += f" {d}"
                if cex:
                    line += f": {describe(inst, cex)}"
                    rp = replays.get((inst.iid, lv))
                    if rp:
                        line += f"; native prints {rp.get('native', '?')}"
                        if "bytecode" in rp:
                            line += f", bytecode prints {rp['bytecode']}"
                        else:
                            line += ", no bytecode replay (no ocamlc: --ocamlc)"
                        if "reference" in rp:
                            line += f", native with the harness compiler prints {rp['reference']}"
                if cross.startswith("DISAGREE"):
                    line += f"; encodings {cross}"
                out.append(line)
        return out

    fams = ["Rule", "Const", "Fusion", "Equal"]
    for fam in fams:
        these = [i for i in insts if i.family == fam]
        if not these:
            continue
        print(f"## {fam}")
        if fam == "Rule":
            for inst in sorted(these, key=lambda i: i.iid):
                vs = " ".join(f"{verdict[(inst.iid, lv)][0]:8}" for lv in levels)
                rw = " ".join(
                    "R" if rewritten.get((inst.iid, lv)) else "-" for lv in levels
                )
                print(f"{vs}  {rw}  {inst.iid}  {show(inst.expr)}")
                for d in details(inst):
                    print(d)
            for rid, why in rule_excl:
                print(f"excluded  {rid}  {why}")
            continue
        groups = {}
        for inst in these:
            groups.setdefault(inst.group, []).append(inst)
        for g in sorted(groups):
            gi = groups[g]
            skipped = {
                verdict[(i.iid, lv)][2]
                for i in gi
                for lv in levels
                if verdict[(i.iid, lv)][0] == "excluded"
            }
            nx = sum(verdict[(i.iid, lv)][0] == "excluded" for i in gi for lv in levels)
            n = len(gi) * len(levels) - nx
            ok = sum(verdict[(i.iid, lv)][0] == "proved" for i in gi for lv in levels)
            rw = sum(bool(rewritten.get((i.iid, lv))) for i in gi for lv in levels)
            ex = [c for grp, c, _ in const_excl if grp == g]
            extra = (
                f"; constant {', '.join(map(str, ex))} excluded (unchecked division by 0)"
                if ex
                else ""
            )
            if nx:
                extra += (
                    f"; {nx} (instance, level) excluded: {'; '.join(sorted(skipped))}"
                )
            print(
                f"{'proved' if ok == n else 'FAILED':6} {ok}/{n}  {g}: {len(gi)} instances; {rw} rewritten{extra}"
            )
            for inst in gi:
                ds = [d for d in details(inst) if ": excluded: " not in d]
                if ds:
                    print(f"  {inst.iid}: {show(inst.expr)}")
                    for d in ds:
                        print(d)
    n_inst = len(insts)
    print(
        f"# {n_inst} instances x {len(levels)} levels: "
        + ", ".join(f"{k} {v}" for k, v in sorted(totals.items()))
    )
    for fam in fams:
        these = [i for i in insts if i.family == fam]
        if not these:
            continue
        rw = sum(bool(rewritten.get((i.iid, lv))) for i in these for lv in levels)
        ok = sum(verdict[(i.iid, lv)][0] == "proved" for i in these for lv in levels)
        nx = sum(verdict[(i.iid, lv)][0] == "excluded" for i in these for lv in levels)
        n = len(these) * len(levels) - nx
        by = {}
        for i in these:
            for lv in levels:
                by[verdict[(i.iid, lv)][0]] = by.get(verdict[(i.iid, lv)][0], 0) + 1
        rest = ", ".join(
            f"{k} {by.get(k, 0)}"
            for k in ("differs", "not-translatable", "unknown", "compile-error")
            if k != "compile-error" or k in by
        )
        print(
            f"# {fam}: {len(these)} instances, {ok}/{n} (instance, level) proved, {rest}, {nx} excluded,"
            f" {rw} rewritten by Simplify"
        )
    print(
        f"# excluded: {len(rule_excl)} rules, {len(const_excl)} constant instances (reasons above)"
    )
    print(
        "# encodings per (instance, level): "
        + ", ".join(f"{k} {v}" for k, v in sorted(method_n.items()))
    )
    nd = sum(v for k, v in cross_n.items() if k.startswith("DISAGREE"))
    print(f"# encodings disagree on {nd} (instance, level)")
    # The symbolic cross-check has a short time limit, so these counts can
    # depend on the machine: stderr, not the compared output.
    print(
        "# cross-checks per (instance, level): "
        + ", ".join(f"{k} {v}" for k, v in sorted(cross_n.items())),
        file=sys.stderr,
    )


if __name__ == "__main__":
    sys.exit(main())
