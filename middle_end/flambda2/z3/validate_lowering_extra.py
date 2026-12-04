#!/usr/bin/env python3
"""Check the Cmm lowering of the scalar primitives that validate_lowering.py
does not cover, against a z3 model of each: byte swaps, succ/pred,
conversions between every pair of integer and float widths, float
arithmetic, float three-way compare, the 64-bit reinterpretations, and the
scalar [@@builtin] externals that Cmm_builtins turns into Cmm operations
(clz, ctz, popcnt, mulh, same-width shifts, float/int64 conversions,
float32 bits).

It reuses validate_lowering.py (imported as V): the compiler driver
(V.compile_dumps), the -dcmm parser (V.cmm_functions, V.find_function), the
-dflambda reader (V.flambda_prims), the symbolic evaluator (a subclass of
V.Translator that adds the Cmm operators below and otherwise defers to it),
the calling convention (V.encode) and the native/bytecode replay of
counterexamples (V.replay).  Each unit is a one-line OCaml function applying
one primitive to its parameters; it is compiled at each level, its
-dflambda body must be the intended flambda2 primitive (plus only the
Untag_imm / Tag_imm and Naked_immediate conversions that carry a tagged
argument or result; for a builtin, exactly one call, to it and marked
is_c_builtin), its -dcmm body is translated to z3, and z3 looks for
parameters on which the Cmm and the model differ.  "proved" means there
are none.  A Cmm operator, machtype, atom or shape the translator does not
know makes the unit "not translatable", never passed.

Units (the families, and the source spellings they use):
  Bswap       %T_bswap for the seven integer kinds, and the legacy %bswap16,
              %bswap_int32, %bswap_int64, %bswap_native.
  SuccPred    %T_succ, %T_pred for the seven integer kinds.
  NumConv     %D_of_S for every ordered pair of distinct kinds among int,
              int#, int8#, int16#, int32#, int64#, nativeint#, float32#,
              float# (int <-> int# are Tag_imm / Untag_imm, already checked by
              validate_lowering.py, and are left out), plus the 18 legacy
              spellings (%intoffloat, %int64_of_int32, ...) on boxed types.
  TaggedSmall %D_of_S between the int8 / int16 values (tagged) and every
              kind above and each other, and %int8_bswap, %int16_bswap.
  FloatArith  %F_add, _sub, _mul, _div, _abs, _neg for float# and float32#,
              plus the legacy %addfloat ... %absfloat32 on boxed floats.
  FloatCmp3   %float#_compare, %float32#_compare, and %compare at type float
              and float32 (Stdlib.compare, specialised by Translprim).
  Reinterpret the four Reinterpret_64_bit_word primitives.
  Builtin     the scalar names of Cmm_builtins.transl_builtin except those
              listed as not checked, declared as in
              testsuite/tests/codegen/intrinsics.ml.
Boxed and legacy spellings are wrapped in %box_* / %unbox_* so the unit's
parameters and result are naked, and int8 / int16 values are passed as int
through %identity; the -dflambda check confirms that the boxes cancel and
that the expected primitive remains (its printing of bswap does not show
the kind, which then comes from the OCaml type alone).

Models (z3), per family:
  Bswap: int and int# swap the two low bytes and zero-extend (the meaning of
    Pbswap16; bytecode, blambda_of_lambda.ml, and the folder,
    Target_ocaml_int.get_least_significant_16_bits_then_byte_swap, agree);
    int8# is the identity; int16#, int32# swap their bytes and stay signed;
    int64#, nativeint# swap all eight bytes.
  Integer conversions: the value is truncated to, or sign-extended to, the
    destination width.  An int8 / int16 value is an int in that range
    (assumed for parameters, checked for results).
  int -> float, int -> float32, float -> float32: IEEE round to nearest even
    of the exact value (one rounding).  float32 -> float is exact.
  float -> integer: trunc(x) when x is not NaN and trunc(x) fits the
    destination width.  Elsewhere OCaml leaves the result unspecified, and
    the model uses what the amd64 backend emits, as commit "flambda2: fold
    float -> int32 conversions through 64 bits" documents: cvttsd2si /
    cvttss2si into a 64-bit register (0x8000000000000000 for NaN and for
    trunc(x) outside [-2^63, 2^63)), then the low bits of the destination
    width, sign-extended.
  Float arithmetic: IEEE binary64 / binary32 with round to nearest even;
    abs and neg as IEEE.  Float results are compared with SMT-LIB '=':
    signed zeros must match exactly, and every NaN is accepted for a NaN
    (no NaN payload or NaN sign is modelled).
  Float three-way compare: -1, 0, 1 as for (<), (=), (>), with NaN equal to
    itself and less than every other float (Stdlib.compare).
  Reinterpret: Tagged_int63_as_unboxed_int64 is the identity on words,
    Unboxed_int64_as_tagged_int63 is (or w 1) (lambda.mli); the float64 /
    int64 casts keep all 64 bits, NaN payloads included (checked exactly).
  Builtins: clz / ctz count leading / trailing zeros of the w-bit value (w
    when it is 0; for int, w = 63); popcnt counts its one bits; mulh is the
    high word of the 128-bit product; int32_unsigned_to_int zero-extends;
    the same-width shifts are only specified for counts 0 .. w-1, which is
    the precondition; the conversions are as above.

Cmm semantics added to V.Translator's (trusted, amd64): bswap_16 swaps the
two low bytes and zero-extends (emit.ml: xchg ah, al; movzx), bswap_32
byte-swaps the low 32 bits and zero-extends (bswap r32), bswap_64 swaps all
bytes; float->int and float32->int are cvttsd2si / cvttss2si with a 64-bit
destination (0x8000000000000000 for NaN and out of range); int->float and
int->float32 convert the 64-bit word with round to nearest even (cvtsi2sd /
cvtsi2ss), float->float32 rounds to nearest even, float32->float is exact;
+f -f *f /f (and f32) are IEEE with round to nearest even, absf / ~f are
IEEE abs / negate; "int64 as float" and "float as int64" keep the bits;
clz / ctz of 0 are 64 (lzcnt / tzcnt, or bsr / bsf with the zero case);
popcnt counts bits.  A float parameter is its bit pattern; a "float as
int64" whose operand's bits are not known is not translatable.

Counterexamples are replayed with V.replay (native and bytecode); the
builtins, which have no bytecode implementation, are replayed natively only,
through the --vectors harness.  With --vectors every unit is also run
natively on fixed inputs (edge values, conversion boundaries, NaNs,
infinities, signed zeros, subnormals) and compared with the model: this
tests, without proving, the layers below Cmm (instruction selection and
emission).

Usage:
  python3 validate_lowering_extra.py --ocamlopt PATH/TO/ocamlopt > out
  diff out validate_lowering_extra.expect-output
Exit status: 0 every unit proved at every level (and, with --vectors, every
vector agrees); 1 a unit differs, is not translatable, has the wrong
flambda2 primitive, or z3 gives up, or a vector differs; 2 setup error.
"""

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3 import *

import algebraic_rules as A
import extract_rules as X
import validate_lowering as V

NotTranslatable, SetupError = V.NotTranslatable, V.SetupError
WORD = V.WORD
F64, F32 = FPSort(*A.FLOAT_SORT["Float64"]), FPSort(*A.FLOAT_SORT["Float32"])

# ------------------------------------------------------------------ kinds
#
# kind -> (naked OCaml type, primitive prefix, short name, boxed OCaml type,
# box primitive, unbox primitive).  The integer kinds are
# extract_rules.INT_KINDS, as in validate_lowering.py.

KINDS = {
    "Tagged_immediate": ("int", "int", "int", "int", None, None),
    "Naked_immediate": ("int#", "int#", "imm", None, None, None),
    "Naked_int8": ("int8#", "int8#", "i8", None, None, None),
    "Naked_int16": ("int16#", "int16#", "i16", None, None, None),
    "Naked_int32": ("int32_u", "int32#", "i32", "int32", "%box_int32", "%unbox_int32"),
    "Naked_int64": ("int64_u", "int64#", "i64", "int64", "%box_int64", "%unbox_int64"),
    "Naked_nativeint": (
        "nativeint_u",
        "nativeint#",
        "nat",
        "nativeint",
        "%box_nativeint",
        "%unbox_nativeint",
    ),
    "Naked_float32": (
        "float32_u",
        "float32#",
        "f32",
        "float32",
        "%box_float32",
        "%unbox_float32",
    ),
    "Naked_float": ("float#", "float#", "f64", "float", "%box_float", "%unbox_float"),
    # int8 and int16 values (tagged); units pass them as int through %identity
    "Tagged_int8": ("int", "int8", "ti8", "int8", None, None),
    "Tagged_int16": ("int", "int16", "ti16", "int16", None, None),
}
INT_KINDS = list(X.INT_KINDS)
FLOAT_KINDS = ["Naked_float32", "Naked_float"]
CONV_KINDS = INT_KINDS + FLOAT_KINDS
TAGGED_SMALL = {"Tagged_int8": 8, "Tagged_int16": 16}
if set(INT_KINDS) != set(KINDS) - set(FLOAT_KINDS) - set(TAGGED_SMALL):
    raise SystemExit(f"setup error: extract_rules.INT_KINDS changed: {INT_KINDS}")
FSORT = {"Naked_float": F64, "Naked_float32": F32}
FBITS = {"Naked_float": 64, "Naked_float32": 32}
CMM_FSORT = {"float": F64, "float32": F32}  # Cmm machtype -> sort


def width(kind):
    return TAGGED_SMALL.get(kind) or V.kind_width(kind)


def encode(kind, v):
    """V.encode, plus tagged int8 / int16: the tagged word of the value
    sign-extended to 63 bits."""
    if kind in TAGGED_SMALL:
        return V.encode(
            "Tagged_immediate", SignExt(width("Tagged_immediate") - v.size(), v)
        )
    return V.encode(kind, v)


def fl_kind(kind):
    """flambda2's printing of a Standard_int_or_float kind in Num_conv."""
    return {"Naked_float": "naked_float"}.get(kind, kind.lower())


# ------------------------------------------------- Cmm semantics (trusted)


def bswap_bytes(x, nbytes):
    return Concat(*[Extract(8 * i + 7, 8 * i, x) for i in range(nbytes)])


def first_set(x, w, leading):
    """Leading (or trailing) zero count of the w-bit x, w when x = 0, as a
    64-bit word."""
    r = BitVecVal(w, WORD)
    order = range(w) if leading else reversed(range(w))
    for i in order:
        r = If(Extract(i, i, x) == 1, BitVecVal(w - 1 - i if leading else i, WORD), r)
    return r


def popcount(x, w):
    return Sum([ZeroExt(WORD - 1, Extract(i, i, x)) for i in range(w)])


def fits_trunc(x, w):
    """x is not NaN and trunc(x) is in [-2^(w-1), 2^(w-1))."""
    t = fpRoundToIntegral(RTZ(), x)
    lo, hi = FPVal(-(2.0 ** (w - 1)), x.sort()), FPVal(2.0 ** (w - 1), x.sort())
    return And(Not(fpIsNaN(x)), Not(fpIsInf(x)), fpGEQ(t, lo), fpLT(t, hi))


def cvtt64(x):
    """amd64 cvttsd2si / cvttss2si with a 64-bit destination register."""
    return If(
        fits_trunc(x, 64), fpToSBV(RTZ(), x, BitVecSort(WORD)), BitVecVal(1 << 63, WORD)
    )


def fp_bits(t):
    """The bit pattern t was made from, if t is fpBVToFP(bits)."""
    if (
        is_fp(t)
        and t.decl().kind() == Z3_OP_FPA_TO_FP
        and t.num_args() == 1
        and is_bv(t.arg(0))
    ):
        return t.arg(0)
    return None


class Translator(V.Translator):
    """V.Translator plus the Cmm operators of the primitives checked here."""

    FLOAT_BIN = {"+": fpAdd, "-": fpSub, "*": fpMul, "/": fpDiv}

    def ev(self, e, env, g):
        if isinstance(e, list) and e and isinstance(e[0], str):
            h = V.strip_annot(e[0])
            if len(e) >= 4 and e[1] == "as" and isinstance(e[2], str):
                return self.extra(f"{h} as {e[2]}", e[3:], env, g)
            if h in EXTRA_OPS or re.fullmatch(r"[-+*/](f|f32)|absf(32)?|~f(32)?", h):
                return self.extra(h, e[1:], env, g)
        return super().ev(e, env, g)

    def extra(self, h, exprs, env, g):
        partial, other = self.args(exprs, env, g)
        res = list(other)
        for gg, vs in partial:
            res.append((gg, "val", self.extra_op(h, vs)))
        return self.merge(res)

    @staticmethod
    def as_float(v, sort, h):
        if not (is_fp(v) and v.sort() == sort):
            raise NotTranslatable(f"{h}: operand is not a {sort}")
        return v

    def extra_op(self, h, vs):
        I = lambda i: self.as_int(vs[i], h)
        n = len(vs)
        m = re.fullmatch(r"([-+*/])(f|f32)", h)
        if m and n == 2:
            s = F64 if m.group(2) == "f" else F32
            return self.FLOAT_BIN[m.group(1)](
                RNE(), self.as_float(vs[0], s, h), self.as_float(vs[1], s, h)
            )
        m = re.fullmatch(r"(absf|~f)(32)?", h)
        if m and n == 1:
            x = self.as_float(vs[0], F32 if m.group(2) else F64, h)
            return fpAbs(x) if m.group(1) == "absf" else fpNeg(x)
        if n == 1:
            if h == "bswap_16":
                return ZeroExt(48, bswap_bytes(Extract(15, 0, I(0)), 2))
            if h == "bswap_32":
                return ZeroExt(32, bswap_bytes(Extract(31, 0, I(0)), 4))
            if h == "bswap_64":
                return bswap_bytes(I(0), 8)
            if h in ("float->int", "float32->int"):
                return cvtt64(
                    self.as_float(vs[0], F64 if h == "float->int" else F32, h)
                )
            if h == "int->float":
                return fpSignedToFP(RNE(), I(0), F64)
            if h == "int->float32":
                return fpSignedToFP(RNE(), I(0), F32)
            if h == "float->float32":
                return fpFPToFP(RNE(), self.as_float(vs[0], F64, h), F32)
            if h == "float32->float":
                return fpFPToFP(RNE(), self.as_float(vs[0], F32, h), F64)
            if h == "int64 as float":
                return fpBVToFP(I(0), F64)
            if h == "int32 as float32":
                return fpBVToFP(Extract(31, 0, I(0)), F32)
            if h in ("float as int64", "float32 as int32"):
                s = F64 if h == "float as int64" else F32
                b = fp_bits(self.as_float(vs[0], s, h))
                if b is None:
                    raise NotTranslatable(f"{h} of a float whose bits are not known")
                return ZeroExt(WORD - b.size(), b)
            if h == "clz":
                return first_set(I(0), WORD, leading=True)
            if h == "ctz":
                return first_set(I(0), WORD, leading=False)
            if h == "popcnt":
                return popcount(I(0), WORD)
        raise NotTranslatable(f"Cmm operation '{h}' with {n} operands")


EXTRA_OPS = {
    "bswap_16",
    "bswap_32",
    "bswap_64",
    "float->int",
    "float32->int",
    "int->float",
    "int->float32",
    "float->float32",
    "float32->float",
    "clz",
    "ctz",
    "popcnt",
}


def translate(fun):
    """-> (parameter variables, outcomes, obligations, return machtype).  An
    int parameter is a 64-bit word; a float or float32 parameter is the
    float of a 64- or 32-bit pattern variable, so that its bits are known."""
    params, ret, body = fun
    env, terms = {}, []
    for i, (name, ty) in enumerate(params):
        if ty == "int":
            w = BitVec(f"w{i}", WORD)
            env[name] = w
        elif ty in CMM_FSORT:
            s = CMM_FSORT[ty]
            w = BitVec(f"w{i}", s.ebits() + s.sbits())
            env[name] = fpBVToFP(w, s)
        else:
            raise NotTranslatable(f"parameter of machtype {ty}")
        terms.append(w)
    tr = Translator()
    outs = tr.seq(body, env, BoolVal(True))
    outs = [(g, "val" if t == ("exit", "*return*") else t, p) for g, t, p in outs]
    return terms, V.Translator.merge(outs), tr.obligations, ret


# ------------------------------------------------------------- the model


def arg(kind, name):
    """-> (model input variable, word passed for it, model value)."""
    if kind in FSORT:
        b = BitVec(name, FBITS[kind])
        return b, b, fpBVToFP(b, FSORT[kind])
    x = BitVec(name, width(kind))
    return x, encode(kind, x), x


def result(kind, v):
    """Expected outcome for a model value v of the given kind."""
    if kind in FSORT:
        return ("float", v)
    return ("val", encode(kind, v))


def resize(x, w):
    if x.size() > w:
        return Extract(w - 1, 0, x)
    return SignExt(w - x.size(), x) if x.size() < w else x


def float_to_int(x, w):
    """trunc(x) where specified; elsewhere amd64's 64-bit conversion, low w
    bits (see the module comment)."""
    return If(
        fits_trunc(x, w),
        fpToSBV(RTZ(), x, BitVecSort(w)),
        Extract(w - 1, 0, cvtt64(x)),
    )


def convert(src, dst, x):
    if src in FSORT and dst in FSORT:
        return fpFPToFP(RNE(), x, FSORT[dst])
    if src in FSORT:
        return float_to_int(x, width(dst))
    if dst in FSORT:
        return fpSignedToFP(RNE(), x, FSORT[dst])
    return resize(x, width(dst))


def bswap_model(kind, x):
    w = width(kind)
    if kind in ("Tagged_immediate", "Naked_immediate"):
        return ZeroExt(w - 16, bswap_bytes(Extract(15, 0, x), 2))
    # tagged int8 / int16 as their naked kinds (bytecode: sign_extend Int16 of
    # caml_bswap16, identity for Int8)
    if w == 8:
        return x
    return bswap_bytes(x, w // 8)


def compare3(x, y):
    one = lambda n: BitVecVal(n, width("Tagged_immediate"))
    return If(
        fpLT(x, y),
        one(-1),
        If(
            fpGT(x, y),
            one(1),
            If(
                fpEQ(x, y),
                one(0),
                If(fpIsNaN(x), If(fpIsNaN(y), one(0), one(-1)), one(1)),
            ),
        ),
    )


FLOAT_BIN_MODEL = {"add": fpAdd, "sub": fpSub, "mul": fpMul, "div": fpDiv}


# --------------------------------------------------------------- the units


class Unit(V.Unit):
    """A V.Unit with a model: model() -> (inputs, words, preconditions,
    expected), expected being ('val', word), ('float', fp) or ('bits', bv).
    flambda[0] lists the alternatives of which exactly one must occur once;
    flambda[1:] are also allowed.  csym: for a builtin, the C symbol the
    -dflambda body must call."""

    def __init__(
        self,
        uid,
        family,
        kind,
        op,
        fname,
        prim,
        args,
        res,
        flambda,
        src,
        model,
        csym=None,
        ins_kinds=None,
    ):
        super().__init__(
            uid, family, kind, op, fname, prim, args, res, flambda, src=src
        )
        self.model, self.csym, self.ins_kinds = model, csym, ins_kinds


def ext(name, sig, prim, native=None, attrs=""):
    names = f'"{prim}"' if native is None else f'"{prim}" "{native}"'
    return f"external {name} : {sig} = {names}{attrs}"


def boxing(kind, fname, side):
    """Lines and wrapper for passing a naked value of [kind] to (side='in')
    or from (side='out') a boxed primitive."""
    naked, _, _, boxed, box, unbox = KINDS[kind]
    if box is None:
        return [], lambda e: e
    if side == "in":
        return [
            f'external bx_{fname} : {naked} -> {boxed} = "{box}"'
        ], lambda e: f"(bx_{fname} {e})"
    return [
        f'external ux_{fname} : {boxed} -> {naked} = "{unbox}"'
    ], lambda e: f"(ux_{fname} {e})"


def retype(kind, fname, side):
    """%identity casts between int and the int8 / int16 types, so that the
    unit's parameters and result are plain ints (same representation)."""
    if kind not in TAGGED_SMALL:
        return [], lambda e: e
    t = KINDS[kind][3]
    if side == "in":
        return [
            f'external ci_{fname} : int -> {t} = "%identity"'
        ], lambda e: f"(ci_{fname} {e})"
    return [
        f'external co_{fname} : {t} -> int = "%identity"'
    ], lambda e: f"(co_{fname} {e})"


def simple_unit(
    uid,
    family,
    kind,
    op,
    fname,
    prim,
    arg_kinds,
    res_kind,
    flambda,
    model,
    boxed=False,
    csym=None,
    native=None,
    attrs="",
    decl=None,
):
    """One primitive applied to parameters of [arg_kinds]; with [boxed], the
    primitive takes and returns boxed values (wrapped here)."""
    lines, wraps = [], []
    for i, k in enumerate(arg_kinds):
        l, w = (
            boxing(k, f"{fname}{i}", "in") if boxed else retype(k, f"{fname}{i}", "in")
        )
        lines += l
        wraps.append(w)
    lr, wr = boxing(res_kind, fname, "out") if boxed else retype(res_kind, fname, "out")
    lines += lr
    ty = lambda k: (
        KINDS[k][3] if (boxed or k in TAGGED_SMALL) and KINDS[k][3] else KINDS[k][0]
    )
    sig = decl or " -> ".join([ty(k) for k in arg_kinds] + [ty(res_kind)])
    params = " ".join("xy"[: len(arg_kinds)])
    call = wr(f"(p_{fname} " + " ".join(w(p) for w, p in zip(wraps, "xy")) + ")")
    lines = [ext(f"p_{fname}", sig, prim, native, attrs)] + lines
    lines.append(f"let {fname} {params} = {call}")
    return Unit(
        uid,
        family,
        kind,
        op,
        fname,
        prim,
        [KINDS[k][0] for k in arg_kinds],
        KINDS[res_kind][0],
        flambda,
        lines,
        model,
        csym=csym,
        ins_kinds=arg_kinds,
    )


def unary_model(src, dst, f):
    def model():
        x, w, v = arg(src, "x")
        return [x], [w], [], result(dst, f(v))

    return model


def binary_model(k1, k2, dst, f, pre=lambda x, y: []):
    def model():
        x, wx, vx = arg(k1, "x")
        y, wy, vy = arg(k2, "y")
        return [x, y], [wx, wy], pre(vx, vy), result(dst, f(vx, vy))

    return model


LEGACY_BSWAP = [
    ("%bswap16", "Tagged_immediate", False),
    ("%bswap_int32", "Naked_int32", True),
    ("%bswap_int64", "Naked_int64", True),
    ("%bswap_native", "Naked_nativeint", True),
]
# legacy conversion spellings (translprim.ml) -> (source kind, destination kind)
LEGACY_CONV = {
    "%intoffloat": ("Naked_float", "Tagged_immediate"),
    "%floatofint": ("Tagged_immediate", "Naked_float"),
    "%float32offloat": ("Naked_float", "Naked_float32"),
    "%floatoffloat32": ("Naked_float32", "Naked_float"),
    "%intoffloat32": ("Naked_float32", "Tagged_immediate"),
    "%float32ofint": ("Tagged_immediate", "Naked_float32"),
    "%int32_of_int": ("Tagged_immediate", "Naked_int32"),
    "%int32_to_int": ("Naked_int32", "Tagged_immediate"),
    "%int64_of_int": ("Tagged_immediate", "Naked_int64"),
    "%int64_to_int": ("Naked_int64", "Tagged_immediate"),
    "%nativeint_of_int": ("Tagged_immediate", "Naked_nativeint"),
    "%nativeint_to_int": ("Naked_nativeint", "Tagged_immediate"),
    "%int64_of_int32": ("Naked_int32", "Naked_int64"),
    "%int64_to_int32": ("Naked_int64", "Naked_int32"),
    "%nativeint_of_int32": ("Naked_int32", "Naked_nativeint"),
    "%nativeint_to_int32": ("Naked_nativeint", "Naked_int32"),
    "%int64_of_nativeint": ("Naked_nativeint", "Naked_int64"),
    "%int64_to_nativeint": ("Naked_int64", "Naked_nativeint"),
}
FLOAT_BIN_FL = {"add": "+.", "sub": "-.", "mul": "*.", "div": "/."}
FLOAT_UN_FL = {"abs": "abs", "neg": "~-"}
LEGACY_FLOAT = {
    "add": "%addfloat",
    "sub": "%subfloat",
    "mul": "%mulfloat",
    "div": "%divfloat",
    "abs": "%absfloat",
    "neg": "%negfloat",
}


def num_conv_flambda(src, dst):
    s = "Naked_immediate" if src == "Tagged_immediate" else src
    d = "Naked_immediate" if dst == "Tagged_immediate" else dst
    extra = (["Untag_imm"] if src == "Tagged_immediate" else []) + (
        ["Tag_imm"] if dst == "Tagged_immediate" else []
    )
    return [[f"Num_conv_{fl_kind(s)}_to_{fl_kind(d)}"]] + extra


def all_units():
    units = []
    # --- byte swaps
    for k in INT_KINDS:
        _, pre, short = KINDS[k][:3]
        units.append(
            simple_unit(
                f"Bswap {k}",
                "Bswap",
                k,
                "bswap",
                f"u_{short}_bswap",
                f"%{pre}_bswap",
                [k],
                k,
                [["bswap"]],
                unary_model(k, k, lambda x, k=k: bswap_model(k, x)),
            )
        )
    for prim, k, boxed in LEGACY_BSWAP:
        units.append(
            simple_unit(
                f"Bswap {k} ({prim})",
                "Bswap",
                k,
                "bswap",
                f"u_legacy_{V.ident(prim)}",
                prim,
                [k],
                k,
                [["bswap"]],
                unary_model(k, k, lambda x, k=k: bswap_model(k, x)),
                boxed=boxed,
            )
        )
    # --- succ / pred (Int_arith Add / Sub with the constant 1)
    for k in INT_KINDS:
        _, pre, short = KINDS[k][:3]
        for op, f in (("succ", lambda x: x + 1), ("pred", lambda x: x - 1)):
            units.append(
                simple_unit(
                    f"SuccPred {k} {op}",
                    "SuccPred",
                    k,
                    op,
                    f"u_{short}_{op}",
                    f"%{pre}_{op}",
                    [k],
                    k,
                    [["+" + k, "-" + k]],
                    unary_model(k, k, f),
                )
            )
    # --- conversions
    for src in CONV_KINDS:
        for dst in CONV_KINDS:
            if src == dst or {src, dst} == {"Tagged_immediate", "Naked_immediate"}:
                continue
            ps, pd = KINDS[src][1], KINDS[dst][1]
            units.append(
                simple_unit(
                    f"NumConv {src} -> {dst}",
                    "NumConv",
                    dst,
                    src,
                    f"u_{KINDS[dst][2]}_of_{KINDS[src][2]}",
                    f"%{pd}_of_{ps}",
                    [src],
                    dst,
                    num_conv_flambda(src, dst),
                    unary_model(src, dst, lambda x, s=src, d=dst: convert(s, d, x)),
                )
            )
    for prim, (src, dst) in LEGACY_CONV.items():
        units.append(
            simple_unit(
                f"NumConv {src} -> {dst} ({prim})",
                "NumConv",
                dst,
                src,
                f"u_legacy_{V.ident(prim)}",
                prim,
                [src],
                dst,
                num_conv_flambda(src, dst),
                unary_model(src, dst, lambda x, s=src, d=dst: convert(s, d, x)),
                boxed=True,
            )
        )
    # --- tagged int8 / int16 values: conversions to and from every kind,
    # between each other, and their byte swaps.  The simplifier turns the
    # Tagged_immediate-side Num_conv that From_lambda builds for them into
    # Untag_imm / Tag_imm and Naked_immediate-side conversions.
    for t in TAGGED_SMALL:
        nk = "Naked_int8" if t == "Tagged_int8" else "Naked_int16"
        others = CONV_KINDS + [o for o in TAGGED_SMALL if o != t]
        for src, dst in [(t, o) for o in others] + [(o, t) for o in CONV_KINDS]:
            involved = {"Naked_immediate", nk, "Naked_int8", "Naked_int16"} | {src, dst}
            convs = [
                f"Num_conv_{fl_kind(a)}_to_{fl_kind(b)}"
                for a in involved
                for b in involved
                if a != b and a not in TAGGED_SMALL and b not in TAGGED_SMALL
            ]
            units.append(
                simple_unit(
                    f"TaggedSmall {src} -> {dst}",
                    "TaggedSmall",
                    dst,
                    src,
                    f"u_{KINDS[dst][2]}_of_{KINDS[src][2]}",
                    f"%{KINDS[dst][1]}_of_{KINDS[src][1]}",
                    [src],
                    dst,
                    [[], "Untag_imm", "Tag_imm"] + convs,
                    unary_model(src, dst, lambda x, s=src, d=dst: convert(s, d, x)),
                )
            )
        convs = [
            f"Num_conv_naked_immediate_to_{fl_kind(nk)}",
            f"Num_conv_{fl_kind(nk)}_to_naked_immediate",
        ]
        units.append(
            simple_unit(
                f"TaggedSmall {t} bswap",
                "TaggedSmall",
                t,
                "bswap",
                f"u_{KINDS[t][2]}_bswap",
                f"%{KINDS[t][1]}_bswap",
                [t],
                t,
                [["bswap"], "Untag_imm", "Tag_imm"] + convs,
                unary_model(t, t, lambda x, t=t: bswap_model(t, x)),
            )
        )
    # --- float arithmetic
    for k in ("Naked_float", "Naked_float32"):
        _, pre, short = KINDS[k][:3]
        f32 = k == "Naked_float32"
        fl = lambda s: ("Float32." + s) if f32 else s
        for op, f in FLOAT_BIN_MODEL.items():
            for legacy in (False, True):
                prim = (
                    (LEGACY_FLOAT[op] + ("32" if f32 else ""))
                    if legacy
                    else f"%{pre}_{op}"
                )
                units.append(
                    simple_unit(
                        f"FloatArith {k} {op}" + (f" ({prim})" if legacy else ""),
                        "FloatArith",
                        k,
                        op,
                        f"u_{'legacy_' if legacy else ''}{short}_{op}",
                        prim,
                        [k, k],
                        k,
                        [[fl(FLOAT_BIN_FL[op])]],
                        binary_model(k, k, k, lambda x, y, f=f: f(RNE(), x, y)),
                        boxed=legacy,
                    )
                )
        for op, f in (("abs", fpAbs), ("neg", fpNeg)):
            for legacy in (False, True):
                prim = (
                    (LEGACY_FLOAT[op] + ("32" if f32 else ""))
                    if legacy
                    else f"%{pre}_{op}"
                )
                units.append(
                    simple_unit(
                        f"FloatArith {k} {op}" + (f" ({prim})" if legacy else ""),
                        "FloatArith",
                        k,
                        op,
                        f"u_{'legacy_' if legacy else ''}{short}_{op}",
                        prim,
                        [k],
                        k,
                        [[fl(FLOAT_UN_FL[op])]],
                        unary_model(k, k, f),
                        boxed=legacy,
                    )
                )
        units.append(
            simple_unit(
                f"FloatCmp3 {k}",
                "FloatCmp3",
                k,
                "compare",
                f"u_{short}_compare",
                f"%{pre}_compare",
                [k, k],
                "Tagged_immediate",
                [["<compare>."], "Tag_imm"],
                binary_model(k, k, "Tagged_immediate", compare3),
            )
        )
        # Stdlib's compare at type float / float32, which Translprim
        # specialises to Pcompare_floats
        units.append(
            simple_unit(
                f"FloatCmp3 {k} (%compare)",
                "FloatCmp3",
                k,
                "compare",
                f"u_legacy_{short}_compare",
                "%compare",
                [k, k],
                "Tagged_immediate",
                [["<compare>."], "Tag_imm"],
                binary_model(k, k, "Tagged_immediate", compare3),
                boxed=True,
            )
        )
    # --- 64-bit reinterpretations
    units.append(
        simple_unit(
            "Reinterpret Tagged_int63_as_unboxed_int64",
            "Reinterpret",
            "Naked_int64",
            "r",
            "u_reint_tagged_as_i64",
            "%reinterpret_tagged_int63_as_unboxed_int64",
            ["Tagged_immediate"],
            "Naked_int64",
            [["(Reinterpret_64_bit_word Tagged_int63_as_unboxed_int64)"]],
            lambda: (
                lambda a: (
                    [a[0]],
                    [a[1]],
                    [],
                    ("val", V.encode("Tagged_immediate", a[0])),
                )
            )(arg("Tagged_immediate", "x")),
        )
    )
    units.append(
        simple_unit(
            "Reinterpret Unboxed_int64_as_tagged_int63",
            "Reinterpret",
            "Tagged_immediate",
            "r",
            "u_reint_i64_as_tagged",
            "%reinterpret_unboxed_int64_as_tagged_int63",
            ["Naked_int64"],
            "Tagged_immediate",
            [["(Reinterpret_64_bit_word Unboxed_int64_as_tagged_int63)"]],
            lambda: (lambda a: ([a[0]], [a[1]], [], ("val", a[0] | 1)))(
                arg("Naked_int64", "x")
            ),
        )
    )
    units.append(
        simple_unit(
            "Reinterpret Unboxed_int64_as_unboxed_float64",
            "Reinterpret",
            "Naked_float",
            "r",
            "u_reint_i64_as_f64",
            "caml_int64_float_of_bits",
            ["Naked_int64"],
            "Naked_float",
            [["(Reinterpret_64_bit_word Unboxed_int64_as_unboxed_float64)"]],
            lambda: (lambda a: ([a[0]], [a[1]], [], ("bits", a[0])))(
                arg("Naked_int64", "x")
            ),
            boxed=True,
            native="caml_int64_float_of_bits_unboxed",
            attrs=" [@@unboxed] [@@noalloc]",
        )
    )
    units.append(
        simple_unit(
            "Reinterpret Unboxed_float64_as_unboxed_int64",
            "Reinterpret",
            "Naked_int64",
            "r",
            "u_reint_f64_as_i64",
            "caml_int64_bits_of_float",
            ["Naked_float"],
            "Naked_int64",
            [["(Reinterpret_64_bit_word Unboxed_float64_as_unboxed_int64)"]],
            lambda: (lambda a: ([a[0]], [a[1]], [], ("val", a[0])))(
                arg("Naked_float", "x")
            ),
            boxed=True,
            native="caml_int64_bits_of_float_unboxed",
            attrs=" [@@unboxed] [@@noalloc]",
        )
    )
    units += builtin_units()
    return units


# ------------------------------------------------------------- builtins
#
# (C name, OCaml declaration with its [@unboxed]/[@untagged] attributes, the
# unit's argument kinds and result kind, model).  The declarations follow
# testsuite/tests/codegen/intrinsics.ml.  Boxed types in a declaration are
# [@unboxed], so the unit's naked parameters are boxed for the call and the
# boxes cancel.

BUILTIN_ATTRS = " [@@noalloc] [@@builtin] [@@no_effects] [@@no_coeffects]"
SMALL = {"Naked_int8": "int8#", "Naked_int16": "int16#"}
WIDE = {"Naked_int32": "int32", "Naked_int64": "int64", "Naked_nativeint": "nativeint"}
CNAME = {
    "Naked_int8": "int8",
    "Naked_int16": "int16",
    "Naked_int32": "int32",
    "Naked_int64": "int64",
    "Naked_nativeint": "nativeint",
}


def count_model(kind, what, res):
    """clz / ctz / popcnt of the [kind] value, as a [res] value."""
    w = width(kind)

    def f(x):
        c = (
            popcount(x, w)
            if what == "popcnt"
            else first_set(x, w, leading=what == "clz")
        )
        return Extract(width(res) - 1, 0, c)

    return unary_model(kind, res, f)


def builtin_units():
    units = []
    T = "Tagged_immediate"

    def add(cname, decl, arg_kinds, res, model, op, kind, boxed):
        fname = "u_b_" + V.ident(cname.replace("caml_", ""))
        units.append(
            simple_unit(
                f"Builtin {cname}",
                "Builtin",
                kind,
                op,
                fname,
                "",
                arg_kinds,
                res,
                [[], "Untag_imm", "Tag_imm"],
                model,
                boxed=boxed,
                csym=cname,
                native=cname,
                attrs=BUILTIN_ATTRS,
                decl=decl,
            )
        )

    for what in ("clz", "ctz", "popcnt"):
        # int: clz and popcnt take the tagged word, ctz the untagged value
        tagged_arg = what != "ctz"
        add(
            f"caml_int_{what}_{'tagged' if tagged_arg else 'untagged'}_to_untagged",
            ("int" if tagged_arg else "(int[@untagged])") + " -> (int[@untagged])",
            [T],
            T,
            count_model(T, what, T),
            what,
            T,
            False,
        )
        if what != "ctz":
            add(
                f"caml_int_{what}_untagged_to_untagged",
                "(int[@untagged]) -> (int[@untagged])",
                [T],
                T,
                count_model(T, what, T),
                what,
                T,
                False,
            )
        for k, ty in WIDE.items():
            add(
                f"caml_{CNAME[k]}_{what}_unboxed_to_untagged",
                f"({ty}[@unboxed]) -> (int[@untagged])",
                [k],
                T,
                count_model(k, what, T),
                what,
                k,
                True,
            )
        for k, ty in SMALL.items():
            add(
                f"caml_{CNAME[k]}_{what}_untagged_to_untagged",
                f"{ty} -> {ty}",
                [k],
                k,
                count_model(k, what, k),
                what,
                k,
                False,
            )
    for signed in (True, False):
        ext_ = SignExt if signed else ZeroExt
        add(
            f"caml_{'signed' if signed else 'unsigned'}_int64_mulh_unboxed",
            "(int64[@unboxed]) -> (int64[@unboxed]) -> (int64[@unboxed])",
            ["Naked_int64", "Naked_int64"],
            "Naked_int64",
            binary_model(
                "Naked_int64",
                "Naked_int64",
                "Naked_int64",
                lambda x, y, e=ext_: Extract(127, 64, e(64, x) * e(64, y)),
            ),
            "mulh",
            "Naked_int64",
            True,
        )
    add(
        "caml_int32_unsigned_to_int_trunc_unboxed_to_untagged",
        "(int32[@unboxed]) -> (int[@untagged])",
        ["Naked_int32"],
        T,
        unary_model("Naked_int32", T, lambda x: ZeroExt(width(T) - 32, x)),
        "zext",
        "Naked_int32",
        True,
    )
    for k in list(SMALL) + list(WIDE):
        w = width(k)
        for op, name, f in (
            ("lsl", "shift_left", lambda x, c: x << c),
            ("asr", "shift_right", lambda x, c: x >> c),
            ("lsr", "shift_right_logical", lambda x, c: LShR(x, c)),
        ):
            if k in SMALL:
                cname, decl = (
                    f"caml_{CNAME[k]}_{name}_by_{CNAME[k]}_untagged",
                    f"{SMALL[k]} -> {SMALL[k]} -> {SMALL[k]}",
                )
            else:
                ty = WIDE[k]
                cname, decl = (
                    f"caml_{CNAME[k]}_{name}_by_{CNAME[k]}_unboxed",
                    f"({ty}[@unboxed]) -> ({ty}[@unboxed]) -> ({ty}[@unboxed])",
                )
            add(
                cname,
                decl,
                [k, k],
                k,
                binary_model(k, k, k, f, pre=lambda x, c, w=w: [c >= 0, c < w]),
                op,
                k,
                k not in SMALL,
            )
    for cname, decl, src, dst in (
        (
            "caml_int64_of_float_unboxed",
            "(float[@unboxed]) -> (int64[@unboxed])",
            "Naked_float",
            "Naked_int64",
        ),
        (
            "caml_int64_to_float_unboxed",
            "(int64[@unboxed]) -> (float[@unboxed])",
            "Naked_int64",
            "Naked_float",
        ),
        (
            "caml_float32_to_int64",
            "(float32[@unboxed]) -> (int64[@unboxed])",
            "Naked_float32",
            "Naked_int64",
        ),
        (
            "caml_float32_of_int64",
            "(int64[@unboxed]) -> (float32[@unboxed])",
            "Naked_int64",
            "Naked_float32",
        ),
    ):
        add(
            cname,
            decl,
            [src],
            dst,
            unary_model(src, dst, lambda x, s=src, d=dst: convert(s, d, x)),
            "conv",
            dst,
            True,
        )

    def bits_model(src):
        def model():
            x, w, v = arg(src, "x")
            if src == "Naked_int32":  # the float32 of the low 32 bits, exactly
                return [x], [w], [], ("bits", x)
            return [x], [w], [], ("val", V.encode("Naked_int32", x))

        return model

    add(
        "caml_float32_of_bits",
        "(int32[@unboxed]) -> (float32[@unboxed])",
        ["Naked_int32"],
        "Naked_float32",
        bits_model("Naked_int32"),
        "bits",
        "Naked_float32",
        True,
    )
    add(
        "caml_float32_to_bits",
        "(float32[@unboxed]) -> (int32[@unboxed])",
        ["Naked_float32"],
        "Naked_int32",
        bits_model("Naked_float32"),
        "bits",
        "Naked_int32",
        True,
    )
    return units


# scalar primitives deliberately not checked here, with the reason
EXCLUDED = [
    (
        "Int_arith Not, Neg; Int_comp; Int_shift; Phys_equal; Tag_imm, Untag_imm; Boolean_not",
        "checked by validate_lowering.py",
    ),
    (
        "int <-> int# conversions (%int#_of_int, %int_of_int#)",
        "they are Untag_imm / Tag_imm, checked by validate_lowering.py",
    ),
    (
        "Num_conv with a Tagged_immediate side (To_cmm.arithmetic_conversion's Tagged case)",
        "From_lambda builds it for int8 / int16 values, but at -O3 and default the simplified term has Untag_imm / Tag_imm and Naked_immediate-side conversions instead (the TaggedSmall units check that route); it reaches To_cmm only where Simplify does not run (-Oclassic)",
    ),
    (
        "boxed spellings on int32 / int64 / nativeint / float32 / float values (e.g. %int32_of_float, %int64_bswap, %float_add)",
        "they add Box_number / Unbox_number around the same flambda2 primitives; only the legacy spellings that stdlib uses are units here",
    ),
    (
        "Int_arith, Int_shift, Int_comp on int8 / int16 values (e.g. %int8_add)",
        "Untag / Tag conversions around the naked int8# / int16# units of validate_lowering.py; not checked as composites",
    ),
    (
        "Opaque_identity, Int_as_pointer, Is_int, Is_null, Get_tag, Get_header, Is_boxed_float, Is_flat_float_array",
        "identity or value-representation primitives, not arithmetic",
    ),
    (
        "Box_number, Unbox_number, Reinterpret_boxed_vector, vector primitives",
        "allocation or memory: the translator has no heap (they occur only as cancelled pairs in the units)",
    ),
    ("Peek, Poke, loads and stores, atomics, Bigarray", "memory primitives"),
    (
        "caml_int32_of_float, caml_int32_to_float, caml_nativeint_of_float, ... (stdlib Int32/Nativeint conversions)",
        "C calls in native code (not builtins), so there is no Cmm to check",
    ),
    (
        "caml_int128_add/sub, caml_int64_mul128, caml_csel_*",
        "two-word results (Ctuple) or csel on values: not translatable by the 64-bit word model",
    ),
    (
        "Cmm_builtins vector and SIMD names (caml_vec*, caml_*x*_*)",
        "vector registers are outside the scalar model",
    ),
    ("32-bit targets", "amd64 only, as validate_lowering.py"),
]


# ---------------------------------------------------------------- checking


def check_unit(u, fun):
    """-> (verdict, detail, counterexample or None)."""
    try:
        terms, outs, obligations, ret = translate(fun)
    except NotTranslatable as e:
        return "not-translatable", str(e), None
    ins, words, pre, expected = u.model()
    if len(terms) != len(words) or any(
        t.size() != w.size() for t, w in zip(terms, words)
    ):
        return (
            "not-translatable",
            f"Cmm parameters {terms} do not match the arguments {words}",
            None,
        )
    sub = list(zip(terms, words))
    others = [t for g, t, p in outs if t != "val"]
    if others:
        return "not-translatable", f"outcomes {others} at the top of the function", None
    val = [(g, p) for g, t, p in outs if t == "val"]
    if not val:
        return "not-translatable", "no value outcome", None
    vg, vv = val[0]
    kind, exp = expected
    if kind == "val":
        if not (is_bv(vv) and vv.size() == WORD):
            return "not-translatable", "result is not an int word", None
        claim, shown = vv == exp, vv
    elif kind == "float":
        if not (is_fp(vv) and vv.sort() == exp.sort()):
            return "not-translatable", f"result is not a {exp.sort()}", None
        claim, shown = vv == exp, vv
    else:  # exact bits of a float result
        b = fp_bits(vv) if is_fp(vv) else None
        if b is None or b.size() != exp.size():
            return "not-translatable", "the result's bits are not known", None
        claim, shown = b == exp, b
    obl = (
        And([Implies(g, c) for g, c, _ in obligations])
        if obligations
        else BoolVal(True)
    )
    goal = substitute(And(vg, claim, obl), *sub)
    s = Solver()
    s.set("timeout", V.TIMEOUT_MS)
    s.add(*pre)
    s.add(Not(goal))
    r = s.check()
    if r == unsat:
        return "proved", "", None
    if r != sat:
        return "unknown", f"z3: {s.reason_unknown()}", None
    m = s.model()
    ev = lambda t: m.eval(substitute(t, *sub), model_completion=True)
    broken = [d for g, c, d in obligations if not is_true(ev(Implies(g, c)))]
    return (
        "differs",
        "",
        {
            "inputs": {str(v): m.eval(v, model_completion=True) for v in ins},
            "cmm": ev(shown),
            "expected": m.eval(exp, model_completion=True),
            "traps": broken,
        },
    )


def show_value(v, kind):
    """A z3 value as the harness prints it (see SHOW_FLOAT)."""
    if is_fp(v):
        if is_true(simplify(fpIsNaN(v))):
            return "nan"
        n = FBITS["Naked_float" if v.sort() == F64 else "Naked_float32"]
        return f"0x{simplify(fpToIEEEBV(v)).as_long():0{n // 4}x}"
    if kind in FSORT:  # exact bits of a float
        return f"0x{v.as_long():0{FBITS[kind] // 4}x}"
    return str(V.read_word(v.as_long(), V.SHOW[KINDS[kind][0]][1]))


def cex_values(u, cex):
    """The counterexample's inputs as vector values (ints signed, floats as bits)."""
    return tuple(
        v.as_long() if k in FSORT else V.signed(v.as_long(), v.size())
        for v, k in zip(cex["inputs"].values(), u.ins_kinds)
    )


def res_kind_of(u):
    return next(k for k, t in KINDS.items() if t[0] == u.res)


def describe_float_bits(b, n):
    if n == 64:
        return repr(struct.unpack("<d", struct.pack("<Q", b))[0])
    return repr(struct.unpack("<f", struct.pack("<I", b))[0])


def describe_cex(u, cex):
    parts = []
    for (name, v), k in zip(cex["inputs"].items(), u.ins_kinds):
        if k in FSORT:
            b = v.as_long()
            parts.append(
                f"{name}=0x{b:0{FBITS[k] // 4}x} ({describe_float_bits(b, FBITS[k])})"
            )
        else:
            parts.append(f"{name}={V.signed(v.as_long(), v.size())}")
    res_kind = res_kind_of(u)
    cmm = (
        "traps (fails: " + ", ".join(cex["traps"]) + ")"
        if cex["traps"]
        else show_value(cex["cmm"], res_kind)
    )
    return (
        f"{', '.join(parts)}: model {show_value(cex['expected'], res_kind)}, Cmm {cmm}"
    )


# The harness prints a float result as its bit pattern.
SHOW_FLOAT = {
    "float#": (
        'print_endline (Printf.sprintf "0x%016Lx" (Int64.bits_of_float '
        '(let module M = struct external b : float# -> float = "%box_float" end in M.b ({}))))',
        "f64",
    ),
    "float32_u": (
        'print_endline (Printf.sprintf "0x%08lx" (Stdlib_stable.Float32.to_bits '
        "(Stdlib_stable.Float32_u.to_float32 ({}))))",
        "f32",
    ),
}
for _k, _v in SHOW_FLOAT.items():  # additive: V's own units have no float results
    V.SHOW.setdefault(_k, _v)


def printed_matches(expected, printed):
    if expected == "nan":
        try:
            b = int(printed, 16)
        except ValueError:
            return False
        n = 64 if len(printed) == 18 else 32
        e, mbits = (11, 52) if n == 64 else (8, 23)
        return (b >> mbits) & ((1 << e) - 1) == (1 << e) - 1 and b & (
            (1 << mbits) - 1
        ) != 0
    return expected == printed


# ------------------------------------------------------------- test vectors

F64_EXTRA = [
    0x41DFFFFFFFC00000,  # 2147483647.0
    0x41E0000000000000,  # 2^31
    0x41E0000000200000,  # 2^31 + 1
    0xC1E0000000000000,  # -2^31
    0xC1E0000000200000,  # -2^31 - 1
    0x43E0000000000000,  # 2^63
    0xC3E0000000000000,  # -2^63
    0x43DFFFFFFFFFFFFF,  # largest double below 2^63
    0x3FE0000000000000,  # 0.5
    0xBFF8000000000000,  # -1.5
    0x4004000000000000,  # 2.5
    0x40DFFFE000000000,  # 32767.5
    0x40E0000000000000,  # 32768
    0x4060000000000000,  # 128
    0xC060200000000000,  # -129
    0x3810000000000000,  # 2^-126 (float32 normal min)
    0x47EFFFFFE0000000,  # float32 max
    0x47EFFFFFF0000000,  # float32 max + half ulp (rounds to inf)
    0x3FF0000010000000,  # 1 + 2^-24 (float32 tie)
    0x000FFFFFFFFFFFFF,  # largest subnormal
]
F32_EXTRA = [
    0x4EFFFFFF,  # 2147483520
    0x4F000000,  # 2^31
    0xCF000000,  # -2^31
    0x5F000000,  # 2^63
    0xDF000000,  # -2^63
    0x5EFFFFFF,  # largest float32 below 2^63
    0x3F000000,  # 0.5
    0xBFC00000,  # -1.5
    0x40200000,  # 2.5
    0x46FFFF00,  # 32767.5
    0x00800000,  # normal min
    0x007FFFFF,  # largest subnormal
]
INT_EXTRA = [
    (1 << 53) + 1,
    (1 << 61) + (1 << 37) + 1,  # #6474's int64 -> float32 input
    (1 << 24) + 1,
    (1 << 62) - 1,
    -(1 << 62),
    0x1234,
    0x12345678,
    0x0123456789ABCDEF,
    0x80,
    0x8000,
    0x80000000,
]


def input_values(k):
    if k == "Naked_float":
        return V.F64 + F64_EXTRA
    if k == "Naked_float32":
        return V.F32 + F32_EXTRA
    w = width(k)
    return sorted(set(V.edges(w)) | {V.signed(v, w) for v in INT_EXTRA})


def vectors(u):
    ks = u.ins_kinds
    if len(ks) == 1:
        return [(a,) for a in input_values(ks[0])]
    if u.family == "Builtin" and u.op in ("lsl", "asr", "lsr"):
        w = width(ks[0])
        return [(a, c) for a in input_values(ks[0]) for c in range(w)]
    return [(a, b) for a in input_values(ks[0]) for b in input_values(ks[1])]


def expected_printed(u, values):
    ins, _, pre, (kind, exp) = u.model()
    sub = [(v, BitVecVal(x % (1 << v.size()), v.size())) for v, x in zip(ins, values)]
    if pre and not is_true(simplify(substitute(And(pre), *sub))):
        return None
    e = simplify(substitute(exp, *sub))
    return (
        show_value(e, res_kind_of(u))
        if kind != "val"
        else str(V.read_word(e.as_long(), V.SHOW[u.res][1]))
    )


def native_vectors(units, flags, ocamlopt, harness_ocamlopt, work, inputs=None):
    """Run every unit natively on fixed inputs (vectors(u), or inputs[uid]).
    -> (differences, count, {uid: [(inputs, expected, printed)]}).  The
    builtins' C symbols are still referenced from the object file, so the
    harness links a weak, aborting stub for each (as oxcaml/tests/simd/stubs.c
    does; the runtime's own definition wins where there is one)."""
    d = tempfile.mkdtemp(prefix="vectors-", dir=work)
    stubs = sorted({u.csym for u in units if u.csym})
    if stubs:
        with open(os.path.join(d, "stubs.c"), "w") as f:
            f.write(
                "#include <stdlib.h>\n"
                + "".join(
                    f"__attribute__((weak)) void {c}(void) {{ abort(); }}\n"
                    for c in stubs
                )
            )
        V.run([harness_ocamlopt, "-c", "stubs.c"], d, "compiling the builtin stubs")
    with open(os.path.join(d, V.MODULE.lower() + ".ml"), "w") as f:
        f.write(V.units_source(units))
    V.run(
        [ocamlopt] + flags + ["-c", V.MODULE.lower() + ".ml"],
        d,
        "compiling the units for vectors",
    )
    hd = os.path.join(d, "harness")
    os.mkdir(hd)
    shutil.copy(os.path.join(d, V.MODULE.lower() + ".cmi"), hd)
    cname = lambda t: "c_" + V.ident(t.replace("#", "_u"))
    lines = [V.HARNESS_PRELUDE] + [
        f"let {cname(t)} (v : int64) = {c}" for t, c in V.CONVERT.items()
    ]
    lines.append("let cases = [|")
    table = []
    for u in units:
        vs = inputs[u.uid] if inputs else vectors(u)
        table.append((u, vs))
        call = f"{V.MODULE}.{u.fname} " + " ".join(
            f"({cname(t)} x{i})" for i, t in enumerate(u.args)
        )
        show = V.SHOW[u.res][0].format(call)
        data = "; ".join(
            "(" + ", ".join(f"({V.signed(x, 64)}L)" for x in v) + ")" for v in vs
        )
        pat = "(" + ", ".join(f"x{i}" for i in range(len(u.args))) + ")"
        lines.append(f"  (fun () -> Array.iter (fun {pat} -> {show}) [| {data} |]);")
    lines += ["|]", "let () = cases.(int_of_string Sys.argv.(1)) ()"]
    with open(os.path.join(hd, "vectors.ml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    V.run(
        [harness_ocamlopt, "-w", "-58", "-I", "+stdlib_stable", "-c", "vectors.ml"],
        hd,
        "compiling the vector harness",
    )
    V.run(
        [
            harness_ocamlopt,
            "-I",
            "+stdlib_stable",
            "stdlib_stable.cmxa",
            "-o",
            "vectors.exe",
            V.MODULE.lower() + ".cmx",
            os.path.join(hd, "vectors.cmx"),
        ]
        + (["stubs.o"] if stubs else []),
        d,
        "linking the vector harness",
    )
    bad, n, printed = [], 0, {}
    for i, (u, vs) in enumerate(table):
        p = subprocess.run(
            [os.path.join(d, "vectors.exe"), str(i)],
            cwd=d,
            capture_output=True,
            text=True,
        )
        got = p.stdout.splitlines()
        if p.returncode != 0:
            got += [f"(run stopped: status {p.returncode})"] * (len(vs) - len(got))
        for v, g in zip(vs, got):
            e = expected_printed(u, v)
            if e is None:  # outside the precondition
                continue
            n += 1
            printed.setdefault(u.uid, []).append((v, e, g))
            if not printed_matches(e, g):
                bad.append((u, v, e, g))
    return bad, n, printed


# ------------------------------------------------------------------ main


def flambda_ok(u, text, prims):
    """'' if the simplified flambda2 body of u is the intended primitive."""
    one, allowed = u.flambda[0], set(u.flambda[1:]) | set(u.flambda[0])
    bad = [p for p in prims if p not in allowed]
    if one and sum(prims.count(p) for p in one) != 1:
        bad.append(f"one of {one}")
    if u.csym:
        # the live (not Deleted) code of the unit must call the builtin
        ms = [
            m
            for m in re.finditer(
                rf"\n\s*\(?caml{V.MODULE}__{u.fname}_\d+_\d+(?:_code)? =", text
            )
            if not text[m.end() : m.end() + 40].lstrip().startswith("(Deleted)")
        ]
        block = ""
        if len(ms) == 1:
            nxt = re.search(rf"\n\s*\(?caml{V.MODULE}__\w+ =|\n\S", text[ms[0].end() :])
            block = (
                text[ms[0].end() : ms[0].end() + nxt.start()]
                if nxt
                else text[ms[0].end() :]
            )
        calls = re.findall(r"\*extern\*\.(\w+)", block)
        if calls != [u.csym] or "(is_c_builtin true)" not in block:
            bad.append(f"calls {calls}, expected one builtin call of {u.csym}")
    return f"flambda2 body has {prims}, expected {u.flambda}" if bad else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ocamlopt", required=True, help="the compiler whose lowering is checked"
    )
    ap.add_argument(
        "--harness-ocamlopt",
        help="compiler for the replay and vector harness (default: --ocamlopt)",
    )
    ap.add_argument(
        "--ocamlc",
        help="bytecode compiler for replays (default: ocamlc next to --ocamlopt)",
    )
    ap.add_argument(
        "--opt", default="-O3,default", help="comma-separated optimisation levels"
    )
    ap.add_argument("--only", help="regexp: check only the units whose id matches")
    ap.add_argument(
        "--keep", help="directory for the generated files (default: a temporary one)"
    )
    ap.add_argument(
        "--show-cmm", action="store_true", help="print each unit's Cmm body"
    )
    ap.add_argument(
        "--vectors",
        action="store_true",
        help="also run every unit natively on fixed inputs (testing)",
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
        else tempfile.mkdtemp(prefix="validate-lowering-extra-")
    )
    os.makedirs(work, exist_ok=True)
    try:
        cfg = V.run([args.ocamlopt, "-config"], work, "ocamlopt -config")
        arch = re.search(r"^architecture: (\S+)", cfg, re.M).group(1)
        if arch != "amd64" or "flambda2: true" not in cfg:
            raise SetupError(f"needs an amd64 flambda2 compiler (architecture {arch})")
        units = all_units()
        if len({u.uid for u in units}) != len(units) or len(
            {u.fname for u in units}
        ) != len(units):
            raise SetupError("duplicate unit ids or function names")
        if args.only:
            units = [u for u in units if re.search(args.only, u.uid)]
        levels = [l.strip() for l in args.opt.split(",")]
        dumps = {}
        for lv in levels:
            text, _ = V.compile_dumps(
                args.ocamlopt, [] if lv == "default" else [lv], units, work
            )
            dumps[lv] = (text, V.cmm_functions(text))
    except SetupError as e:
        print(f"setup error: {e}")
        return 2
    print(
        f"# Cmm lowering of the scalar primitives validate_lowering.py does not cover, amd64, levels {', '.join(levels)}"
    )
    print("# verdict per level  unit  primitive  [flambda2 primitive]")
    counts, fam_counts, cexs = {}, {}, []
    for u in units:
        verdicts, details = [], []
        for lv in levels:
            text, funs = dumps[lv]
            try:
                fun, _ = V.find_function(funs, u.fname)
                prims = V.flambda_prims(text, u.fname)
            except SetupError as e:
                verdicts.append("not-translatable")
                details.append(f"{lv}: {e}")
                continue
            bad = flambda_ok(u, text, prims)
            if bad:
                verdicts.append("wrong-flambda")
                details.append(f"{lv}: {bad}")
                continue
            if args.show_cmm:
                details.append(f"{lv}: Cmm {fun[2]}")
            v, d, cex = check_unit(u, fun)
            verdicts.append(v)
            if d:
                details.append(f"{lv}: {d}")
            if cex:
                cexs.append((u, lv, cex))
                details.append(f"{lv}: {describe_cex(u, cex)}")
        for v in verdicts:
            counts[v] = counts.get(v, 0) + 1
            fam_counts.setdefault(u.family, {}).setdefault(v, 0)
            fam_counts[u.family][v] += 1
        fl = u.csym or (u.flambda[0][0] if u.flambda[0] else "")
        print(
            f"{' '.join(f'{v:8}' for v in verdicts)}  {u.uid}  {u.prim or u.csym}  [{fl}]"
        )
        for d in details:
            print(f"    {d}")
    if cexs:
        harness = args.harness_ocamlopt or args.ocamlopt
        for lv in levels:
            these = [(u, c) for u, l, c in cexs if l == lv]
            flags = [] if lv == "default" else [lv]
            res = {}
            try:
                plain = [x for x in these if not x[0].csym]
                if plain:
                    res.update(
                        V.replay(
                            plain, flags, args.ocamlopt, harness, args.ocamlc, work
                        )
                    )
                # builtins: no bytecode implementation; replayed natively by
                # the vector harness on the counterexample's inputs
                built = [x for x in these if x[0].csym]
                if built:
                    _, _, printed = native_vectors(
                        [u for u, _ in built],
                        flags,
                        args.ocamlopt,
                        harness,
                        work,
                        inputs={u.uid: [cex_values(u, c)] for u, c in built},
                    )
                    for u, _ in built:
                        got = printed.get(u.uid, [(None, None, "nothing")])[0][2]
                        res[u.uid] = {
                            "native": got,
                            "bytecode": "(no bytecode builtin)",
                        }
            except SetupError as e:
                print(f"# replay at {lv} failed: {e}")
                continue
            print(
                f"# replayed at {lv} (units compiled by --ocamlopt, harness by {'--harness-ocamlopt' if args.harness_ocamlopt else '--ocamlopt'}):"
            )
            for u, c in these:
                r = res.get(u.uid, {})
                print(
                    f"    {u.uid}: {describe_cex(u, c)}; native prints {r.get('native', '?')}, bytecode prints {r.get('bytecode', '?')}"
                )
    if args.vectors:
        harness = args.harness_ocamlopt or args.ocamlopt
        for lv in levels:
            try:
                bad, n, _ = native_vectors(
                    units, [] if lv == "default" else [lv], args.ocamlopt, harness, work
                )
            except SetupError as e:
                print(f"# vectors at {lv} failed: {e}")
                counts["vectors-failed"] = counts.get("vectors-failed", 0) + 1
                continue
            print(
                f"# native test vectors at {lv}: {n} run, {len(bad)} differ from the model"
            )
            for u, v, e, g in bad[:50]:
                print(
                    f"    {u.uid} {tuple(hex(x) if abs(x) > 4096 else x for x in v)}: model prints {e}, native printed {g}"
                )
            if bad:
                counts["vectors-differ"] = counts.get("vectors-differ", 0) + len(bad)
    print(
        f"# {len(units)} units x {len(levels)} levels: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    )
    for fam, c in fam_counts.items():
        n = len([u for u in units if u.family == fam])
        print(
            f"#   {fam}: {n} units; "
            + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
        )
    print("# not checked here:")
    for what, why in EXCLUDED:
        print(f"#   {what}: {why}")
    print(
        f"z3 {get_version_string()}, {time.perf_counter() - t0:.1f} s, work dir {work}",
        file=sys.stderr,
    )
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if set(counts) <= {"proved"} else 1


if __name__ == "__main__":
    sys.exit(main())
