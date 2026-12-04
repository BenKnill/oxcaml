#!/usr/bin/env python3
"""Check the compiler's Cmm lowering of each scalar primitive against the z3
semantics that algebraic_rules.py uses to prove the rewrite rules.

algebraic_rules.py proves each rewrite rule correct against a hand-written
z3 meaning for each primitive (INT_OP, run_time_shift, comparison, compare3,
FLOAT_COMP, ...).  This script checks that the backend gives each primitive
that meaning.  The primitives come from the model itself: every INT_OP
operation, the two unary outcomes (negation, bitwise not), every shift of
SHIFT_TARGETS, every comparison and three-way compare, at each integer kind
of extract_rules.INT_KINDS; every FLOAT_COMP comparison at each width of
FLOAT_SORT; Phys_equal, Untag_imm, Tag_imm and Boolean_not.  Each rule read
by algebraic_rules.py is mapped to the primitives its query uses, and a rule
needing a primitive without a check stops the script.  For each primitive:

  1. writes an OCaml function applying the primitive to its parameters
     (e.g. [let u_i8_add x y = add x y] with [external add : int8# -> int8#
     -> int8# = "%int8#_add"]), compiles it with the given ocamlopt at each
     optimisation level, and reads two dumps of it: -dflambda (the
     simplified flambda2 term that To_cmm lowers), to check that the
     function's body is the flambda2 primitive the model describes (for
     example [+Naked_int8]), and -dcmm, which prints the Cmm exactly as
     it is handed to instruction selection (asmgen.ml: compile_phrases prints
     the phrase, then compile_fundecl runs the Cmm invariant check, which
     does not change it, and Cfg_selection);
  2. translates the body's Cmm to z3 bit-vectors over 64-bit words; any Cmm
     construct the translator does not know stops that primitive with an
     error naming it ("not translatable"), it is never passed;
  3. asks z3 for parameter values on which the Cmm and the model disagree,
     under the calling convention stated below.  "proved" means there are
     none (unsat).  When there are some, the counterexample is compiled into
     a small program and run natively and in bytecode, and the results are
     printed next to the model's and the translated Cmm's.

Calling convention (amd64, 64-bit words), assumed for parameters and checked
for results (the result must be exactly the encoding of the model's value):
  * Tagged_immediate (int): 2x + 1 for the 63-bit value x.
  * Naked_immediate (int#): x sign-extended from 63 bits.
  * Naked_int8/16/32 (int8#, int16#, int32#): x sign-extended from 8/16/32
    bits.  Naked_int64, Naked_nativeint: x.
  * bool results: 1 (false) or 3 (true).  Shift counts are tagged ints.
  * float#, float32#: IEEE binary64 / binary32 registers.

Cmm semantics used by the translator: integer operations wrap modulo 2^64;
"/" and "mod" truncate and the remainder takes the dividend's sign; a
division by 0, or of min_int by -1 (signed), is a trap, and every division
the Cmm can reach must be shown not to trap (an obligation proved with the
rest); shifts use the count modulo 64, as amd64 does for a variable count
(Arch.ocaml_shifts_are_wrapping, which to_cmm already relies on);
comparisons give 0 or 1; "csel" and "if" test for non-zero; float
comparisons are IEEE (the "!" forms are the negations, true on NaN).

The parameters' domain is the model's: divisors are non-zero for the
"unsafe" division primitives (the front end tests the divisor first); for
the checked ones ("%int8#_div") the Cmm must raise Division_by_zero exactly
when the divisor is 0.  Shift counts range over every 63-bit value, and are
compared with run_time_shift's masked reading on a 64-bit register (which
equals its saturating reading for counts 0..63).

Two primitives need an indirect route because no OCaml primitive gives them
on opaque arguments: Float_comp Neq ("%float#_unordered_or_notequal"
becomes Boolean_not of Float_comp Eq; flambda2 makes Float_comp Neq only
when Simplify_extcall specialises caml_notequal on known floats, so the
check uses polymorphic (<>) on boxed float# arguments), and Boolean_not on a
naked bool (built only by simplify_phys_equal's rewrite of [b == false], so
the check uses [(x op y) == false] for a few comparisons op).  The
-dflambda check confirms that each route gives the intended primitive.
At -Oclassic Simplify does not run, so neither route does: the Boolean_not
units' Cmm (the comparison and Phys_equal they call) is still proved
against the model, without the -dflambda check, and the Float_comp Neq
units, whose Cmm is a call to caml_notequal, are excluded at that level.
-Oclassic names the code symbols without the _code suffix.

With --vectors, every primitive is also run natively on fixed inputs (edge
values, shift counts up to and past 64, NaNs, infinities, signed zeros) and
the printed results are compared with the model.  That tests, without
proving, the layers below Cmm.

Trusted, not checked here: instruction selection and everything below Cmm,
the hardware, and the meaning of the Cmm operators above.  Operations with a
constant operand take other paths in Cmm_helpers (division by a constant
uses a multiply-high sequence, for example) and are not checked.  Only
amd64 is checked; the model's 32-bit widths are listed as not run.

Usage:
  python3 validate_lowering.py --ocamlopt PATH/TO/ocamlopt > out
  diff out validate_lowering.expect-output
Exit status: 0 every primitive proved at every level where it is not
excluded (and, with --vectors, every vector agrees); 1 a primitive differs,
is not translatable, has the wrong flambda2 primitive, or z3 gives up, or a
vector differs; 2 setup error (compiler, dumps, rules).  At the three
default levels it takes about 85 s with z3 5.4.2 (about 300 s of CPU with
--vectors).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from z3 import *

import algebraic_rules as A
import extract_rules as X

WORD = 64
MACHINE_WIDTH = "Sixty_four"  # Target_system.Machine_width.t of amd64
TIMEOUT_MS = 300000
MODULE = "Lowering_units"


class NotTranslatable(Exception):
    pass


class SetupError(Exception):
    pass


# --------------------------------------------------------------- the units
#
# A unit is one primitive at one kind: the OCaml primitive that produces it,
# the flambda2 primitive it must become, and its meaning in the model.

# flambda2 kind -> (OCaml type, primitive prefix, short name)
KIND_SOURCE = {
    "Tagged_immediate": ("int", "int", "int"),
    "Naked_immediate": ("int#", "int#", "imm"),
    "Naked_int8": ("int8#", "int8#", "i8"),
    "Naked_int16": ("int16#", "int16#", "i16"),
    "Naked_int32": ("int32_u", "int32#", "i32"),
    "Naked_int64": ("int64_u", "int64#", "i64"),
    "Naked_nativeint": ("nativeint_u", "nativeint#", "nat"),
}
FLOAT_SOURCE = {
    "Float64": ("float#", "float#", "f64"),
    "Float32": ("float32_u", "float32#", "f32"),
}

# INT_OP key -> (primitive suffix, flambda2 operator as printed by
# Flambda_primitive.print_binary_int_arith_op)
ARITH = {
    "Add": ("add", "+"),
    "Sub": ("sub", "-"),
    "Mul": ("mul", "*"),
    "Div Signed": ("div", "/"),
    "Div Unsigned": ("unsigned_div", "/u"),
    "Mod Signed": ("mod", "mod"),
    "Mod Unsigned": ("unsigned_mod", "modu"),
    "And": ("and", "and"),
    "Or": ("or", "or"),
    "Xor": ("xor", "xor"),
}
SHIFT = {"Lsl": "lsl", "Lsr": "lsr", "Asr": "asr"}
# comparison op (algebraic_rules.comparison) -> (suffix, flambda2 printing)
COMPARISON = {
    "Eq": ("equal", "="),
    "Neq": ("notequal", "<>"),
    "Lt Signed": ("lessthan", "<"),
    "Gt Signed": ("greaterthan", ">"),
    "Le Signed": ("lessequal", "<="),
    "Ge Signed": ("greaterequal", ">="),
    "Lt Unsigned": ("unsigned_lessthan", "<u"),
    "Gt Unsigned": ("unsigned_greaterthan", ">u"),
    "Le Unsigned": ("unsigned_lessequal", "<=u"),
    "Ge Unsigned": ("unsigned_greaterequal", ">=u"),
}
COMPARE3 = {
    "Signed": ("compare", "<compare>"),
    "Unsigned": ("unsigned_compare", "<compareu>"),
}
FLOAT_COMPARISON = {
    "Eq": ("ordered_and_equal", "=."),
    "Neq": ("unordered_or_notequal", "<>."),
    "Lt": ("ordered_and_lessthan", "<."),
    "Gt": ("ordered_and_greaterthan", ">."),
    "Le": ("ordered_and_lessequal", "<=."),
    "Ge": ("ordered_and_greaterequal", ">=."),
}
# outcome of a rule -> the unary primitive the rewrite builds
OUTCOME_UNIT = {
    "Negation_of_the_other_side": "Neg",  # Binary (Int_arith (k, Sub), zero, x)
    "Bitwise_not_of_the_other_side": "Not",  # Unary (Int_arith (k, Not), x)
}
OUTCOMES_WITHOUT_PRIMITIVE = {
    "The_other_side",
    "Exactly",
    "Invalid",
    "The_argument",
    "x_op_y",
}


class Unit:
    """flambda: the primitives allowed in the simplified flambda2 body; the
    first must occur exactly once.  src: OCaml lines defining fname, when
    an external declaration does not give the primitive."""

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
        safe=False,
        src=None,
    ):
        self.uid, self.family, self.kind, self.op = uid, family, kind, op
        self.fname, self.prim, self.args, self.res = fname, prim, args, res
        self.flambda, self.safe, self.src = flambda, safe, src


def ident(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def all_units():
    """Every primitive the model gives a meaning to, at every integer kind
    (X.INT_KINDS) and float width (A.FLOAT_SORT), in a fixed order."""
    units = []
    for kind in X.INT_KINDS:
        ty, pre, short = KIND_SOURCE[kind]
        for op in A.INT_OP:
            suffix, sym = ARITH[op]
            variants = [False, True] if op.startswith(("Div", "Mod")) else [False]
            for safe in variants:
                psuffix = (
                    suffix
                    if safe
                    else (
                        "unsafe_" + suffix if op.startswith(("Div", "Mod")) else suffix
                    )
                )
                tag = (
                    " (checked)"
                    if safe
                    else (" (unchecked)" if op.startswith(("Div", "Mod")) else "")
                )
                # the checked forms test the divisor first ([kind<>] against 0)
                units.append(
                    Unit(
                        f"IntArith {kind} {op}{tag}",
                        "IntArith",
                        kind,
                        op,
                        f"u_{short}_{ident(psuffix)}",
                        f"%{pre}_{psuffix}",
                        [ty, ty],
                        ty,
                        [sym + kind] + ([kind + "<>"] if safe else []),
                        safe=safe,
                    )
                )
        for op, name in (("Neg", "neg"), ("Not", "not")):
            fl = ["-" + kind] if op == "Neg" else ["not"]
            units.append(
                Unit(
                    f"IntUnary {kind} {op}",
                    "IntUnary",
                    kind,
                    op,
                    f"u_{short}_{name}",
                    f"%{pre}_{name}",
                    [ty],
                    ty,
                    fl,
                )
            )
        for op, name in SHIFT.items():
            units.append(
                Unit(
                    f"IntShift {kind} {op}",
                    "IntShift",
                    kind,
                    op,
                    f"u_{short}_{name}",
                    f"%{pre}_{name}",
                    [ty, "int"],
                    ty,
                    [name, "Untag_imm"],
                )
            )
        for op, (name, sym) in COMPARISON.items():
            units.append(
                Unit(
                    f"IntComp {kind} {op}",
                    "IntComp",
                    kind,
                    op,
                    f"u_{short}_{ident(name)}",
                    f"%{pre}_{name}",
                    [ty, ty],
                    "bool",
                    [kind + sym, "Tag_imm"],
                )
            )
        for sg, (name, sym) in COMPARE3.items():
            units.append(
                Unit(
                    f"Compare3 {kind} {sg}",
                    "Compare3",
                    kind,
                    sg,
                    f"u_{short}_{ident(name)}",
                    f"%{pre}_{name}",
                    [ty, ty],
                    "int",
                    [kind + sym, "Tag_imm"],
                )
            )
    for width in A.FLOAT_SORT:
        ty, pre, short = FLOAT_SOURCE[width]
        for op in A.FLOAT_COMP:
            name, sym = FLOAT_COMPARISON[op]
            if op != "Neq":
                units.append(
                    Unit(
                        f"FloatComp {width} {op}",
                        "FloatComp",
                        width,
                        op,
                        f"u_{short}_{ident(name)}",
                        f"%{pre}_{name}",
                        [ty, ty],
                        "bool",
                        [sym, "Tag_imm"],
                    )
                )
                continue
            # "%float#_unordered_or_notequal" becomes Boolean_not (x =. y)
            # (Lambda_to_lambda_transforms); flambda2 makes Float_comp Neq
            # only when Simplify_extcall specialises caml_notequal on known
            # boxed floats, so the unit goes through polymorphic (<>).
            fname = f"u_{short}_poly_notequal"
            box = {"Float64": "%box_float", "Float32": "%box_float32"}[width]
            boxed = {"Float64": "float", "Float32": "float32"}[width]
            units.append(
                Unit(
                    f"FloatComp {width} {op}",
                    "FloatComp",
                    width,
                    op,
                    fname,
                    f"%notequal on {box}",
                    [ty, ty],
                    "bool",
                    [sym, "Tag_imm"],
                    src=[
                        f'external box_{short} : {ty} -> {boxed} = "{box}"',
                        f"let {fname} x y = poly_notequal (box_{short} x) (box_{short} y)",
                    ],
                )
            )
    for op, (prim, name) in (("Eq", ("%eq", "eq")), ("Neq", ("%noteq", "noteq"))):
        units.append(
            Unit(
                f"PhysEqual Tagged_immediate {op}",
                "PhysEqual",
                "Tagged_immediate",
                op,
                f"u_int_phys_{name}",
                prim,
                ["int", "int"],
                "bool",
                [f"(Phys_equal {op})", "Tag_imm"],
            )
        )
    units.append(
        Unit(
            "Untag_imm",
            "Untag",
            "Naked_immediate",
            "Untag",
            "u_untag",
            "%int#_of_int",
            ["int"],
            "int#",
            ["Untag_imm"],
        )
    )
    units.append(
        Unit(
            "Tag_imm",
            "Tag",
            "Tagged_immediate",
            "Tag",
            "u_tag",
            "%int_of_int#",
            ["int#"],
            "int",
            ["Tag_imm"],
        )
    )
    units.append(
        Unit(
            "Boolean_not Tagged_bool",
            "BoolNot",
            "Tagged_immediate",
            "Not",
            "u_bool_not",
            "%boolnot",
            ["bool"],
            "bool",
            ["Boolean_not"],
        )
    )
    # Boolean_not Naked_bool (lowered by Cmm_helpers.mk_not_untagged, not
    # mk_not) is built only by simplify_phys_equal's rewrite of [b == false]
    # (Boolean_not_of_untag), so these units are [(x op y) == false]: the
    # simplifier applies the rule and To_cmm lowers its result, composed
    # with the comparison that proves [b] boolean.
    for kind, op in BOOL_NOT_NAKED_OF:
        fam = "FloatComp" if kind in A.FLOAT_SORT else "IntComp"
        ty, pre, short = (FLOAT_SOURCE if fam == "FloatComp" else KIND_SOURCE)[kind]
        name, sym = (FLOAT_COMPARISON if fam == "FloatComp" else COMPARISON)[op]
        fname = f"u_notnaked_{short}_{ident(name)}"
        sym = sym if fam == "FloatComp" else kind + sym
        units.append(
            Unit(
                f"Boolean_not Naked_bool of {fam} {kind} {op}",
                "BoolNotNaked",
                kind,
                op,
                fname,
                f"%eq on %{pre}_{name}",
                [ty, ty],
                "bool",
                ["(Boolean_not naked)", sym, "Tag_imm", "Untag_imm"],
                src=[
                    f'external c_{fname} : {ty} -> {ty} -> bool = "%{pre}_{name}"',
                    f"let {fname} x y = phys_eq (c_{fname} x y) false",
                ],
            )
        )
        units[-1].inner = fam
    return units


BOOL_NOT_NAKED_OF = [
    ("Tagged_immediate", "Lt Signed"),
    ("Tagged_immediate", "Eq"),
    ("Naked_int8", "Ge Unsigned"),
    ("Naked_int64", "Le Signed"),
    ("Float64", "Lt"),
    ("Float64", "Eq"),
    ("Float64", "Ge"),
    ("Float32", "Le"),
    ("Float32", "Gt"),
]


def rule_units(rule):
    """The units a rule's query (algebraic_rules.queries) relies on."""
    family = rule.id.split(".")[0]
    out = []
    o = rule.outcome[0]
    if o in OUTCOME_UNIT:
        out.append(f"IntUnary {rule.kind} {OUTCOME_UNIT[o]}")
    elif o not in OUTCOMES_WITHOUT_PRIMITIVE | {"Untag", "Boolean_not_of_untag"}:
        raise SetupError(f"rule {rule.id}: no unit for outcome {rule.outcome}")
    if rule.outcome[0] in ("Invalid", "The_argument"):
        return out  # not checked by algebraic_rules.py either
    if family == "IntArith":
        tag = " (unchecked)" if rule.op.startswith(("Div", "Mod")) else ""
        out.append(f"IntArith {rule.kind} {rule.op}{tag}")
    elif family == "IntShift":
        out.append(f"IntShift {rule.kind} {rule.op}")
    elif family == "FloatComp":
        out.append(f"FloatComp {rule.kind} {rule.op}")
    elif family == "PhysEqual":
        out.append(f"PhysEqual Tagged_immediate {rule.op}")
        if o == "Untag":
            out.append("Untag_imm")
        else:
            out += [
                f"Boolean_not Naked_bool of {'FloatComp' if k in A.FLOAT_SORT else 'IntComp'} {k} {op}"
                for k, op in BOOL_NOT_NAKED_OF
            ]
    elif family == "CompareRecovery":
        prim, _, op = rule.op.partition(" ")
        signedness = rule.const.split()[1]
        out.append(f"Compare3 {rule.kind} {signedness}")
        out.append(
            f"IntComp Tagged_immediate {op}"
            if prim == "Int_comp"
            else f"PhysEqual Tagged_immediate {op}"
        )
        out.append(f"IntComp {rule.kind} {rule.outcome[1]}")
    else:
        raise SetupError(f"rule {rule.id}: unknown family {family}")
    return out


def all_rules(simplify_dir):
    return [r for _, extract in A.FAMILIES for r in extract(simplify_dir)]


# ---------------------------------------------------------- OCaml sources


def units_source(units):
    lines = [
        "(* Generated by validate_lowering.py: one function per primitive. *)",
        "external notequal : 'a -> 'a -> bool = \"%notequal\"",
        "let[@inline always] poly_notequal a b = notequal a b",
        "external phys_eq : 'a -> 'a -> bool = \"%eq\"",
    ]
    for i, u in enumerate(units):
        if u.src:
            lines += u.src
            continue
        sig = " -> ".join(u.args + [u.res])
        lines.append(f'external p{i} : {sig} = "{u.prim}"')
        params = " ".join("xy"[j] for j in range(len(u.args)))
        if u.prim == "%boolnot":
            lines[-1] = f'external p{i} : bool -> bool = "%boolnot"'
        lines.append(f"let {u.fname} {params} = p{i} {params}")
    return "\n".join(lines) + "\n"


def run(cmd, cwd, what):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SetupError(f"{what} failed ({' '.join(cmd)}):\n{p.stdout}{p.stderr}")
    return p.stdout + p.stderr


def compile_dumps(ocamlopt, flags, units, work):
    """-> (Cmm text, raw flambda text) of the units module."""
    d = tempfile.mkdtemp(prefix="units-", dir=work)
    with open(os.path.join(d, MODULE.lower() + ".ml"), "w") as f:
        f.write(units_source(units))
    out = run(
        [ocamlopt] + flags + ["-c", "-dcmm", "-dflambda", MODULE.lower() + ".ml"],
        d,
        "compiling the units",
    )
    with open(os.path.join(d, "dumps.txt"), "w") as f:
        f.write(f"# {ocamlopt} {' '.join(flags)} -c -dcmm -dflambda\n" + out)
    return out, d


# ------------------------------------------------------------ Cmm parsing


def tokenize(text):
    toks, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c in "()":
            toks.append(c)
            i += 1
        else:
            j, depth, quote = i, 0, False
            while j < n:
                ch = text[j]
                if quote:
                    quote = ch != '"'
                elif ch == '"':
                    quote = True
                elif ch in "[{":
                    depth += 1
                elif ch in "]}":
                    depth -= 1
                elif depth == 0 and (ch.isspace() or ch in "()"):
                    break
                j += 1
            toks.append(text[i:j])
            i = j
    return toks


def parse_sexps(toks):
    stack, cur = [], []
    for t in toks:
        if t == "(":
            stack.append(cur)
            cur = []
        elif t == ")":
            done, cur = cur, stack.pop()
            cur.append(done)
        else:
            cur.append(t)
    if stack:
        raise SetupError("unbalanced parentheses in -dcmm output")
    return cur


def strip_annot(atom):
    """'if[likely]' -> 'if', 'raise_notrace{t.ml:1,2-3}' -> 'raise_notrace'."""
    return (
        re.sub(r"(\[[^\]]*\]|\{[^}]*\})", "", atom)
        if not atom.startswith(("G:", "L:"))
        else atom
    )


def cmm_functions(dump):
    """function name -> (params [(name, machtype)], return type, body list)."""
    start = [m.start() for m in re.finditer(r"^\(function", dump, re.M)]
    funs = {}
    for s in start:
        depth, j = 0, s
        while True:
            if dump[j] == "(":
                depth += 1
            elif dump[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            elif dump[j] == '"':
                j = dump.index('"', j + 1)
            j += 1
        (sx,) = parse_sexps(tokenize(dump[s : j + 1]))
        k = 1
        while isinstance(sx[k], str) and not isinstance(sx[k + 1], list):
            k += 1
        name, params, colon, ret, body = (
            sx[k],
            sx[k + 1],
            sx[k + 2],
            sx[k + 3],
            sx[k + 4 :],
        )
        if colon != ":":
            raise SetupError(f"cannot read function header of {name}")
        ps = []
        for a, b in zip(params[::2], params[1::2]):
            ps.append((a.rstrip(":"), b))
        funs[name] = (ps, ret, body)
    return funs


# flambda2 primitives that only Simplify makes from the units' code (see the
# indirect routes above), and at -Oclassic: None (check the Cmm anyway) or
# the reason the unit is excluded there.
CLASSIC_NO_SIMPLIFY = {
    "(Boolean_not naked)": None,
    "<>.": "Float_comp Neq exists only through Simplify_extcall's"
    " specialisation of caml_notequal, which -Oclassic does not run (the Cmm"
    " calls it)",
}


def find_function(funs, fname):
    # -Oclassic names the function without the _code suffix.
    pat = re.compile(rf"^caml{MODULE}__{fname}_\d+_\d+(?:_code)?$")
    hits = [n for n in funs if pat.match(n)]
    if len(hits) != 1:
        raise SetupError(f"expected one Cmm function for {fname}, found {hits}")
    return funs[hits[0]], hits[0]


def flambda_prims(dump, fname):
    """Primitive heads applied in the simplified flambda2 body (-dflambda,
    "on exit from Flambda", the term To_cmm lowers) of [fname]'s code."""
    ms = [
        m
        for m in re.finditer(
            rf"\n\s*\(?caml{MODULE}__{fname}_\d+_\d+(?:_code)? =", dump
        )
        if not dump[m.end() : m.end() + 40].lstrip().startswith("(Deleted)")
    ]
    if len(ms) != 1:
        raise SetupError(f"expected one -dflambda code for {fname}, found {len(ms)}")
    m = ms[0]
    nxt = re.search(rf"\n\s*\(?caml{MODULE}__\w+ =|\n\S", dump[m.end() :])
    block = dump[m.end() : m.end() + nxt.start()] if nxt else dump[m.end() :]
    return re.findall(r"#One =\s*\(\((\([^()]*\)|[^\s()]+)", block)


# -------------------------------------------------------- Cmm -> z3 terms

INT_MIN = BitVecVal(1 << 63, WORD)
FLOAT_SORTS = {
    "float": FPSort(*A.FLOAT_SORT["Float64"]),
    "float32": FPSort(*A.FLOAT_SORT["Float32"]),
}
INT_CMP = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<s": lambda a, b: a < b,
    "<=s": lambda a, b: a <= b,
    ">s": lambda a, b: a > b,
    ">=s": lambda a, b: a >= b,
    "<u": ULT,
    "<=u": ULE,
    ">u": UGT,
    ">=u": UGE,
}
FLT_CMP = {
    "==": fpEQ,
    "!=": lambda a, b: Not(fpEQ(a, b)),
    "<": fpLT,
    "!<": lambda a, b: Not(fpLT(a, b)),
    "<=": fpLEQ,
    "!<=": lambda a, b: Not(fpLEQ(a, b)),
    ">": fpGT,
    "!>": lambda a, b: Not(fpGT(a, b)),
    ">=": fpGEQ,
    "!>=": lambda a, b: Not(fpGEQ(a, b)),
}
BIN = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "*h": lambda a, b: Extract(127, 64, SignExt(64, a) * SignExt(64, b)),
    "*hu": lambda a, b: Extract(127, 64, ZeroExt(64, a) * ZeroExt(64, b)),
}


KNOWN_OPS = (
    set(BIN) | set(INT_CMP) | {"not", "<<", ">>s", ">>u", "/", "mod", "/u", "modu"}
)
FLOAT_CMP_OP = r"(==|!=|!?<=?|!?>=?)(f|f32)"


def b2w(c):
    return If(c, BitVecVal(1, WORD), BitVecVal(0, WORD))


def shift(op, a, count, const):
    """Shift with the count taken modulo 64.  A constant count gets the
    equivalent extract/concat form, which z3 simplifies much better."""
    if const is not None:
        c = const & 63
        if c == 0:
            return a
        return {
            "<<": lambda: Concat(Extract(63 - c, 0, a), BitVecVal(0, c)),
            ">>s": lambda: SignExt(c, Extract(63, c, a)),
            ">>u": lambda: ZeroExt(c, Extract(63, c, a)),
        }[op]()
    c = count & 63
    return {"<<": lambda: a << c, ">>s": lambda: a >> c, ">>u": lambda: LShR(a, c)}[
        op
    ]()


class Translator:
    """Symbolic evaluation of a Cmm expression.  A result is a list of
    guarded outcomes (guard, tag, payload): tag 'val' (payload: the value),
    ('raise', symbol), ('exit', label) (payload: argument values) or
    'invalid'.  Obligations (guard => no trap) are collected on the side."""

    def __init__(self):
        self.obligations = []

    @staticmethod
    def merge(outs):
        vals = [(g, p) for g, t, p in outs if t == "val"]
        res = []
        if vals:
            v = vals[-1][1]
            for g, p in reversed(vals[:-1]):
                v = If(g, p, v)
            res.append(
                (Or([g for g, _ in vals]) if len(vals) > 1 else vals[0][0], "val", v)
            )
        others = {}
        for g, t, p in outs:
            if t != "val":
                others.setdefault(t, []).append((g, p))
        for t, gs in others.items():
            if t[0] == "exit" if isinstance(t, tuple) else False:
                args = gs[-1][1]
                for g, p in reversed(gs[:-1]):
                    args = [If(g, a1, a2) for a1, a2 in zip(p, args)]
                res.append((Or([g for g, _ in gs]), t, args))
            else:
                res.append((Or([g for g, _ in gs]), t, None))
        return res

    def seq(self, exprs, env, g):
        outs = [(g, "val", None)]
        for e in exprs:
            nxt = []
            for gg, t, p in outs:
                if t == "val":
                    nxt += self.ev(e, env, gg)
                else:
                    nxt.append((gg, t, p))
            outs = self.merge(nxt)
        return outs

    def args(self, exprs, env, g):
        """-> (guard, values) when all arguments are values, plus the other outcomes."""
        partial, other = [(g, [])], []
        for e in exprs:
            nxt = []
            for gg, vs in partial:
                for g2, t, p in self.ev(e, env, gg):
                    if t == "val":
                        nxt.append((g2, vs + [p]))
                    else:
                        other.append((g2, t, p))
            partial = nxt
        return partial, other

    def ev(self, e, env, g):
        if isinstance(e, str):
            return [(g, "val", self.atom(e, env))]
        if not e:
            raise NotTranslatable("empty expression ()")
        head = e[0] if isinstance(e[0], str) else None
        if head is None:
            raise NotTranslatable(f"expression starting with a list: {e!r:.60}")
        h = strip_annot(head)
        if h == "let":
            if isinstance(e[1], list):  # (let (x e1 y e2 ...) body...)
                binds, body = list(zip(e[1][::2], e[1][1::2])), e[2:]
            else:
                binds, body = [(e[1], e[2])], e[3:]
            return self.let(binds, body, env, g)
        if h == "seq":
            return self.seq(e[1:], env, g)
        if h == "if":
            if len(e) != 4:
                raise NotTranslatable(f"if with {len(e) - 1} operands")
            res = []
            for gg, t, c in self.ev(e[1], env, g):
                if t != "val":
                    res.append((gg, t, c))
                    continue
                c = self.as_int(c, "if condition")
                res += self.ev(e[2], env, And(gg, c != 0))
                res += self.ev(e[3], env, And(gg, c == 0))
            return self.merge(res)
        if h == "catch":
            return self.catch(e, env, g)
        if h == "exit":
            label = e[1]
            if label.startswith("<"):
                raise NotTranslatable(f"exit with trap actions {label}")
            partial, other = self.args(e[2:], env, g)
            return self.merge(other + [(gg, ("exit", label), vs) for gg, vs in partial])
        if h in ("raise_notrace", "raise", "reraise"):
            if (
                len(e) != 2
                or not isinstance(e[1], str)
                or not e[1].startswith(("G:", "L:"))
            ):
                raise NotTranslatable(f"{h} of a non-constant exception")
            sym = e[1].split('"')[1]
            return [(g, ("raise", sym), None)]
        if h == "invalid":
            return [(g, "invalid", None)]
        if h == "csel":
            if len(e) != 5 or e[1] not in ("int",):
                raise NotTranslatable(f"csel at machtype {e[1]}")
            partial, other = self.args(e[2:], env, g)
            res = list(other)
            for gg, (c, a, b) in partial:
                res.append(
                    (
                        gg,
                        "val",
                        If(
                            self.as_int(c, "csel") != 0,
                            self.as_int(a, "csel"),
                            self.as_int(b, "csel"),
                        ),
                    )
                )
            return self.merge(res)
        if not (h in KNOWN_OPS or re.fullmatch(FLOAT_CMP_OP, h)):
            raise NotTranslatable(f"Cmm operation '{h}'")
        partial, other = self.args(e[1:], env, g)
        res = list(other)
        for gg, vs in partial:
            res.append((gg, "val", self.op(h, vs, e[1:], gg)))
        return self.merge(res)

    def let(self, binds, body, env, g):
        if not binds:
            return self.seq(body, env, g)
        (name, d), rest = binds[0], binds[1:]
        res = []
        for gg, t, p in self.ev(d, env, g):
            if t == "val":
                res += self.let(rest, body, {**env, name: p}, gg)
            else:
                res.append((gg, t, p))
        return self.merge(res)

    def catch(self, e, env, g):
        if len(e) > 1 and e[1] in ("rec", "exn"):
            raise NotTranslatable(f"catch {e[1]}")
        try:
            w = e.index("with")
        except ValueError:
            raise NotTranslatable("catch without 'with'")
        body, rest = e[1:w], e[w + 1 :]
        handlers, i = {}, 0
        while i < len(rest):
            hdr = rest[i]
            if not (isinstance(hdr, list) and hdr and re.fullmatch(r"\d+", hdr[0])):
                raise NotTranslatable(f"catch handler header {hdr!r:.60}")
            params = [p.rstrip(":") for p in hdr[1::2]]
            i += 1
            if i < len(rest) and rest[i] == "(cold)":
                i += 1
            hbody = []
            while i < len(rest) and not (
                isinstance(rest[i], list)
                and rest[i]
                and re.fullmatch(r"\d+", rest[i][0])
            ):
                hbody.append(rest[i])
                i += 1
            handlers[hdr[0]] = (params, hbody)
        res = []
        for gg, t, p in self.seq(body, env, g):
            if isinstance(t, tuple) and t[0] == "exit" and t[1] in handlers:
                params, hbody = handlers[t[1]]
                if len(params) != len(p):
                    raise NotTranslatable(
                        f"exit {t[1]} with {len(p)} arguments for {len(params)} parameters"
                    )
                for g2, t2, p2 in self.seq(hbody, {**env, **dict(zip(params, p))}, gg):
                    if isinstance(t2, tuple) and t2[0] == "exit" and t2[1] in handlers:
                        raise NotTranslatable(
                            f"handler {t[1]} exits to a handler of the same catch"
                        )
                    res.append((g2, t2, p2))
            else:
                res.append((gg, t, p))
        return self.merge(res)

    def atom(self, a, env):
        if re.fullmatch(r"-?\d+", a):
            return BitVecVal(int(a) % (1 << WORD), WORD)
        if a in env:
            return env[a]
        raise NotTranslatable(f"atom {a!r}")

    @staticmethod
    def as_int(v, what):
        if not (is_bv(v) and v.size() == WORD):
            raise NotTranslatable(f"{what}: operand is not an int word")
        return v

    def op(self, h, vs, exprs, g):
        def const(i):
            x = exprs[i]
            return int(x) if isinstance(x, str) and re.fullmatch(r"-?\d+", x) else None

        if h in BIN and len(vs) == 2:
            return BIN[h](self.as_int(vs[0], h), self.as_int(vs[1], h))
        if h == "not" and len(vs) == 1:
            return ~self.as_int(vs[0], h)
        if h in ("<<", ">>s", ">>u") and len(vs) == 2:
            return shift(h, self.as_int(vs[0], h), self.as_int(vs[1], h), const(1))
        if h in ("/", "mod", "/u", "modu") and len(vs) == 2:
            a, b = self.as_int(vs[0], h), self.as_int(vs[1], h)
            if h in ("/", "mod"):
                self.obligations.append(
                    (
                        g,
                        And(b != 0, Not(And(a == INT_MIN, b == -1))),
                        f"'{h}' does not trap",
                    )
                )
                return a / b if h == "/" else SRem(a, b)
            self.obligations.append((g, b != 0, f"'{h}' does not trap"))
            return UDiv(a, b) if h == "/u" else URem(a, b)
        if h in INT_CMP and len(vs) == 2:
            return b2w(INT_CMP[h](self.as_int(vs[0], h), self.as_int(vs[1], h)))
        m = re.fullmatch(FLOAT_CMP_OP, h)
        if m and len(vs) == 2:
            sort = FLOAT_SORTS["float" if m.group(2) == "f" else "float32"]
            if not all(is_fp(v) and v.sort() == sort for v in vs):
                raise NotTranslatable(f"{h} on operands that are not {sort}")
            return b2w(FLT_CMP[m.group(1)](vs[0], vs[1]))
        raise NotTranslatable(f"Cmm operation '{h}' with {len(vs)} operands")


def translate(fun):
    """-> (params as z3 terms, outcomes, obligations) of a Cmm function."""
    params, ret, body = fun
    env, terms = {}, []
    for i, (name, ty) in enumerate(params):
        if ty == "int":
            v = BitVec(f"w{i}", WORD)
        elif ty in FLOAT_SORTS:
            v = FP(f"w{i}", FLOAT_SORTS[ty])
        else:
            raise NotTranslatable(f"parameter of machtype {ty}")
        env[name] = v
        terms.append(v)
    tr = Translator()
    outs = tr.seq(body, env, BoolVal(True))
    outs = [(g, "val" if t == ("exit", "*return*") else t, p) for g, t, p in outs]
    return terms, Translator.merge(outs), tr.obligations, ret


# --------------------------------------------------- the model, per unit


def kind_width(kind):
    return A.width(kind, MACHINE_WIDTH)


def encode(kind, v):
    """The 64-bit word holding the value v of the given kind."""
    if kind == "Tagged_immediate":
        return Concat(v, BitVecVal(1, 1))
    return SignExt(WORD - v.size(), v) if v.size() < WORD else v


def encode_bool(b):
    return If(b, BitVecVal(3, WORD), BitVecVal(1, WORD))


def spec(u):
    """-> (model inputs, words passed for them, preconditions, expected):
    expected is ('val', word) or ('checked', divisor_is_zero, word)."""
    imm = A.IMMEDIATE_WIDTH[MACHINE_WIDTH]
    if u.family in ("IntArith", "IntComp", "Compare3", "PhysEqual"):
        w = kind_width(u.kind)
        x, y = BitVec("x", w), BitVec("y", w)
        ins, words, pre = [x, y], [encode(u.kind, x), encode(u.kind, y)], []
        if u.family == "IntArith":
            r = encode(u.kind, A.INT_OP[u.op](x, y))
            if u.op.startswith(("Div", "Mod")):
                if u.safe:
                    return ins, words, pre, ("checked", y == 0, r)
                pre.append(y != 0)
            return ins, words, pre, ("val", r)
        if u.family == "IntComp":
            return ins, words, pre, ("val", encode_bool(A.comparison(u.op, x, y)))
        if u.family == "PhysEqual":
            # algebraic_rules.queries, PhysEqual: If (b == k, 1, 0), here for
            # any two immediates rather than only booleans
            return ins, words, pre, ("val", encode_bool(A.comparison(u.op, x, y)))
        return (
            ins,
            words,
            pre,
            ("val", encode("Tagged_immediate", A.compare3(x, y, u.op, imm))),
        )
    if u.family == "IntUnary":
        w = kind_width(u.kind)
        x = BitVec("x", w)
        outcome = {
            "Neg": ("Negation_of_the_other_side",),
            "Not": ("Bitwise_not_of_the_other_side",),
        }[u.op]
        return (
            [x],
            [encode(u.kind, x)],
            [],
            ("val", encode(u.kind, A.int_outcome(outcome, x))),
        )
    if u.family == "IntShift":
        ((R, w),) = [t for t in A.SHIFT_TARGETS[u.kind] if t[0] == WORD]
        if w != kind_width(u.kind):
            raise SetupError(
                f"{u.uid}: SHIFT_TARGETS width {w} != {kind_width(u.kind)}"
            )
        x, n = BitVec("x", w), BitVec("n", R - 1)
        r = A.run_time_shift(u.kind, u.op, x, n, R, masked=True)
        return (
            [x, n],
            [encode(u.kind, x), encode("Tagged_immediate", n)],
            [],
            ("val", encode(u.kind, r)),
        )
    if u.family == "FloatComp":
        eb, sb = A.FLOAT_SORT[u.kind]
        xb, yb = BitVec("x", eb + sb), BitVec("y", eb + sb)  # bit patterns
        x, y = fpBVToFP(xb, FPSort(eb, sb)), fpBVToFP(yb, FPSort(eb, sb))
        return [xb, yb], [x, y], [], ("val", encode_bool(A.FLOAT_COMP[u.op](x, y)))
    if u.family == "Untag":
        x = BitVec("x", imm)
        return (
            [x],
            [encode("Tagged_immediate", x)],
            [],
            ("val", encode("Naked_immediate", x)),
        )
    if u.family == "Tag":
        x = BitVec("x", imm)
        return (
            [x],
            [encode("Naked_immediate", x)],
            [],
            ("val", encode("Tagged_immediate", x)),
        )
    if u.family == "BoolNotNaked":
        # Tag_imm (Boolean_not_of_untag (x op y)): b ^ 1 on the untagged
        # result of the comparison (algebraic_rules.queries, PhysEqual)
        if u.inner == "FloatComp":
            eb, sb = A.FLOAT_SORT[u.kind]
            xb, yb = BitVec("x", eb + sb), BitVec("y", eb + sb)
            x, y = fpBVToFP(xb, FPSort(eb, sb)), fpBVToFP(yb, FPSort(eb, sb))
            c, ins, words = A.FLOAT_COMP[u.op](x, y), [xb, yb], [x, y]
        else:
            w = kind_width(u.kind)
            x, y = BitVec("x", w), BitVec("y", w)
            c, ins, words = (
                A.comparison(u.op, x, y),
                [x, y],
                [encode(u.kind, x), encode(u.kind, y)],
            )
        b = If(c, BitVecVal(1, imm), BitVecVal(0, imm))
        return ins, words, [], ("val", encode("Tagged_immediate", b ^ 1))
    if u.family == "BoolNot":
        # algebraic_rules.queries, PhysEqual: Boolean_not_of_untag is b ^ 1
        b = BitVec("b", imm)
        return (
            [b],
            [encode("Tagged_immediate", b)],
            [Or(b == 0, b == 1)],
            ("val", encode("Tagged_immediate", b ^ 1)),
        )
    raise SetupError(u.uid)


def check_unit(u, fun):
    """-> (verdict, detail, counterexample or None)."""
    try:
        terms, outs, obligations, ret = translate(fun)
    except NotTranslatable as e:
        return "not-translatable", str(e), None
    ins, words, pre, expected = spec(u)
    if len(terms) != len(words):
        return (
            "not-translatable",
            f"{len(terms)} Cmm parameters for {len(words)} arguments",
            None,
        )
    sub = list(zip(terms, words))
    val = [(g, p) for g, t, p in outs if t == "val"]
    raises = {t[1]: g for g, t, p in outs if isinstance(t, tuple) and t[0] == "raise"}
    others = [
        t
        for g, t, p in outs
        if t != "val" and not (isinstance(t, tuple) and t[0] == "raise")
    ]
    if others:
        return "not-translatable", f"outcomes {others} at the top of the function", None
    vg, vv = val[0] if val else (BoolVal(False), BitVecVal(0, WORD))
    if not is_bv(vv) or vv.size() != WORD:
        return "not-translatable", "result is not an int word", None
    if expected[0] == "val":
        claim = And(vg, vv == expected[1])
    else:
        _, zero, r = expected
        dz = raises.get("caml_exn_Division_by_zero", BoolVal(False))
        claim = If(zero, dz, And(vg, vv == r))
    obl = (
        And([Implies(g, c) for g, c, _ in obligations])
        if obligations
        else BoolVal(True)
    )
    goal = substitute(And(claim, obl), *sub)
    s = Solver()
    s.set("timeout", TIMEOUT_MS)
    s.add(*pre)
    s.add(Not(goal))
    r = s.check()
    if r == unsat:
        return "proved", "", None
    if r != sat:
        return "unknown", f"z3: {s.reason_unknown()}", None
    m = s.model()
    cex = {str(v): m.eval(v, model_completion=True) for v in ins}
    cmm_val = m.eval(substitute(vv, *sub), model_completion=True)
    cmm_ok = is_true(m.eval(substitute(vg, *sub), model_completion=True))
    raised = [
        k
        for k, g in raises.items()
        if is_true(m.eval(substitute(g, *sub), model_completion=True))
    ]
    broken = [
        d
        for g, c, d in obligations
        if not is_true(m.eval(substitute(Implies(g, c), *sub), model_completion=True))
    ]
    exp_val = m.eval(expected[-1], model_completion=True)
    return (
        "differs",
        "",
        {
            "inputs": cex,
            "cmm": cmm_val if cmm_ok else None,
            "raised": raised,
            "traps": broken,
            "expected": exp_val,
            "expected_raise": expected[0] == "checked"
            and is_true(m.eval(expected[1], model_completion=True)),
        },
    )


# ------------------------------------------------------------- replaying


def signed(v, w):
    v = v % (1 << w)
    return v - (1 << w) if v >> (w - 1) else v


def ocaml_literal(u, i, val):
    """OCaml expression building argument i of unit u from a z3 value."""
    ty = u.args[i]
    if ty in ("float#", "float32_u"):
        bits = val.as_long()
        if ty == "float#":
            return f"(unbox_float (Int64.float_of_bits ({signed(bits, 64)}L)))"
        return f"(unbox_float32 (Stdlib_stable.Float32.of_bits {signed(bits, 32)}l))"
    v = signed(val.as_long(), val.size())
    lit = f"({v})"
    return {
        "int": lit,
        "int#": f"(int_u_of_int {lit})",
        "int8#": f"(int8_u_of_int {lit})",
        "int16#": f"(int16_u_of_int {lit})",
        "int32_u": f"(unbox_int32 ({v}l))",
        "int64_u": f"(unbox_int64 ({v}L))",
        "nativeint_u": f"(unbox_nativeint ({v}n))",
        "bool": "true" if v else "false",
    }[ty]


HARNESS_PRELUDE = """\
external unbox_float : float -> float# = "%unbox_float"
external unbox_float32 : float32 -> float32_u = "%unbox_float32"
external unbox_int32 : int32 -> int32_u = "%unbox_int32"
external unbox_int64 : int64 -> int64_u = "%unbox_int64"
external unbox_nativeint : nativeint -> nativeint_u = "%unbox_nativeint"
external box_int64 : int64_u -> int64 = "%box_int64"
external box_nativeint : nativeint_u -> nativeint = "%box_nativeint"
external int_u_of_int : int -> int# = "%int#_of_int"
external int8_u_of_int : int -> int8# = "%int8#_of_int"
external int16_u_of_int : int -> int16# = "%int16#_of_int"
external int_of_int_u : int# -> int = "%int_of_int#"
external int_of_int8_u : int8# -> int = "%int_of_int8#"
external int_of_int16_u : int16# -> int = "%int_of_int16#"
external int_of_int32_u : int32_u -> int = "%int_of_int32#"
external int_of_bool : bool -> int = "%identity"
let show_exn f = try f () with Division_by_zero -> print_endline "raise Division_by_zero"
"""

# result type -> (OCaml printing expression, how the printed number reads the word)
SHOW = {
    "int": ("print_endline (string_of_int ({}))", "tagged"),
    "bool": ("print_endline (string_of_int (int_of_bool ({})))", "tagged"),
    "int#": ("print_endline (string_of_int (int_of_int_u ({})))", "low63"),
    "int8#": ("print_endline (string_of_int (int_of_int8_u ({})))", "low63"),
    "int16#": ("print_endline (string_of_int (int_of_int16_u ({})))", "low63"),
    "int32_u": ("print_endline (string_of_int (int_of_int32_u ({})))", "low63"),
    "int64_u": ("print_endline (Int64.to_string (box_int64 ({})))", "word"),
    "nativeint_u": ("print_endline (Nativeint.to_string (box_nativeint ({})))", "word"),
}


def read_word(word, how):
    """The number the harness prints for a result word."""
    if how == "tagged":
        return signed(word >> 1, 63)
    if how == "low63":
        return signed(word, 63)
    return signed(word, 64)


def replay(units_with_cex, flags, ocamlopt, harness_ocamlopt, ocamlc, work):
    """Run each counterexample natively (units compiled by [ocamlopt], the
    harness by [harness_ocamlopt]) and in bytecode ([ocamlc], if any).
    -> {uid: {"native": str, "bytecode": str}}"""
    d = tempfile.mkdtemp(prefix="replay-", dir=work)
    units = [u for u, _ in units_with_cex]
    with open(os.path.join(d, MODULE.lower() + ".ml"), "w") as f:
        f.write(units_source(units))
    lines = [HARNESS_PRELUDE, "let cases = [|"]
    for u, cex in units_with_cex:
        args = " ".join(
            ocaml_literal(u, i, v) for i, v in enumerate(cex["inputs"].values())
        )
        show = SHOW[u.res][0].format(f"{MODULE}.{u.fname} {args}")
        lines.append(f"  (fun () -> show_exn (fun () -> {show}));")
    lines.append("|]")
    lines.append("let () = cases.(int_of_string Sys.argv.(1)) ()")
    with open(os.path.join(d, "replay.ml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    results = {}
    lib = ["-I", "+stdlib_stable", "stdlib_stable.cmxa"]
    run(
        [ocamlopt] + flags + ["-c", MODULE.lower() + ".ml"],
        d,
        "compiling the units for replay",
    )
    hd = os.path.join(d, "harness")
    os.mkdir(hd)
    shutil.copy(os.path.join(d, MODULE.lower() + ".cmi"), hd)  # .cmi only: no inlining
    shutil.copy(os.path.join(d, "replay.ml"), hd)
    run(
        [harness_ocamlopt, "-w", "-58", "-I", "+stdlib_stable", "-c", "replay.ml"],
        hd,
        "compiling the replay harness",
    )
    run(
        [harness_ocamlopt]
        + lib
        + ["-o", "replay.exe", MODULE.lower() + ".cmx", os.path.join(hd, "replay.cmx")],
        d,
        "linking the replay",
    )
    byte = None
    if ocamlc:
        bd = os.path.join(d, "byte")
        os.mkdir(bd)
        for fn in (MODULE.lower() + ".ml", "replay.ml"):
            shutil.copy(os.path.join(d, fn), bd)
        run(
            [
                ocamlc,
                "-I",
                "+stdlib_stable",
                "stdlib_stable.cma",
                "-o",
                "replay.byte",
                MODULE.lower() + ".ml",
                "replay.ml",
            ],
            bd,
            "compiling the bytecode replay",
        )
        ocamlrun = os.path.join(os.path.dirname(ocamlc), "ocamlrun")
        byte = [ocamlrun, os.path.join(bd, "replay.byte")]

    def one(cmd, i):
        # one process per case: a trapping division kills only its own case
        p = subprocess.run(cmd + [str(i)], cwd=d, capture_output=True, text=True)
        if p.returncode < 0:
            return f"nothing (killed by signal {-p.returncode})"
        if p.returncode != 0:
            return f"nothing (exit {p.returncode}: {p.stderr.strip()[:80]})"
        return p.stdout.strip()

    for i, (u, _) in enumerate(units_with_cex):
        results[u.uid] = {"native": one([os.path.join(d, "replay.exe")], i)}
        if byte:
            results[u.uid]["bytecode"] = one(byte, i)
    return results


# ------------------------------------------------- native test vectors

CONVERT = {
    "int": "Int64.to_int v",
    "int#": "int_u_of_int (Int64.to_int v)",
    "int8#": "int8_u_of_int (Int64.to_int v)",
    "int16#": "int16_u_of_int (Int64.to_int v)",
    "int32_u": "unbox_int32 (Int64.to_int32 v)",
    "int64_u": "unbox_int64 v",
    "nativeint_u": "unbox_nativeint (Int64.to_nativeint v)",
    "float#": "unbox_float (Int64.float_of_bits v)",
    "float32_u": "unbox_float32 (Stdlib_stable.Float32.of_bits (Int64.to_int32 v))",
    "bool": "v <> 0L",
}
F64 = [
    0x0,
    0x8000000000000000,
    0x3FF0000000000000,
    0xBFF0000000000000,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000000,
    0x7FF0000000000001,
    0xFFF8000000000001,
    0x0000000000000001,
    0x7FEFFFFFFFFFFFFF,
    0x3FF8000000000000,
]
F32 = [
    0x0,
    0x80000000,
    0x3F800000,
    0xBF800000,
    0x7F800000,
    0xFF800000,
    0x7FC00000,
    0x7F800001,
    0xFFC00001,
    0x00000001,
    0x7F7FFFFF,
    0x3FC00000,
]


def edges(w):
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    pat = signed(int("01" * 32, 2), w)
    return sorted({0, 1, -1, 2, -2, 7, -7, lo, lo + 1, hi, hi - 1, pat})


def vectors(u):
    """Fixed inputs for u, in model-variable order."""
    ins = spec(u)[0]
    if u.family == "FloatComp" or getattr(u, "inner", None) == "FloatComp":
        vals = F64 if u.kind == "Float64" else F32
        return [(a, b) for a in vals for b in vals]
    if u.family == "IntShift":
        w = ins[0].size()
        counts = [
            0,
            1,
            2,
            w - 1,
            w,
            w + 1,
            31,
            32,
            62,
            63,
            64,
            65,
            100,
            -1,
            -64,
            (1 << 62) - 1,
            -(1 << 62),
        ]
        return [(x, n) for x in edges(w) for n in counts]
    if u.family == "BoolNot":
        return [(0,), (1,)]
    if len(ins) == 1:
        return [(x,) for x in edges(ins[0].size())]
    w = ins[0].size()
    pairs = [(x, y) for x in edges(w) for y in edges(w)]
    if u.family == "IntArith" and u.op.startswith(("Div", "Mod")) and not u.safe:
        pairs = [(x, y) for x, y in pairs if y != 0]  # outside the domain
    return pairs


def expected_output(u, ins, values):
    """What the harness must print for these inputs, per the model."""
    _, _, pre, expected = spec(u)
    sub = [(v, BitVecVal(x % (1 << v.size()), v.size())) for v, x in zip(ins, values)]
    if expected[0] == "checked" and is_true(simplify(substitute(expected[1], *sub))):
        return "raise Division_by_zero"
    word = simplify(substitute(expected[-1], *sub)).as_long()
    return str(read_word(word, SHOW.get(u.res, (None, "word"))[1]))


def native_vectors(units, flags, ocamlopt, harness_ocamlopt, work):
    """-> list of (unit, inputs, expected, printed) where they differ, and the count run."""
    d = tempfile.mkdtemp(prefix="vectors-", dir=work)
    with open(os.path.join(d, MODULE.lower() + ".ml"), "w") as f:
        f.write(units_source(units))
    run(
        [ocamlopt] + flags + ["-c", MODULE.lower() + ".ml"],
        d,
        "compiling the units for vectors",
    )
    hd = os.path.join(d, "harness")
    os.mkdir(hd)
    shutil.copy(os.path.join(d, MODULE.lower() + ".cmi"), hd)
    cname = lambda t: "c_" + ident(t.replace("#", "_u"))
    lines = [HARNESS_PRELUDE] + [
        f"let {cname(t)} (v : int64) = {c}" for t, c in CONVERT.items()
    ]
    lines.append("let cases = [|")
    table = []
    for u in units:
        ins = spec(u)[0]
        vs = vectors(u)
        table.append((u, ins, vs))
        call = f"{MODULE}.{u.fname} " + " ".join(
            f"({cname(t)} x{i})" for i, t in enumerate(u.args)
        )
        show = SHOW[u.res][0].format(call)
        data = "; ".join(
            "(" + ", ".join(f"{(val_word(u, i, x))}L" for i, x in enumerate(v)) + ")"
            for v in vs
        )
        pat = "(" + ", ".join(f"x{i}" for i in range(len(u.args))) + ")"
        lines.append(
            f"  (fun () -> Array.iter (fun {pat} -> show_exn (fun () -> {show})) [| {data} |]);"
        )
    lines += ["|]", "let () = cases.(int_of_string Sys.argv.(1)) ()"]
    with open(os.path.join(hd, "vectors.ml"), "w") as f:
        f.write("\n".join(lines) + "\n")
    run(
        [harness_ocamlopt, "-w", "-58", "-I", "+stdlib_stable", "-c", "vectors.ml"],
        hd,
        "compiling the vector harness",
    )
    run(
        [
            harness_ocamlopt,
            "-I",
            "+stdlib_stable",
            "stdlib_stable.cmxa",
            "-o",
            "vectors.exe",
            MODULE.lower() + ".cmx",
            os.path.join(hd, "vectors.cmx"),
        ],
        d,
        "linking the vector harness",
    )
    bad, n = [], 0
    for i, (u, ins, vs) in enumerate(table):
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
            n += 1
            e = expected_output(u, ins, v)
            if e != g:
                bad.append((u, v, e, g))
    return bad, n


def val_word(u, i, x):
    """The int64 literal the harness converts into argument i."""
    if u.family == "FloatComp" or getattr(u, "inner", None) == "FloatComp":
        return signed(x, 64)
    return x


def describe_cex(u, cex):
    def show(v):
        if u.family == "FloatComp" or getattr(u, "inner", None) == "FloatComp":
            return f"0x{v.as_long():0{v.size() // 4}x}"
        return str(signed(v.as_long(), v.size()))

    ins = ", ".join(f"{k}={show(v)}" for k, v in cex["inputs"].items())
    how = SHOW.get(u.res, (None, "word"))[1]

    def out(word, raised):
        if raised:
            return "raise " + raised
        if word is None:
            return "no value"
        return f"{read_word(word.as_long(), how)} (word 0x{word.as_long():016x})"

    exp = out(cex["expected"], "Division_by_zero" if cex["expected_raise"] else None)
    cmm = out(
        cex["cmm"],
        (
            (
                "Division_by_zero"
                if "caml_exn_Division_by_zero" in cex["raised"]
                else ", ".join(cex["raised"])
            )
            if cex["raised"]
            else None
        ),
    )
    if cex["traps"]:  # the value z3 gives a trapping division means nothing
        cmm = "traps (fails: " + ", ".join(cex["traps"]) + ")"
    return f"{ins}: model {exp}, Cmm {cmm}"


# ------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--ocamlopt", required=True, help="the compiler whose lowering is checked"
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
        help="also run every unit natively on fixed inputs and compare with the model (testing)",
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
        else tempfile.mkdtemp(prefix="validate-lowering-")
    )
    os.makedirs(work, exist_ok=True)
    try:
        cfg = run([args.ocamlopt, "-config"], work, "ocamlopt -config")
        arch = re.search(r"^architecture: (\S+)", cfg, re.M).group(1)
        if arch != "amd64" or "flambda2: true" not in cfg:
            raise SetupError(f"needs an amd64 flambda2 compiler (architecture {arch})")
        units = all_units()
        ids = {u.uid for u in units}
        rules = all_rules(args.simplify_dir)
        needed = {}
        for r in rules:
            for uid in rule_units(r):
                if uid not in ids:
                    raise SetupError(f"rule {r.id} needs {uid}, which has no unit")
                needed.setdefault(uid, []).append(r.id)
        if args.only:
            units = [u for u in units if re.search(args.only, u.uid)]
        levels = [l.strip() for l in args.opt.split(",")]
        dumps = {}
        for lv in levels:
            flags = [] if lv == "default" else [lv]
            text, _ = compile_dumps(args.ocamlopt, flags, units, work)
            dumps[lv] = (text, cmm_functions(text))
    except (SetupError, X.Unrecognised) as e:
        print(f"setup error: {e}")
        return 2
    print(
        f"# Cmm lowering against the model of algebraic_rules.py, amd64, levels {', '.join(levels)}"
    )
    print(
        "# verdict per level  unit  OCaml primitive  [flambda2 primitive]  rules relying on it"
    )
    counts, cexs, all_proved = {}, [], set()
    for u in units:
        verdicts, details = [], []
        for lv in levels:
            text, funs = dumps[lv]
            try:
                fun, cname = find_function(funs, u.fname)
                prims = flambda_prims(text, u.fname)
            except SetupError as e:
                verdicts.append("not-translatable")
                details.append(f"{lv}: {e}")
                continue
            bad = [p for p in prims if p not in u.flambda] + [
                p for p in u.flambda[:1] if prims.count(p) != 1
            ]
            if bad and lv == "-Oclassic" and u.flambda[0] in CLASSIC_NO_SIMPLIFY:
                why = CLASSIC_NO_SIMPLIFY[u.flambda[0]]
                if why is not None:
                    verdicts.append("excluded")
                    details.append(f"{lv}: excluded: {why}")
                    continue
                details.append(
                    f"{lv}: flambda2 body has {prims}: Simplify, which makes"
                    f" {u.flambda[0]}, does not run; the Cmm is still checked"
                )
                bad = []
            if bad:
                verdicts.append("wrong-flambda")
                details.append(
                    f"{lv}: flambda2 body has {prims}, expected one {u.flambda[0]}"
                )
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
        if "proved" in verdicts and set(verdicts) <= {"proved", "excluded"}:
            all_proved.add(u.uid)
        n = len(needed.get(u.uid, []))
        print(
            f"{' '.join(f'{v:8}' for v in verdicts)}  {u.uid}  {u.prim}  [{u.flambda[0]}]  {n} rules"
        )
        for d in details:
            print(f"    {d}")
    if cexs:
        harness = args.harness_ocamlopt or args.ocamlopt
        for lv in levels:
            these = [(u, c) for u, l, c in cexs if l == lv]
            if not these:
                continue
            try:
                res = replay(
                    these,
                    [] if lv == "default" else [lv],
                    args.ocamlopt,
                    harness,
                    args.ocamlc,
                    work,
                )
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
                bad, n = native_vectors(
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
                print(f"    {u.uid} {v}: model prints {e}, native printed {g}")
            if bad:
                counts["vectors-differ"] = counts.get("vectors-differ", 0) + len(bad)
    covered = [uid for uid in needed if uid in {u.uid for u in units}]
    print(
        f"# {len(units)} units x {len(levels)} levels: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    )
    print(
        f"# {len(rules)} rules read; they rely on {len(needed)} units, {len(covered)} of them checked here"
    )
    deps = [rule_units(r) for r in rules]
    with_deps = [d for d in deps if d]
    ok = [d for d in with_deps if set(d) <= all_proved]
    print(
        f"# {len(ok)} of the {len(with_deps)} rules that rely on a unit have every such unit proved at every level"
        f" ({len(rules) - len(with_deps)} rules rely on none: Invalid or The_argument)"
    )
    widths_not_run = sorted(
        {(k, w) for k in X.INT_KINDS for w in A.widths(k) if w != kind_width(k)}
    )
    print(
        "# model widths not run (32-bit targets): "
        + ", ".join(f"{k} {w}" for k, w in widths_not_run)
    )
    print(
        f"z3 {get_version_string()}, {time.perf_counter() - t0:.1f} s, work dir {work}",
        file=sys.stderr,
    )
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if set(counts) <= {"proved", "excluded"} else 1


if __name__ == "__main__":
    sys.exit(main())
