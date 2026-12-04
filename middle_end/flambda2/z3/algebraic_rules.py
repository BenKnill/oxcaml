#!/usr/bin/env python3
"""Check flambda2's integer algebraic rewrite rules with z3.

The rules are the rewrites Simplify applies when one operand of a scalar
primitive is a known constant and the other is unknown ("x * 1 -> x"), and
the recovery of "compare x y <op> 0" as "x <op'> y".  extract_rules.py reads
each rule out of simplify_binary_primitive.ml, simplify_unary_primitive.ml
and comparison_result.ml as a tuple (kind, op, side, constant, outcome).
This script turns each tuple into a query using the fixed semantics below
and asks z3 for operand values on which the primitive and its rewrite give
different run-time results.  "ok" means there are none (unsat) at every
width the kind has.  Each output line is: verdict, rule id, the extracted
tuple and, for a rule that fails, z3's counterexample.  Within each family
the rules are listed by id.  A rule id is built from the tuple, not from
where the rule is written (extract_rules.py), so the output, and
algebraic_rules.expect-output, change only when a rule does, not when
unrelated edits move it.  --verbose adds each rule's file:line, for reading
the output against the source; that form is not compared.

Semantics (the run-time behaviour each rewrite must preserve):
  * An integer kind is a bit-vector of its run-time width for each
    Target_system.Machine_width.t: tagged and naked immediates 63 bits
    (Sixty_four), 31 (Thirty_two), 32 (Thirty_two_no_gc_tag_bit);
    int8/16/32/64 their own width; nativeint 64 or 32.
  * Div/Mod are SMT-LIB bvsdiv/bvsrem/bvudiv/bvurem: truncating, the
    remainder has the dividend's sign, min_int / -1 = min_int and
    min_int mod -1 = 0 (Cmm_helpers.make_safe_divmod).  Division by a known 0
    gives Invalid (unreachable: the front end tests the divisor first),
    which is listed but not checked.
  * Shifts follow To_cmm_primitive.binary_int_shift_primitive on a register
    of R = 64 or 32 bits, with the count masked to log2 R bits (wrapping
    hardware, Arch.ocaml_shifts_are_wrapping) and, separately, used whole
    (saturating).
  * Float comparisons are IEEE comparisons (a NaN is unordered).

Usage:
  python3 algebraic_rules.py [--simplify-dir DIR] [--verbose]
  make check-flambda2-z3     # the same, compared with
                             # algebraic_rules.expect-output (check.sh)
Exit status: 0 all rules hold, 1 a rule fails, 2 a rule could not be read
(or two rules have the same id).
"""

import argparse
import os
import sys
import time

from z3 import (
    FP,
    UGE,
    UGT,
    ULE,
    ULT,
    BitVec,
    BitVecVal,
    Extract,
    FPSort,
    If,
    LShR,
    Not,
    Or,
    SignExt,
    Solver,
    SRem,
    UDiv,
    URem,
    ZeroExt,
    fpEQ,
    fpGEQ,
    fpGT,
    fpIsNaN,
    fpLEQ,
    fpLT,
    get_version_string,
    sat,
    unsat,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_rules as X

# Target_system.Machine_width.t -> width of a (tagged or naked) immediate
IMMEDIATE_WIDTH = {"Sixty_four": 63, "Thirty_two": 31, "Thirty_two_no_gc_tag_bit": 32}


def width(kind, machine_width):
    imm = IMMEDIATE_WIDTH[machine_width]
    return {
        "Tagged_immediate": imm,
        "Naked_immediate": imm,
        "Naked_int8": 8,
        "Naked_int16": 16,
        "Naked_int32": 32,
        "Naked_int64": 64,
        "Naked_nativeint": 64 if machine_width == "Sixty_four" else 32,
    }[kind]


def widths(kind):
    return sorted({width(kind, mw) for mw in IMMEDIATE_WIDTH}, reverse=True)


# ------------------------------------------------------------- semantics

INT_OP = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "Div Signed": lambda a, b: a / b,  # bvsdiv
    "Div Unsigned": UDiv,
    "Mod Signed": SRem,
    "Mod Unsigned": URem,
    "And": lambda a, b: a & b,
    "Or": lambda a, b: a | b,
    "Xor": lambda a, b: a ^ b,
}
CONST = {"zero": 0, "one": 1, "minus_one": -1}


def known(const, w, name="c"):
    """The known operand: a value, or (for an arm that applies to every
    constant not tested before it) a variable with those values excluded."""
    if isinstance(const, tuple):
        c = BitVec(name, w)
        return c, [c != CONST[t] for t in const[1:]]
    return BitVecVal(CONST[const], w), []


def int_outcome(outcome, x):
    """The term Binary_arith_like builds for an outcome; x = the other side."""
    w = x.size()
    name = outcome[0]
    if name == "The_other_side":
        return x
    if name == "Exactly":
        return BitVecVal(CONST[outcome[1]], w)
    if name == "Negation_of_the_other_side":  # Binary (Int_arith (k, Sub), zero, x)
        return BitVecVal(0, w) - x
    if name == "Bitwise_not_of_the_other_side":  # Unary (Int_arith (k, Not), x)
        return ~x
    raise ValueError(f"no integer meaning for outcome {outcome}")


def sext(x, to):
    return SignExt(to - x.size(), x) if to > x.size() else x


def zext(x, to):
    return ZeroExt(to - x.size(), x) if to > x.size() else x


def low(x, w):
    return Extract(w - 1, 0, x) if x.size() > w else x


def run_time_shift(kind, op, x, n, R, masked):
    """[x op n] as lowered by To_cmm_primitive.binary_int_shift_primitive on
    an R-bit register.  x has the kind's width; n (the count, a naked
    immediate) has R-1 bits.  masked: only the count's low log2 R bits are
    used; otherwise the whole count is (shifting by >= R gives 0 or sign)."""
    count = sext(n, R)
    if masked:
        lg = (R - 1).bit_length()
        count = zext(Extract(lg - 1, 0, count), R)
    if kind == "Tagged_immediate":
        a = sext(x, R) * 2 + 1  # the tagged word
        r = {
            "Lsl": lambda: ((a - 1) << count) + 1,  # lsl_int_caml_raw
            "Lsr": lambda: LShR(a, count) | 1,  # lsr_int_caml_raw
            "Asr": lambda: (a >> count) | 1,  # asr_int_caml_raw
        }[op]()
        return low(r >> 1, x.size())  # untag
    r = {
        "Lsl": lambda: sext(x, R) << count,  # on a nativeint, cast back
        "Asr": lambda: sext(x, R) >> count,  # sign-extended operand
        "Lsr": lambda: LShR(zext(x, R), count),  # zero-extended operand
    }[op]()
    return low(r, x.size())


# (register width, value width) on 64-bit and 32-bit targets
SHIFT_TARGETS = {
    "Tagged_immediate": [(64, 63), (32, 31)],
    "Naked_immediate": [(64, 63), (32, 31)],
    "Naked_int8": [(64, 8), (32, 8)],
    "Naked_int16": [(64, 16), (32, 16)],
    "Naked_int32": [(64, 32), (32, 32)],
    "Naked_int64": [(64, 64)],
    "Naked_nativeint": [(64, 64), (32, 32)],
}


def comparison(op, a, b):
    """op: 'Eq', 'Neq' or e.g. 'Lt Signed'."""
    name, _, signedness = op.partition(" ")
    if name in ("Eq", "Neq"):
        return (a == b) if name == "Eq" else (a != b)
    signed = signedness == "Signed"
    return {
        "Lt": lambda: a < b if signed else ULT(a, b),
        "Gt": lambda: a > b if signed else UGT(a, b),
        "Le": lambda: a <= b if signed else ULE(a, b),
        "Ge": lambda: a >= b if signed else UGE(a, b),
    }[name]()


def compare3(x, y, signedness, tw):
    """Tag_immediate (Int_comp (kind, Yielding_int_like_compare_functions s)):
    -1, 0 or 1 as a tagged integer of width tw."""
    lt = x < y if signedness == "Signed" else ULT(x, y)
    return If(lt, BitVecVal(-1, tw), If(x == y, BitVecVal(0, tw), BitVecVal(1, tw)))


FLOAT_SORT = {"Float64": (11, 53), "Float32": (8, 24)}
FLOAT_COMP = {
    "Eq": fpEQ,
    "Neq": lambda a, b: Not(fpEQ(a, b)),
    "Lt": fpLT,
    "Gt": fpGT,
    "Le": fpLEQ,
    "Ge": fpGEQ,
}


# ----------------------------------------------------- one query per rule


def queries(rule):
    """(label, claim, assumptions...) for each width the rule runs at."""
    family = rule.id.split(".")[0]
    if family == "IntArith":
        for w in widths(rule.kind):
            x = BitVec("x", w)
            k, pre = known(rule.const, w)
            a, b = (x, k) if rule.side == "rhs_known" else (k, x)
            yield (
                f"width {w}",
                INT_OP[rule.op](a, b) == int_outcome(rule.outcome, x),
                *pre,
            )
    elif family == "IntShift":
        for R, w in SHIFT_TARGETS[rule.kind]:
            for masked in (True, False):
                x, n = BitVec("x", w), BitVec("n", R - 1)
                if rule.side == "rhs_known":  # x shift k
                    k, pre = known(rule.const, R - 1)
                    result = run_time_shift(rule.kind, rule.op, x, k, R, masked)
                else:  # k shift n
                    k, pre = known(rule.const, w)
                    result = run_time_shift(rule.kind, rule.op, k, n, R, masked)
                label = (
                    f"register {R}, width {w}, count {'masked' if masked else 'whole'}"
                )
                yield (label, result == int_outcome(rule.outcome, x), *pre)
    elif family == "FloatComp":
        eb, sb = FLOAT_SORT[rule.kind]
        x, nan = FP("x", FPSort(eb, sb)), FP("nan", FPSort(eb, sb))
        a, b = (x, nan) if rule.side == "rhs_known" else (nan, x)
        expected = {"true": True, "false": False}[rule.outcome[1]]
        yield (
            "every x, every NaN",
            FLOAT_COMP[rule.op](a, b) == expected,
            fpIsNaN(nan),
        )
    elif family == "PhysEqual":
        for mw, tw in IMMEDIATE_WIDTH.items():
            b = BitVec("b", tw)  # untagged value of the boolean, 0 or 1
            k = BitVecVal(1 if rule.const == "true" else 0, tw)
            test = (b == k) if rule.op == "Eq" else (b != k)
            result = If(test, BitVecVal(1, tw), BitVecVal(0, tw))
            rewritten = {"Untag": b, "Boolean_not_of_untag": b ^ 1}[rule.outcome[0]]
            yield (mw, result == rewritten, Or(b == 0, b == 1))
    elif family == "CompareRecovery":
        _, _, op = rule.op.partition(" ")
        signedness = rule.const.split()[1]
        for mw, tw in IMMEDIATE_WIDTH.items():
            w = width(rule.kind, mw)
            x, y, zero = BitVec("x", w), BitVec("y", w), BitVecVal(0, tw)
            c = compare3(x, y, signedness, tw)
            a, b = (c, zero) if rule.side == "c_op_0" else (zero, c)
            yield (mw, comparison(op, a, b) == comparison(rule.outcome[1], x, y))
    else:
        raise ValueError(rule.id)


def check(rule):
    """-> (verdict, detail)."""
    if rule.outcome[0] == "Invalid":
        return "n/a", "Invalid: unreachable code, not a value to check"
    if rule.outcome[0] == "The_argument":
        return "ok", "returns its argument: nothing to check"
    for label, claim, *assumptions in queries(rule):
        s = Solver()
        s.add(*assumptions)
        s.add(Not(claim))
        r = s.check()
        if r == sat:
            return "FAIL", f"{label}: counterexample {s.model()}"
        if r != unsat:
            return "FAIL", f"{label}: z3 says {r} ({s.reason_unknown()})"
    return "ok", ""


def show(value):
    if isinstance(value, tuple):
        return value[0] if len(value) == 1 else " ".join(map(str, value))
    return str(value)


FAMILIES = [
    ("Int_ops_for_binary_arith: op_lhs_unknown / op_rhs_unknown", X.int_arith_rules),
    ("Int_ops_for_binary_shift: op_lhs_unknown / op_rhs_unknown", X.int_shift_rules),
    (
        "Comparison_result.convert_result_compared_to_tagged_zero",
        X.compare_recovery_rules,
    ),
    ("simplify_phys_equal: a boolean against a known boolean", X.phys_equal_bool_rules),
    (
        "Float_ops_for_binary_comp_gen: comparison with a known NaN",
        X.float_comp_nan_rules,
    ),
    ("Make_simplify_int_conv: Num_conv with src = dst", X.num_conv_identity_rules),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--simplify-dir", default=X.SIMPLIFY_DIR)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="also print each rule's file:line (not the compared form)",
    )
    args = parser.parse_args()
    start, counts = time.perf_counter(), {"ok": 0, "FAIL": 0, "n/a": 0}
    try:
        families = [(title, extract(args.simplify_dir)) for title, extract in FAMILIES]
        # Every outcome built in simplify_binary_primitive.ml must be on a rule
        # read here or on a float identity (checked by float_annotations.py).
        read = [r for _, rules in families for r in rules]
        X.check_ids(read)
        read += X.float_arith_rules(args.simplify_dir)
        unread = X.unread_outcome_sites(read, args.simplify_dir)
    except X.Unrecognised as e:
        print(f"cannot read the rules: {e}")
        return 2
    if unread:
        print(f"cannot read the rules: {X.BINARY} builds outcomes at lines {unread}")
        return 2
    where = "  file:line" if args.verbose else ""
    print(f"# verdict  rule id{where}  (kind, op, side, known constant, outcome)")
    for title, rules in families:
        print(f"# {title}")
        for rule in sorted(rules, key=lambda r: r.id):
            verdict, detail = check(rule)
            counts[verdict] += 1
            const, outcome = show(rule.const), show(rule.outcome)
            fields = f"{rule.kind}, {rule.op}, {rule.side}, {const}, {outcome}"
            where = f"  {rule.file}:{rule.line}" if args.verbose else ""
            line = f"{verdict:4} {rule.id}{where}  ({fields})"
            print(line + (f"  {detail}" if detail else ""))
    print(f"# every outcome built in {X.BINARY} is on a rule read")
    total = sum(counts.values())
    ok, fail, na = counts["ok"], counts["FAIL"], counts["n/a"]
    print(f"# {total} rules: {ok} ok, {fail} FAIL, {na} n/a")
    elapsed = time.perf_counter() - start
    print(f"z3 {get_version_string()}, {elapsed:.1f} s", file=sys.stderr)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
