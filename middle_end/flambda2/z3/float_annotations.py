#!/usr/bin/env python3
"""Check the [@z3 check_float_binary_*] annotations in simplify_binary_primitive.ml.

  [@z3 check_float_binary_neutral `Op c `Right]    claims  x op c = x
  [@z3 check_float_binary_neutral `Op c `Left]     claims  c op x = x
  [@z3 check_float_binary_opposite `Op c `Right]   claims  x op c = -x
  [@z3 check_float_binary_opposite `Op c `Left]    claims  c op x = -x

extract_rules.py reads the float identities of Float_ops_for_binary_arith_gen
from the code, with the annotations on each rule's outcome.  For each rule and
each width the functor is applied at (Float64, Float32), this script checks
that the annotation says what the code does, then checks the rule.  Any
annotation in the file that is not on such a rule is checked as written, so
new annotations are picked up either way.

There are two notions of "=", and they give different answers:

  value  IEEE value equality, as in SMT-LIB's FloatingPoint theory: there is
         a single NaN, and +0 and -0 differ.
  bits   equality of bit patterns, with x86-64 SSE NaN propagation: mulsd /
         divsd (ss) with a NaN operand x and a non-NaN constant return x with
         its quiet bit set, sign and payload kept; negation (xorpd / xorps
         with the sign mask) flips only the sign bit.

The comment above the rules asks for the second ("we restrict identities on
floating-point numbers to those that preserve the _bit pattern_").  oxcaml
issue #8083 reports the NaN inputs on which the rules differ from the
machine; a comment there proposes specifying that operations which inspect
the bits of a NaN return nondeterministic answers, under which the first
notion is the one that matters.  This script reports both and does not
choose between them.

The output names each rule by its id (extract_rules.py) and each annotation
by its text, not by file and line, so float_annotations.expect-output changes
only when a rule or an annotation does.  --verbose adds file:line, for
reading the output against the source; that form is not compared.

Usage:
  python3 float_annotations.py [--equality value|bits|both] [--simplify-dir DIR]
                               [--verbose]
  make check-flambda2-z3     # this and algebraic_rules.py, against the
                             # .expect-output files (see check.sh)
Exit status: 1 if an annotation disagrees with its rule, or, with --equality
value or bits, if a rule fails under that notion; 2 if the source could not be
read (or two rules have the same id).  With --equality both (the default)
failures are reported only.
"""

import argparse
import os
import re
import sys
import time

from z3 import (
    FP,
    RNE,
    And,
    BitVec,
    BitVecVal,
    Extract,
    FPSort,
    FPVal,
    If,
    Not,
    Or,
    Solver,
    fpAdd,
    fpBVToFP,
    fpDiv,
    fpMul,
    fpSub,
    fpToIEEEBV,
    get_version_string,
    sat,
    unknown,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_rules as X

FLOAT_SORT = {"Float64": (11, 53), "Float32": (8, 24)}
FLOAT_OP = {"Add": fpAdd, "Sub": fpSub, "Mul": fpMul, "Div": fpDiv}
CONST = {"zero": 0.0, "one": 1.0, "minus_one": -1.0}
# rule outcome -> annotation claim; rule side -> annotation side
CLAIM = {"The_other_side": "neutral", "Float_negation_of_the_other_side": "opposite"}
SIDE = {"rhs_known": "Right", "lhs_known": "Left"}
ANNOTATION = re.compile(
    r"check_float_binary_(neutral|opposite) `(Add|Sub|Mul|Div) "
    r"\(?(-?[0-9][0-9_]*\.[0-9_]*)\)? `(Left|Right)"
)


def parse_annotation(text):
    """-> (claim, op, constant, side), or None if [text] is not one of ours."""
    m = ANNOTATION.fullmatch(text)
    if not m:
        return None
    claim, op, c, side = m.groups()
    return claim, op, float(c.replace("_", "")), side


def describe(claim, op, c, side):
    sym = {"Add": "+.", "Sub": "-.", "Mul": "*.", "Div": "/."}[op]
    c = f"({c})" if str(c).startswith("-") else c
    lhs = f"x {sym} {c}" if side == "Right" else f"{c} {sym} x"
    return f"{lhs} = {'x' if claim == 'neutral' else '-. x'}"


def hexbits(v, n):
    return f"0x{v:0{n // 4}x}"


def solve(*constraints):
    """A model of [constraints], or None if they are unsatisfiable."""
    s = Solver()
    s.add(*constraints)
    r = s.check()
    if r == unknown:
        raise RuntimeError(f"z3 returned unknown: {s.reason_unknown()}")
    return s.model() if r == sat else None


def check_value(claim, op, c, side, width):
    eb, sb = FLOAT_SORT[width]
    x, k = FP("x", FPSort(eb, sb)), FPVal(c, FPSort(eb, sb))
    result = FLOAT_OP[op](RNE(), x, k) if side == "Right" else FLOAT_OP[op](RNE(), k, x)
    m = solve(Not(result == (x if claim == "neutral" else -x)))  # SMT-LIB '='
    if m is None:
        return True, "holds"
    bits = m.eval(fpToIEEEBV(x), model_completion=True).as_long()
    return False, f"FAILS for x = {hexbits(bits, eb + sb)}"


def check_bits(claim, op, c, side, width):
    eb, sb = FLOAT_SORT[width]
    n = eb + sb
    S = FPSort(eb, sb)
    xb = BitVec("x", n)
    x, k = fpBVToFP(xb, S), FPVal(c, S)
    value = FLOAT_OP[op](RNE(), x, k) if side == "Right" else FLOAT_OP[op](RNE(), k, x)
    exponent, mantissa = Extract(n - 2, sb - 1, xb), Extract(sb - 2, 0, xb)
    is_nan = And(exponent == BitVecVal(-1, eb), mantissa != 0)
    is_snan = And(is_nan, Extract(sb - 2, sb - 2, xb) == 0)
    quiet, sign = BitVecVal(1 << (sb - 2), n), BitVecVal(1 << (n - 1), n)
    # A non-NaN result has one encoding, named by r.  (If a non-NaN x gave a
    # NaN, r could be any NaN and the check fails: no hardware NaN is assumed.)
    r = BitVec("r", n)
    defined = Or(is_nan, fpBVToFP(r, S) == value)
    run_time = If(is_nan, xb | quiet, r)
    rewrite = xb if claim == "neutral" else xb ^ sign

    def counterexample(*extra):
        return solve(defined, run_time != rewrite, *extra)

    if counterexample() is None:
        return True, "holds"
    # Report a canonical NaN when one is a counterexample, so the output does
    # not depend on the z3 version.
    exponent_ones = ((1 << eb) - 1) << (sb - 1)
    candidates = [
        (exponent_ones | (1 << (sb - 2)), "quiet NaN"),
        (exponent_ones | 1, "signalling NaN"),
    ]
    m, what = None, None
    for cand, name in candidates:
        m = counterexample(xb == cand)
        if m is not None:
            what = name
            break
    if m is None:
        m, what = counterexample(), "z3's choice"

    def ev(t):
        return hexbits(m.eval(t, model_completion=True).as_long(), n)

    if counterexample(Not(is_snan)) is None:
        scope = "holds unless x is a signalling NaN"
    elif counterexample(Not(is_nan)) is None:
        scope = "holds unless x is a NaN"
    else:
        scope = "fails for some non-NaN x too"
    return False, (
        f"FAILS for x = {ev(xb)} ({what}): run time {ev(run_time)}, "
        f"rewrite {ev(rewrite)}; {scope}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--equality", choices=("value", "bits", "both"), default="both")
    parser.add_argument("--simplify-dir", default=X.SIMPLIFY_DIR)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="also print file:line of rules and annotations (not the compared form)",
    )
    args = parser.parse_args()
    modes = ("value", "bits") if args.equality == "both" else (args.equality,)
    checks = {"value": check_value, "bits": check_bits}
    start = time.perf_counter()
    try:
        rules = X.float_arith_rules(args.simplify_dir)
        X.check_ids(rules)
        src = X.Source(args.simplify_dir, X.BINARY)
    except X.Unrecognised as e:
        print(f"cannot read the rules: {e}")
        return 2
    everywhere = [
        (src.line(a.start()), X.normalize(a.group(1)))
        for a in re.finditer(X.ANNOTATION, src.code)
    ]
    for line, text in everywhere:
        if parse_annotation(text) is None and text.startswith("check_float"):
            where = f"{src.name}:{line}"
            print(f"cannot read the annotation at {where}: [@z3 {text}]")
            return 2
    ours = [(line, text) for line, text in everywhere if parse_annotation(text)]
    widths = sorted({r.kind for r in rules}, key=list(FLOAT_SORT).index)
    tally = {m: [0, 0] for m in modes}  # holds, fails
    mismatches, attached = 0, set()

    def at(file, line):
        return f" {file}:{line}" if args.verbose else ""

    for rule in sorted(rules, key=lambda r: r.id):
        c = rule.const if isinstance(rule.const, float) else CONST.get(rule.const)
        claim = (CLAIM.get(rule.outcome[0]), rule.op, c, SIDE[rule.side])
        print(
            f"{rule.id}{at(rule.file, rule.line)}  "
            f"({rule.kind}, {rule.op}, {rule.side}, {rule.const}, {rule.outcome[0]})"
        )
        mine = [
            (line, text)
            for line, text in rule.annotations
            if parse_annotation(text) and parse_annotation(text)[3] == claim[3]
        ]
        attached.update(line for line, _ in rule.annotations)
        if not mine:
            print("  annotation: none on this rule")
        for line, text in mine:
            agrees = parse_annotation(text) == claim
            mismatches += not agrees
            verdict = (
                "matches the rule"
                if agrees
                else f"DOES NOT MATCH the rule ({describe(*claim)})"
            )
            print(f"  annotation{at(src.name, line)} [@z3 {text}]: {verdict}")
        for mode in modes:
            ok, detail = checks[mode](*claim, rule.kind)
            tally[mode][0 if ok else 1] += 1
            print(f"  {mode + ':':6} {describe(*claim)}: {detail}")
    for line, text in ours:
        if line in attached:
            continue
        claim = parse_annotation(text)
        print(
            f"annotation{at(src.name, line)} [@z3 {text}]: "
            "not on a rule extract_rules.py read"
        )
        for width in widths:
            for mode in modes:
                ok, detail = checks[mode](*claim, width)
                tally[mode][0 if ok else 1] += 1
                print(f"  {mode + ':':6} {width} {describe(*claim)}: {detail}")
    print(
        f"# {len(rules)} rules ({', '.join(widths)}), {len(ours)} annotations, "
        f"{mismatches} annotation(s) disagreeing with their rule"
    )
    for mode in modes:
        name = {"value": "value equality", "bits": "bit-exact"}[mode]
        print(f"# {name}: {tally[mode][0]} hold, {tally[mode][1]} fail")
    print(
        f"z3 {get_version_string()}, {time.perf_counter() - start:.1f} s",
        file=sys.stderr,
    )
    if mismatches:
        return 1
    if args.equality != "both" and tally[args.equality][1]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
