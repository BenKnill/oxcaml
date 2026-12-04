"""Read flambda2's algebraic rewrite rules out of the OCaml source.

Shared by algebraic_rules.py and float_annotations.py.  Each rule comes back
as a Rule: (kind, op, side, const, outcome), its file and line, and any
[@z3 ...] annotations on its outcome.  The rules are written as match arms
whose bodies are chains of

    if <operand> = <constant> then <outcome> else ...

and the extraction understands only those shapes.  Anything else (an
unexpected pattern, condition or outcome) raises Unrecognised with the file
and line, so a rule written in a new shape stops the check instead of being
skipped.  Nothing here lists which rules exist; the tables below only say
which kind or constant an OCaml name stands for.

Rule ids.  A rule's id is built from its tuple alone, e.g.
IntArith.Naked_int32.Mul.rhs_known.minus_one, never from where it is
written, so it does not change when unrelated code moves the rule to another
line.  check_ids makes sure no two rules share an id.  The file and line are
kept on the Rule for --verbose output and error messages only.
"""

import os
import re
from collections import namedtuple

SIMPLIFY_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "simplify"
)

Rule = namedtuple("Rule", "id file line kind op side const outcome annotations")


class Unrecognised(Exception):
    pass


# Number_adjuncts module -> kind
ADJUNCT_KIND = {
    "For_tagged_immediates": "Tagged_immediate",
    "For_naked_immediates": "Naked_immediate",
    "For_int8s": "Naked_int8",
    "For_int16s": "Naked_int16",
    "For_int32s": "Naked_int32",
    "For_int64s": "Naked_int64",
    "For_nativeints": "Naked_nativeint",
    "For_floats": "Naked_float",
    "For_float32s": "Naked_float32",
}
INT_KINDS = list(ADJUNCT_KIND.values())[:7]  # Flambda_kind.Standard_int.t
FLOAT_MODULE_WIDTH = {
    "Float_by_bit_pattern": "Float64",
    "Float32_by_bit_pattern": "Float32",
}
# In op_lhs_unknown the right-hand side is the known one, and vice versa.
SIDE_OF = {"rhs": "rhs_known", "lhs": "lhs_known"}


def strip_comments(text):
    """Blank out comments (nested) and string literals; keep line structure."""
    out, i, n, depth, in_string = [], 0, len(text), 0, False

    def blank(s):
        return "".join("\n" if ch == "\n" else " " for ch in s)

    while i < n:
        if in_string:
            j = i + 2 if text[i] == "\\" else i + 1
            in_string = text[i] != '"'
            out.append(blank(text[i:j]))
            i = j
        elif text.startswith("(*", i):
            depth, i = depth + 1, i + 2
            out.append("  ")
        elif depth and text.startswith("*)", i):
            depth, i = depth - 1, i + 2
            out.append("  ")
        elif text[i] == '"':
            in_string, i = True, i + 1  # strings inside comments are lexed too
            out.append(" ")
        elif text[i] == "'" and text[i + 2 : i + 3] == "'":
            out.append(" " + blank(text[i + 1]) + " ")  # a char literal
            i += 3
        else:
            out.append(blank(text[i]) if depth else text[i])
            i += 1
    return "".join(out)


def normalize(text):
    return " ".join(text.split())


class Source:
    def __init__(self, simplify_dir, name):
        self.name = name
        with open(os.path.join(simplify_dir, name)) as f:
            self.code = strip_comments(f.read())

    def line(self, offset):
        return self.code.count("\n", 0, offset) + 1

    def fail(self, offset, what):
        raise Unrecognised(f"{self.name}:{self.line(offset)}: unrecognised {what}")

    def search(self, regex, start=0, end=None):
        end = len(self.code) if end is None else end
        m = re.compile(regex, re.MULTILINE | re.DOTALL).search(self.code, start, end)
        if not m:
            self.fail(start, f"source: no match for {regex!r}")
        return m

    def block(self, header, start=0, end=None):
        """(start, end) of the definition whose first line matches [header]:
        up to the next line, indented no deeper, that starts a definition."""
        end = len(self.code) if end is None else end
        m = self.search(header, start, end)
        bol = self.code.rfind("\n", 0, m.start()) + 1
        indent = len(self.code[bol : m.start()]) - len(
            self.code[bol : m.start()].lstrip(" ")
        )
        definition = rf"^ {{0,{indent}}}((let|module|and|type)\b|end *$)"
        stop = re.compile(definition, re.MULTILINE)
        nxt = stop.search(self.code, self.code.find("\n", m.start()) + 1, end)
        return m.start(), (nxt.start() if nxt else end)

    def arms(self, scrutinee, start, end):
        """Arms of [match <scrutinee> with] in [start, end), as (pattern,
        body_start, body_end).  An arm runs to the next "| " at the same
        indentation, or to the first line indented less."""
        m = self.search(r"\bmatch\s+" + scrutinee + r"\s+with\b", start, end)
        first = self.search(r"^( *)\| ", m.end(), end)
        indent, bars, stop = len(first.group(1)), [], end
        for ln in re.compile(r"^( *)(\S.*)$", re.MULTILINE).finditer(
            self.code, first.start(), end
        ):
            depth = len(ln.group(1))
            if depth < indent:
                stop = ln.start()
                break
            if depth == indent and ln.group(2).startswith("| "):
                bars.append(ln.start() + indent + 2)
        ends = [self.code.rfind("\n", 0, b) for b in bars[1:]] + [stop]
        return [self._split_arm(b, e) for b, e in zip(bars, ends, strict=True)]

    def _split_arm(self, start, end):
        level = 0
        for i in range(start, end):
            level += (self.code[i] == "(") - (self.code[i] == ")")
            if level == 0 and self.code.startswith("->", i):
                return normalize(self.code[start:i]), i + 2, end
        self.fail(start, "match arm (no ->)")

    def if_chain(self, start, end):
        """'if c1 then o1 else if c2 then o2 else o' ->
        ([(c1, offset of c1, o1, offset of o1), ...], (o, offset of o))."""
        text = self.code[start:end]
        keys = list(re.finditer(r"\b(if|then|else)\b", text))
        if [k.group(1) for k in keys] != ["if", "then", "else"] * (len(keys) // 3):
            self.fail(start, f"arm body {normalize(text)!r}")
        branches, prev = [], 0
        for i in range(0, len(keys), 3):
            if text[prev : keys[i].start()].strip():
                self.fail(start + prev, f"arm body {normalize(text)!r}")
            cond = text[keys[i].end() : keys[i + 1].start()]
            cond_at = start + keys[i].end() + len(cond) - len(cond.lstrip())
            out = text[keys[i + 1].end() : keys[i + 2].start()]
            at = start + keys[i + 1].end() + len(out) - len(out.lstrip())
            branches.append((normalize(cond), cond_at, out.lstrip(), at))
            prev = keys[i + 2].end()
        final = text[prev:]
        return branches, (
            final.lstrip(),
            start + prev + len(final) - len(final.lstrip()),
        )


# ------------------------------------------------------------------ patterns

SIGNEDNESS_VARIABLE_CTORS = ("Div", "Mod")  # Div of signed_or_unsigned, ...


def expand_pattern(src, offset, pattern):
    """'Div signedness' -> [('Div Signed', {'signedness': 'Signed'}),
    ('Div Unsigned', {...})]; 'Lsl | Lsr' -> [('Lsl', {}), ('Lsr', {})];
    'Lt ()' -> [('Lt', {})]; 'Div (Signed | Unsigned)' -> both."""
    alts, level, cur = [], 0, ""
    for ch in pattern + "|":
        level += (ch == "(") - (ch == ")")
        if ch == "|" and level == 0:
            alts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    result = []
    for alt in alts:
        m = re.fullmatch(
            r"([A-Z]\w*)(?: (\(\)|\w+|\(([A-Z]\w*(?: \| [A-Z]\w*)*)\)))?", alt
        )
        if not m:
            src.fail(offset, f"pattern {alt!r}")
        ctor, arg, ors = m.groups()
        if arg is None or arg == "()":
            result.append((ctor, {}))
        elif ors:
            result += [(f"{ctor} {a}", {}) for a in ors.split(" | ")]
        elif arg[0].isupper():
            result.append((f"{ctor} {arg}", {}))
        elif ctor in SIGNEDNESS_VARIABLE_CTORS:
            result += [(f"{ctor} {s}", {arg: s}) for s in ("Signed", "Unsigned")]
        else:
            result.append((ctor, {}))  # e.g. Yielding_bool op
    return result


# ---------------------------------------------------------------- conditions

INT_CONST = r"\((?:Num|O)\.(zero|one|minus_one) machine_width\)"
FLOAT_CONST = (
    r"F\.(zero|one|minus_one)|\(F\.create (-?[0-9][0-9_]*\.[0-9_]*(?:e-?[0-9]+)?)\)"
)


def condition(src, offset, cond):
    """-> (tested variable, constant, {variable: required value})."""
    m = re.fullmatch(
        r"(?:Num|O)\.equal (\w+) "
        + INT_CONST
        + r"(?: && match (\w+) with Signed -> true \| Unsigned -> false)?",
        cond,
    )
    if m:
        return m.group(1), m.group(2), ({m.group(3): "Signed"} if m.group(3) else {})
    m = re.fullmatch(r"F\.equal (\w+) (?:" + FLOAT_CONST + ")", cond)
    if m:
        return m.group(1), m.group(2) or float(m.group(3).replace("_", "")), {}
    m = re.fullmatch(r"F\.is_any_nan (\w+)", cond)
    if m:
        return m.group(1), "nan", {}
    src.fail(offset, f"condition {cond!r}")


# ------------------------------------------------------------------ outcomes

ANNOTATION = r"\[@z3 ([^\]]*)\]"
OUTCOME_FORMS = [
    (
        r"The_other_side|Negation_of_the_other_side|Invalid|Cannot_simplify",
        lambda m: (m.group(0),),
    ),
    (
        r"Bitwise_not_of_the_other_side I\.standard_int_kind",
        lambda m: ("Bitwise_not_of_the_other_side",),
    ),
    (
        r"Float_negation_of_the_other_side FP\.width",
        lambda m: ("Float_negation_of_the_other_side",),
    ),
    (r"Exactly " + INT_CONST, lambda m: ("Exactly", m.group(1))),
    (
        r"Exactly \(Target_ocaml_int\.bool_(true|false) machine_width\)",
        lambda m: ("Exactly", m.group(1)),
    ),
    (
        r"symmetric_op_one_side_unknown(?: ~machine_width)? (\w+) ~this_side:(\w+)",
        lambda m: ("symmetric", m.group(1), m.group(2)),
    ),
    (
        r"result_of_comparison_with_nan (?:op ~machine_width|~machine_width op)",
        lambda m: ("nan_table",),
    ),
]


def outcome(src, offset, text):
    """-> (outcome tuple, [(line, annotation text)])."""
    annotations = [
        (src.line(offset + a.start()), normalize(a.group(1)))
        for a in re.finditer(ANNOTATION, text)
    ]
    text = normalize(re.sub(ANNOTATION, "", text))
    for regex, build in OUTCOME_FORMS:
        m = re.fullmatch(regex, text)
        if m:
            return build(m), annotations
    src.fail(offset, f"outcome {text!r}")


# ------------------------------------------------------- one-side functions


Arm = namedtuple("Arm", "src family kinds op env side symmetric nan_table")


def one_side_rules(src, functor, family, kinds, nan_table=None):
    """Rules of [op_lhs_unknown] (rhs known) and [op_rhs_unknown] (lhs known)
    in the functor whose header matches [functor]."""
    f_start, f_end = src.block(functor)
    symmetric = {}
    if "let symmetric_op_one_side_unknown" in src.code[f_start:f_end]:
        s, e = src.block(r"^ *let symmetric_op_one_side_unknown\b", f_start, f_end)
        symmetric = {pattern: (b, be) for pattern, b, be in src.arms("op", s, e)}
    rules = []
    for fn, var in (("op_lhs_unknown", "rhs"), ("op_rhs_unknown", "lhs")):
        s, e = src.block(r"^ *let " + fn + r"\b", f_start, f_end)
        for pattern, b, be in src.arms("op", s, e):
            for op, env in expand_pattern(src, b, pattern):
                side = SIDE_OF[var]
                arm = Arm(src, family, kinds, op, env, side, symmetric, nan_table)
                rules += arm_rules(arm, var, b, be)
    return rules


def arm_rules(arm, var, start, end):
    src = arm.src
    branches, (final, final_at) = src.if_chain(start, end)
    if not branches:
        out, _ = outcome(src, final_at, final)
        if out[0] == "symmetric":  # delegated to symmetric_op_one_side_unknown
            if out[2] != var or out[1] not in arm.symmetric:
                src.fail(final_at, f"delegation {out}")
            return arm_rules(arm, "this_side", *arm.symmetric[out[1]])
    rules, tested = [], []
    for cond, cond_at, out_text, at in branches:
        tested_var, const, needs = condition(src, cond_at, cond)
        if tested_var != var:
            src.fail(cond_at, f"condition on {tested_var} (expected {var})")
        if any(arm.env.get(v) != value for v, value in needs.items()):
            continue  # e.g. "&& signedness = Signed" on the Unsigned instance
        tested.append(const)
        out, annotations = outcome(src, at, out_text)
        rules += make_rules(arm, const, out, annotations, at)
    out, annotations = outcome(src, final_at, final)
    if out[0] != "Cannot_simplify":  # applies to every other constant
        other = ("other than",) + tuple(tested)
        rules += make_rules(arm, other, out, annotations, final_at)
    return rules


def make_rules(arm, const, out, annotations, at):
    def rule(kind, op, out, line):
        name = f"{op.replace(' ', '_')}.{arm.side}.{const_name(const)}"
        r = (f"{arm.family}.{kind}.{name}", arm.src.name, line, kind, op, arm.side)
        return Rule(*r, const, out, annotations)

    if out[0] == "nan_table":
        return [
            rule(kind, cmp, res, line)
            for kind in arm.kinds
            for cmp, res, line in arm.nan_table
        ]
    if out[0] == "symmetric":
        arm.src.fail(at, f"outcome {out}")
    return [rule(kind, arm.op, out, arm.src.line(at)) for kind in arm.kinds]


def const_name(const):
    if isinstance(const, tuple):
        return "other"
    return repr(const) if isinstance(const, float) else const


def instantiations(src, functor):
    """Kinds a functor is applied to: [module X = F (A.For_...)]."""
    found = re.findall(r"=\s*" + functor + r"\s*\(A\.(For_\w+)\)", src.code)
    if not found:
        src.fail(0, f"source: no instantiation of {functor}")
    return [ADJUNCT_KIND[a] for a in found]


def float_instantiations(src, functor):
    found = re.findall(
        functor + r"\s*\(struct\s+module F = Numeric_types\.(\w+)", src.code
    )
    if not found:
        src.fail(0, f"source: no instantiation of {functor}")
    return [FLOAT_MODULE_WIDTH[f] for f in found]


# ------------------------------------------------------------------ families

BINARY = "simplify_binary_primitive.ml"


def int_arith_rules(d=SIMPLIFY_DIR):
    src = Source(d, BINARY)
    kinds = instantiations(src, "Int_ops_for_binary_arith")
    return one_side_rules(
        src, r"^module Int_ops_for_binary_arith \(", "IntArith", kinds
    )


def int_shift_rules(d=SIMPLIFY_DIR):
    src = Source(d, BINARY)
    kinds = instantiations(src, "Int_ops_for_binary_shift")
    return one_side_rules(
        src, r"^module Int_ops_for_binary_shift \(", "IntShift", kinds
    )


def float_arith_rules(d=SIMPLIFY_DIR):
    src = Source(d, BINARY)
    widths = float_instantiations(src, "Float_ops_for_binary_arith_gen")
    return one_side_rules(
        src, r"^module Float_ops_for_binary_arith_gen \(", "FloatArith", widths
    )


def float_comp_nan_rules(d=SIMPLIFY_DIR):
    """x op NaN: [result_of_comparison_with_nan] gives the result per op."""
    src = Source(d, BINARY)
    f_start, f_end = src.block(r"^module Float_ops_for_binary_comp_gen \(")
    s, e = src.block(r"^ *let result_of_comparison_with_nan\b", f_start, f_end)
    table = []
    for pattern, b, be in src.arms("op", s, e):
        b += len(src.code[b:be]) - len(src.code[b:be].lstrip())
        out, _ = outcome(src, b, src.code[b:be])
        if out[0] != "Exactly":
            src.fail(b, f"outcome {out}")
        table += [(cmp, out, src.line(b)) for cmp, _ in expand_pattern(src, b, pattern)]
    widths = float_instantiations(src, "Float_ops_for_binary_comp_gen")
    functor = r"^module Float_ops_for_binary_comp_gen \("
    return one_side_rules(src, functor, "FloatComp", widths, nan_table=table)


def phys_equal_bool_rules(d=SIMPLIFY_DIR):
    """simplify_phys_equal: a boolean compared with a known boolean constant."""
    src = Source(d, BINARY)
    s, e = src.block(r"^let simplify_phys_equal\b")
    # bool_and_constant: (the boolean, the constant), either way round
    src.search(r"\| _, Some imm -> Some \(arg1, imm\)", s, e)  # arg2 known
    src.search(r"\| Some imm, None -> Some \(arg2, imm\)", s, e)  # arg1 known
    sides = ["rhs_known", "lhs_known"]
    src.search(
        r"constant_is_true =\s+Target_ocaml_int\.equal imm "
        r"\(Target_ocaml_int\.one machine_width\)",
        s,
        e,
    )
    rules = []
    for pattern, b, be in src.arms(r"op, constant_is_true", s, e):
        body = normalize(src.code[b:be]).rstrip(")")
        if body == "let_ result_var untag ~body":
            out = ("Untag",)
        elif re.fullmatch(
            r"let untagged = Variable\.create K\.naked_immediate in let negation = "
            r"Named\.create_prim "
            r"\(Unary \(Boolean_not Naked_bool, Simple\.var untagged\)\) dbg in "
            r"let_ \(Bound_var\.create untagged .*\) untag "
            r"~body:\(let_ result_var negation ~body",
            body,
        ):
            out = ("Boolean_not_of_untag",)
        else:
            src.fail(b, f"phys_equal arm {body!r}")
        for alt in pattern.split(" | "):
            m = re.fullmatch(r"(Eq|Neq), (true|false)", alt)
            if not m:
                src.fail(b, f"pattern {alt!r}")
            for side in sides:
                rules.append(
                    Rule(
                        f"PhysEqual.Bool.{m.group(1)}.{side}.{m.group(2)}",
                        src.name,
                        src.line(b),
                        "Tagged bool",
                        m.group(1),
                        side,
                        m.group(2),
                        out,
                        [],
                    )
                )
    return rules


def compare_recovery_rules(d=SIMPLIFY_DIR):
    """[compare x y] (signed or unsigned, any integer kind) compared with a
    tagged 0, rewritten by Comparison_result.convert_result_compared_to_tagged_zero."""
    cr = Source(d, "comparison_result.ml")
    s, e = cr.block(r"^let convert_result_compared_to_tagged_zero\b")
    convert = {}
    for pattern, b, be in cr.arms("op", s, e):
        body = normalize(cr.code[b:be])
        m = re.fullmatch(r"None|make_result (\w+)|make_result \((\w+) signed\)", body)
        if not m:
            cr.fail(b, f"arm {body!r}")
        new = None if body == "None" else (m.group(1) or m.group(2) + " {signed}")
        for op, _ in expand_pattern(cr, b, pattern):
            convert[op] = (new, cr.line(b))
    sb = Source(d, BINARY)
    # try_one_direction: the constant must be a tagged 0
    sb.search(
        r"\| Tagged_immediate i\s+when Target_ocaml_int\.\(\s+equal i "
        r"\(zero \(DE\.machine_width \(DA\.denv dacc\)\)\)\) ->.*?"
        r"Comparison_result\.convert_result_compared_to_tagged_zero comp op"
    )
    swap_at = sb.search(
        r"\| Tagged_immediate ->\s+let swapped_op : _ P\.comparison =", 0
    ).end()
    swapped = {}
    for pattern, b, be in sb.arms("op", swap_at, len(sb.code)):
        m = re.fullmatch(
            r"(\w+)((?: s)?) -> (\w+)\2", pattern + " -> " + normalize(sb.code[b:be])
        )
        if not m:
            sb.fail(b, f"swapped_op arm {pattern!r}")
        swapped[m.group(1)] = m.group(3)
    sb.search(r"\| Phys_equal op ->.*?try_both_directions op ~swapped_op:op", 0)
    rules = []
    for kind in INT_KINDS:
        for signed in ("Signed", "Unsigned"):
            for prim, ops in (
                ("Int_comp", list(convert)),
                ("Phys_equal", ["Eq", "Neq"]),
            ):
                for op in ops:
                    name, _, s_op = op.partition(" ")
                    for side in ("c_op_0", "0_op_c"):
                        looked_up = op
                        if side == "0_op_c" and prim == "Int_comp":
                            looked_up = (swapped[name] + " " + s_op).strip()
                        new, line = convert[looked_up]
                        if new is None:
                            continue
                        new = new.format(signed=signed)
                        op_id = op.replace(" ", "_")
                        rid = f"CompareRecovery.{kind}.{signed}.{prim}.{op_id}.{side}"
                        rules.append(
                            Rule(
                                rid,
                                cr.name,
                                line,
                                kind,
                                f"{prim} {op}",
                                side,
                                f"compare {signed}",
                                ("x_op_y", new),
                                [],
                            )
                        )
    return rules


def num_conv_identity_rules(d=SIMPLIFY_DIR):
    src = Source(d, "simplify_unary_primitive.ml")
    s, e = src.block(r"^module Make_simplify_int_conv \(")
    m = src.search(
        r"if K\.Standard_int_or_float\.equal "
        r"N\.standard_int_or_float_kind dst\s+then\s+"
        r"let dacc = DA\.add_variable dacc result_var arg_ty in\s+"
        r"SPR\.create \(Named\.create_simple arg\)",
        s,
        e,
    )
    return [
        Rule(
            f"NumConv.{k}.{k}.identity",
            src.name,
            src.line(m.start()),
            k,
            "Num_conv",
            "src = dst",
            "-",
            ("The_argument",),
            [],
        )
        for k in instantiations(src, "Make_simplify_int_conv")
    ]


OUTCOME_CONSTRUCTORS = (
    r"\b(The_other_side|Exactly|Negation_of_the_other_side|"
    r"Bitwise_not_of_the_other_side|Float_negation_of_the_other_side|Invalid)\b"
)


def unread_outcome_sites(rules, d=SIMPLIFY_DIR):
    """Lines of simplify_binary_primitive.ml after the Binary_arith_like
    functor (which consumes outcomes) that build an outcome but are not the
    line of any rule in [rules].  Empty when every rewrite was read."""
    src = Source(d, BINARY)
    _, start = src.block(r"^module Binary_arith_like\b")
    read = {r.line for r in rules if r.file == BINARY}
    sites = re.compile(OUTCOME_CONSTRUCTORS).finditer(src.code, start)
    return sorted({src.line(m.start()) for m in sites} - read)


def check_ids(rules):
    """Raise Unrecognised if two rules share an id.  The expect outputs are
    keyed by rule id, so an id must name exactly one rule."""
    seen = {}
    for r in rules:
        if r.id in seen:
            first = seen[r.id]
            raise Unrecognised(
                f"rule id {r.id} is shared by the rules at "
                f"{first.file}:{first.line} and {r.file}:{r.line}"
            )
        seen[r.id] = r
