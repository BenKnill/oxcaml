#!/usr/bin/env python3
"""Generator of integer_folding.ml and integer_folding.reference (in this directory).

integer_folding.ml checks that Flambda 2's constant folding of every integer-only
scalar primitive agrees with run time (see its header comment).  It covers 540
primitives, so it is generated: review this script; the .ml is its regular output.

Regenerate, from the root of the repository:

  python3 testsuite/tests/flambda2/gen_integer_folding.py \
    --scalar-ml typing/scalar.ml \
    --reference testsuite/tests/flambda2/integer_folding.reference \
    testsuite/tests/flambda2/integer_folding.ml

then check, at the default level and at -O3, that every literal case is still
folded: check_integer_folding.py (its header says how).  The test cannot see this
itself: an unfolded case compares run time with run time, and passes.

--scalar-ml stops with an error if the constructor lists of typing/scalar.ml no
longer match the operations enumerated below.  To also check every generated name
with the compiler's own Scalar.Operation.With_percent_prefix.of_string, add
--check-names OCAMLOPT --workdir DIR, where OCAMLOPT is an installed ocamlopt.opt
(with compiler-libs) and DIR an empty directory for the checking program.

The reference is computed here (every primitive passes, with its number of cases),
not promoted from a run of the test.

The primitive list is typing/scalar.ml's grammar (Scalar.Operation) restricted to
operations whose argument and result types are all integral: Unary (Integral (ty,
op)) for the five Int_op constructors, Unary (Static_cast {src; dst}) for integral
src <> dst, Binary (Integral (ty, op)) for the 14 values of Binary.Int_op.all,
Binary (Shift (ty, op, Int)) for the 3 shifts, Binary (Icmp (ty, cmp)) for the 10
Integer_comparison constructors and Binary (Three_way_compare_int (signedness,
ty)), over the 12 integral types of Scalar.all.

Layout of the output: the hand-written harness (HEADER below), the observers, one
value-list function per kind of input and base type ([a_int8 c] is the array of
[c x y] for the arithmetic inputs of int8), one op builder per kind and type
([o2_int8_u p] applies [p] to unboxed inputs and observes its result), the
primitives as externals, and one call per primitive, e.g.
  ar "%int8#_add" show_int8 a_int8 (o2_int8_u p_int8_u_add)
Two things matter for folding and compile time.  Every function between the
call and the case must be [@inline always], or the default level leaves calls
and the "folded" side is computed at run time.  And no helper may combine a known
value list with a still unknown primitive (a wrapper per type such as
[ar_int8_u name p]): such a helper is also compiled on its own, with every case
inlined against an unknown primitive, which made compiling 2.5 times slower.
"""
import argparse, os, re, subprocess, sys

# base, value width (bits), literal suffix, boxed OCaml type, naked OCaml type,
# naked<-boxed external, boxed<-naked external
BASES = [
    ('int8', 8, 's', 'int8', 'int8#', 'untag_int8', 'tag_int8'),
    ('int16', 16, 'S', 'int16', 'int16#', 'untag_int16', 'tag_int16'),
    ('int', 63, '', 'int', 'int#', 'untag_int', 'tag_int'),
    ('int32', 32, 'l', 'int32', 'int32_u', 'unbox_int32', 'box_int32'),
    ('nativeint', 64, 'n', 'nativeint', 'nativeint_u', 'unbox_nativeint',
     'box_nativeint'),
    ('int64', 64, 'L', 'int64', 'int64_u', 'unbox_int64', 'box_int64'),
]


class T:
    """One of the 12 integral types: a base, boxed (or tagged) or naked."""
    def __init__(self, base, naked):
        b = [x for x in BASES if x[0] == base][0]
        self.base, self.width, self.suffix = b[0], b[1], b[2]
        self.naked = naked
        self.prim = base + ('#' if naked else '')   # spelling in primitive names
        self.ty = b[4] if naked else b[3]           # OCaml type
        self.unbox, self.box = b[5], b[6]
        self.ident = base + ('_u' if naked else '')  # OCaml identifier fragment

    def lit(self, v):
        """Boxed (or tagged) literal for v (inputs are always boxed literals)."""
        s = '%d%s' % (v, self.suffix)
        return '(%s)' % s if v < 0 else s

    def zero(self):
        if self.naked:
            return '(%s 0%s)' % (self.unbox, self.suffix)
        return '0' + self.suffix

    def arg(self, e):
        """Argument of a primitive of this type, from a boxed expression e."""
        return '(%s %s)' % (self.unbox, e) if self.naked else e


TYPES = [T(b[0], n) for b in BASES for n in (False, True)]
# Scalar.all's order (typing/scalar.ml)
SCALAR_ORDER = ['int8', 'int8#', 'int16', 'int16#', 'int', 'int#', 'int32', 'int32#',
                'nativeint', 'nativeint#', 'int64', 'int64#']
BYPRIM = {t.prim: t for t in TYPES}


def wrap(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def lo(w): return -(1 << (w - 1))
def hi(w): return (1 << (w - 1)) - 1


def uniq(xs):
    out = []
    for v in xs:
        if v not in out:
            out.append(v)
    return out


def named(w):
    """The edge values of a width-w type, by name."""
    h = w // 2
    return {'0': 0, '1': 1, '-1': -1, '2': 2, '-2': -2,
            'min': lo(w), 'min+1': lo(w) + 1,
            'max': hi(w), 'max-1': hi(w) - 1, 'P': wrap(1 << h, w),
            'M+': wrap(0x5A5A5A5A5A5A5A5A, w) & hi(w),
            'M-': wrap(0xA5A5A5A5A5A5A5A5, w) | lo(w)}


CORE = ['0', '1', '-1', 'min', 'max']
# Extra ordered pairs: two adjacent negatives, rounding towards zero of an odd
# negative and of an odd positive dividend, 2^(w/2) squared (wraps to 0), and two
# mixed bit patterns.
ARITH_EXTRA = [('-2', '-1'), ('min+1', '2'), ('max-1', '-2'), ('P', 'P'), ('M+', 'M-')]
CMP_EXTRA = [('-2', '-1'), ('-1', '-2')]


def pairs(w, extra):
    n = named(w)
    return uniq([(n[a], n[b]) for a in CORE for b in CORE]
                + [(n[a], n[b]) for a, b in extra])


def unary_values(w):
    """Inputs of neg, succ, pred, bswap and not."""
    n = named(w)
    vals = [n[k] for k in ('0', '1', '-1', '2', '-2', 'min', 'min+1', 'max', 'max-1',
                           'M-')]
    return uniq(vals + [wrap(0x0102030405060708, w), wrap(0x8070605040302010, w)])


def cast_values(ws, wd):
    """Inputs of a cast from width ws to width wd: the source's edge values and, when
    the destination is narrower, the values around its signed and unsigned bounds."""
    n = named(ws)
    vals = [n[k] for k in ('0', '1', '-1', 'min', 'min+1', 'max', 'max-1', 'M-')]
    if wd < ws:
        for k in (wd - 1, wd):
            for v in ((1 << k) - 1, 1 << k, -(1 << k), -(1 << k) - 1):
                vals.append(v)
    return uniq([v for v in vals if lo(ws) <= v <= hi(ws)])


SHIFT_VALUES = ['1', '-1', 'min', 'max', 'M-']


def shift_limit(t):
    """First unspecified shift count (see the test's header comment)."""
    return 64 if t.prim == 'int' else t.width


def shift_counts(t):
    w, limit = t.width, shift_limit(t)
    spec = sorted(set(c for c in (0, 1, w // 2, w - 1, limit - 1) if 0 <= c < limit))
    return spec + [-1, limit]


def shift_cases(t):
    return [(v, n) for v in uniq([named(t.width)[k] for k in SHIFT_VALUES])
            for n in shift_counts(t)]


UNARY_OPS = ['neg', 'succ', 'pred', 'bswap', 'not']
ARITH_OPS = ['add', 'sub', 'mul', 'div', 'unsigned_div', 'unsafe_div',
             'unsafe_unsigned_div', 'mod', 'unsigned_mod', 'unsafe_mod',
             'unsafe_unsigned_mod', 'and', 'or', 'xor']
SHIFT_OPS = ['lsl', 'asr', 'lsr']
ICMP = ['equal', 'notequal', 'lessthan', 'greaterthan', 'lessequal', 'greaterequal',
        'unsigned_lessthan', 'unsigned_greaterthan', 'unsigned_lessequal',
        'unsigned_greaterequal']
THREE_WAY = ['compare', 'unsigned_compare']


def check_against_scalar_ml(path):
    """Stop if scalar.ml's constructor lists differ from the lists above."""
    src = open(path).read()

    def block(after, name='all'):
        i = src.index(after)
        j = src.index('let %s' % name, i)
        k = src.index(']', j)
        return re.sub(r'\s+', ' ', src[j:k + 1])
    expect = {
        'module Int_op = struct': ('Neg; Succ; Pred; Bswap; Not', 'unary Int_op.all'),
        'module Binary = struct': (
            'Add; Sub; Mul; Div (Safe, Signed); Div (Safe, Unsigned); '
            'Div (Unsafe, Signed); Div (Unsafe, Unsigned); Mod (Safe, Signed); '
            'Mod (Safe, Unsigned); Mod (Unsafe, Signed); Mod (Unsafe, Unsigned); '
            'And; Or; Xor', 'Binary.Int_op.all'),
        'module Shift_op = struct': ('Lsl; Asr; Lsr', 'Shift_op.all'),
    }
    for anchor, (want, what) in expect.items():
        i = src.index(anchor)
        if anchor == 'module Shift_op = struct':
            i = src.index('type t =', src.index('end', i))  # skip Rhs.all
        got = block(src[i:i + 40])
        if want not in got:
            raise SystemExit('scalar.ml %s changed: %s' % (what, got))
    cmp_all = block('module Integer_comparison = struct')
    for c in ['Ceq', 'Cne', 'Clt', 'Cgt', 'Cle', 'Cge', 'Cult', 'Cugt', 'Cule', 'Cuge']:
        if c not in cmp_all:
            raise SystemExit('scalar.ml Integer_comparison.all lacks ' + c)
    if len(re.findall(r'\bC\w+', cmp_all)) != 10:
        raise SystemExit('scalar.ml Integer_comparison.all changed: ' + cmp_all)
    sg = block('module Signedness = struct')
    if 'Signed; Unsigned' not in sg:
        raise SystemExit('scalar.ml Signedness.all changed: ' + sg)


def enumerate_ops():
    """(primitive name, class, argument types, result type), in Scalar.Operation's
    order."""
    ops = []
    for p in SCALAR_ORDER:
        for op in UNARY_OPS:
            ops.append(('%%%s_%s' % (p, op), 'unary', [p], p))
    for s in SCALAR_ORDER:
        for d in SCALAR_ORDER:
            if s != d:
                ops.append(('%%%s_of_%s' % (d, s), 'cast', [s], d))
    for p in SCALAR_ORDER:
        for op in ARITH_OPS:
            ops.append(('%%%s_%s' % (p, op), 'arith', [p, p], p))
    for p in SCALAR_ORDER:
        for op in SHIFT_OPS:
            ops.append(('%%%s_%s' % (p, op), 'shift', [p, 'int'], p))
    for c in ICMP:
        for p in SCALAR_ORDER:
            ops.append(('%%%s_%s' % (p, c), 'icmp', [p, p], 'bool'))
    for c in THREE_WAY:
        for p in SCALAR_ORDER:
            ops.append(('%%%s_%s' % (p, c), 'compare', [p, p], 'int'))
    return ops


CHECK_NAMES_ML = r'''
let () =
  List.iter (fun (s : Scalar.any_locality_mode Scalar.t) ->
      match s with
      | Value (Integral _) | Naked (Integral _) ->
        Printf.printf "TYPE %s\n" (Scalar.to_string s)
      | Value (Floating _) | Naked (Floating _) -> ())
    Scalar.all;
  try
    while true do
      let s = input_line stdin in
      match Scalar.Operation.With_percent_prefix.of_string s with
      | op -> Printf.printf "OK %s %d\n" s (Scalar.Operation.arity op)
      | exception Not_found -> Printf.printf "NO %s\n" s
    done
  with End_of_file -> ()
'''


def check_names(ops, ocamlopt, workdir):
    """Check the integral types and every name with the compiler's own parser."""
    if os.listdir(workdir):
        raise SystemExit('--workdir %s is not empty' % workdir)
    ml = os.path.join(workdir, 'check_names.ml')
    exe = os.path.join(workdir, 'check_names.exe')
    with open(ml, 'w') as fh:
        fh.write(CHECK_NAMES_ML)
    subprocess.run([ocamlopt, '-I', '+compiler-libs', 'ocamlcommon.cmxa',
                    'ocamlfrontend.cmxa', ml, '-o', exe], check=True, cwd=workdir)
    out = subprocess.run([exe], input=''.join(o[0] + '\n' for o in ops), text=True,
                         capture_output=True, check=True).stdout.split('\n')
    types = [l[5:] for l in out if l.startswith('TYPE ')]
    if types != SCALAR_ORDER:
        raise SystemExit('Scalar.all integral types changed: %r' % types)
    got = {l.split()[1]: int(l.split()[2]) for l in out if l.startswith('OK ')}
    bad = [o[0] for o in ops if got.get(o[0]) != len(o[2])]
    if bad:
        raise SystemExit('names rejected by Scalar.Operation: %r' % bad[:10])
    print('checked %d names with Scalar.Operation.With_percent_prefix.of_string'
          % len(ops), file=sys.stderr)


HEADER = r'''(* TEST
 arch64;
 flambda2;
 include stdlib_stable;
 stderr = "${test_build_directory}/integer_folding.unspecified";
 native;
*)

(* Generated by gen_integer_folding.py, with integer_folding.reference: edit
   and rerun that instead (its header says how).

   Compile-time folding of the integer primitives must agree with run time.

   Flambda 2 folds integer primitives applied to constants (number_adjuncts.ml
   and middle_end/flambda2/numbers/).  This test applies each of the @N_PRIMS@
   integer-only primitives of typing/scalar.ml's Scalar.Operation (neg succ pred
   bswap not; the 132 casts between integer types; add sub mul, div and mod
   (signed and unsigned, safe and unsafe), and or xor; lsl asr lsr; the ten
   signed and unsigned comparisons; compare and unsigned_compare) at all twelve
   integer types (int8 int16 int int32 nativeint int64, tagged or boxed, and
   untagged or unboxed) to edge values twice: once to literals, which Flambda 2
   folds, and once to the same values hidden behind [Sys.opaque_identity], which
   runs the generated code.  The results must be equal.

   An integer result is compared through three observations: its value, whether
   it is < 0, and its value widened to int64.  On the folded side the last two
   are folded from the folded constant, so a constant that prints correctly but
   that a later fold misreads is caught (oxcaml#677: (-5) lsr 0 folded to a
   63-bit constant with bit 63 clear, which printed as -5 but compared >= 0).

   Inputs, for a type of width w (8, 16, 32 or 64; 63 for int and int#) with
   bounds min and max: for add sub mul div mod and or xor, every ordered pair
   of 0, 1, -1, min and max (so pairs of two negative constants are
   included), and (-2, -1), (min+1, 2), (max-1, -2), (2^(w/2), 2^(w/2)) and a
   pair of mixed bit patterns; for the comparisons, the same 25 pairs and
   (-2, -1), (-1, -2); for neg succ pred bswap not, 0, +-1, +-2, min, min+1,
   max, max-1, a mixed bit pattern and two byte patterns; for a cast, the
   source's 0, +-1, min, min+1, max, max-1 and a mixed bit pattern and, if
   the destination (width d) is narrower, 2^k-1, 2^k, -2^k and -2^k-1 for
   k = d-1 and k = d; for lsl asr lsr, 1, -1, min, max and a mixed bit
   pattern shifted by 0, 1, w/2 and w-1 (and 63 for int), and by -1 and by
   the first unspecified count.  stdout has one line per primitive with its
   number of cases, so a dropped primitive or case changes the reference.

   Results that OCaml leaves unspecified are written to stderr
   (integer_folding.unspecified in the test build directory) and only counted
   on stdout, which is compared with the reference:
   - shifts by a count outside [0, width): stdlib/int32.mli, int64.mli and
     nativeint.mli ("The result is unspecified if [y < 0] or [y >= 32]", 64,
     [bitsize]) and otherlibs/stdlib_stable/{int8,int16,int}.mli and
     {int8,int16,int}_u.mli ("The result is unspecified if [n < 0] or
     [n >= ]{!size}"); the unboxed int32/int64/nativeint primitives are those of
     otherlibs/stdlib_upstream_compatible/{int32,int64,nativeint}_u.mli, same
     words.  The tagged %int_lsl, %int_lsr and %int_asr are the operations
     behind Stdlib's lsl, lsr and asr (lambda/translprim.ml), for which
     stdlib/stdlib.mli says "The result is unspecified if [m < 0] or
     [m > Sys.int_size]", so a count of 63 is specified for int (not for int#).
   Unsafe division and modulus by zero have no defined result (Scalar's
   Div (Unsafe, _) and Mod (Unsafe, _) cannot raise, and Flambda 2 treats them
   as Invalid): they are not run, only counted.  Safe division and modulus by
   zero must raise Division_by_zero on both sides.  bswap on int and int#
   follows %bswap16 (jane/doc/scalars.md: "swaps the low two bytes, zeroing
   all bits above that"), which is %int_bswap (lambda/translprim.ml). *)

(* Folding is not required to match the processor where OCaml leaves the
   result unspecified. *)
let check_unspecified = false

module Int8 = Stdlib_stable.Int8
module Int16 = Stdlib_stable.Int16

type test =
  { name : string;
    mutable n_specified : int;
    mutable n_unspecified : int;
    mutable failed : int
  }

let start name = { name; n_specified = 0; n_unspecified = 0; failed = 0 }

let record t ~specified input folded runtime =
  let same = String.equal folded runtime in
  if specified
  then t.n_specified <- t.n_specified + 1
  else begin
    t.n_unspecified <- t.n_unspecified + 1;
    Printf.eprintf "%s %s: folded %s, run time %s%s\n" t.name input folded
      runtime
      (if same then "" else "  DIFFERS")
  end;
  if (not same) && (specified || check_unspecified)
  then begin
    t.failed <- t.failed + 1;
    Printf.printf "FAILED: %s %s: folded %s, run time %s\n" t.name input folded
      runtime
  end

let finish t ~not_run =
  let verdict = if t.failed = 0 then "passed" else "FAILED" in
  let not_run =
    if not_run = 0
    then ""
    else Printf.sprintf " (%d divisions by zero not run)" not_run
  in
  if t.n_unspecified = 0
  then Printf.printf "%s: %d cases: %s%s\n" t.name t.n_specified verdict not_run
  else if check_unspecified
  then
    Printf.printf "%s: %d specified + %d unspecified cases: %s%s\n" t.name
      t.n_specified t.n_unspecified verdict not_run
  else
    Printf.printf "%s: %d specified cases: %s (%d unspecified not checked)%s\n"
      t.name t.n_specified verdict t.n_unspecified not_run

(* An observation of a result: the result, whether it is < 0 and its value
   widened to int64, or the exception raised by a division *)
type 'a obs =
  | Value of 'a * bool * int64
  | Division_by_zero_raised

let show_obs show = function
  | Value (v, neg, wide) ->
    Printf.sprintf "%s (<0 %b, int64 %Ld)" (show v) neg wide
  | Division_by_zero_raised -> "Division_by_zero"

let show_int8 x = Int.to_string (Int8.to_int x)

let show_int16 x = Int.to_string (Int16.to_int x)

let show_int = Int.to_string

let show_int32 = Int32.to_string

let show_nativeint = Nativeint.to_string

let show_int64 = Int64.to_string

let show_pair show_x show_y (x, y) = show_x x ^ ", " ^ show_y y

(* [cases] pairs each input with [op] applied to it as a literal, which
   Flambda 2 folds; [test] applies the same [op] to [Sys.opaque_identity] of
   the input, which runs the generated code.  [not_run] counts the inputs left
   out because the result is undefined. *)
let[@inline never] test name ?(specified = fun _ -> true) ?(not_run = 0)
    show_input show op cases =
  let t = start name in
  Array.iter
    (fun (input, folded) ->
      let runtime = op (Sys.opaque_identity input) in
      record t ~specified:(specified input) (show_input input) (show folded)
        (show runtime))
    cases;
  finish t ~not_run

(* Each primitive is tested in a function of its own, to keep the functions
   the compiler sees small. *)
let[@inline never] run f = f ()

(* [t1] and [t2] test a primitive of one or two arguments.  [values c] is the
   array of cases: each [c x] (or [c x y]) pairs a literal input with [op]
   applied to it.  Everything but [test] and [run] is inlined, so in the
   function given to [run] the cases are constants, folded at compile time
   (check_integer_folding.py checks this in the -dflambda output). *)
let[@inline always] t1 name show_x show_r values op =
  run (fun [@inline never] () ->
      test name show_x show_r op (values (fun [@inline always] x -> x, op x)))

let[@inline always] t2 name ?specified ?not_run show_x show_y show_r values op
    =
  run (fun [@inline never] () ->
      test name ?specified ?not_run (show_pair show_x show_y) show_r op
        (values (fun [@inline always] x y -> (x, y), op (x, y))))

(* Shift counts: [limit] is the first unspecified count *)
let shift_specified ~limit (_, n) = n >= 0 && n < limit

(* The kinds of test, given the show function [s] of the (boxed) inputs *)
let[@inline always] un n s values op = t1 n s (show_obs s) values op

let[@inline always] cv n s s_r values op = t1 n s (show_obs s_r) values op

let[@inline always] ar n ?not_run s values op =
  t2 n ?not_run s s (show_obs s) values op

let[@inline always] dv n s values op =
  ar n s values (fun [@inline always] xy ->
      match op xy with
      | r -> r
      | exception Division_by_zero -> Division_by_zero_raised)

let[@inline always] sh n ~limit s values op =
  t2 n ~specified:(shift_specified ~limit) s show_int (show_obs s) values op

let[@inline always] cm n s values op = t2 n s s Bool.to_string values op

let[@inline always] c3 n s values op = t2 n s s (show_obs show_int) values op

(* Boxing *)
external untag_int8 : int8 -> int8# = "%untag_int8"
external tag_int8 : int8# -> int8 = "%tag_int8"
external untag_int16 : int16 -> int16# = "%untag_int16"
external tag_int16 : int16# -> int16 = "%tag_int16"
external untag_int : int -> int# = "%untag_int"
external tag_int : int# -> int = "%tag_int"
external unbox_int32 : int32 -> int32_u = "%unbox_int32"
external box_int32 : int32_u -> int32 = "%box_int32"
external unbox_nativeint : nativeint -> nativeint_u = "%unbox_nativeint"
external box_nativeint : nativeint_u -> nativeint = "%box_nativeint"
external unbox_int64 : int64 -> int64_u = "%unbox_int64"
external box_int64 : int64_u -> int64 = "%box_int64"
'''


WIDTH = 80


def ext_decl(name, ty, prim):
    one = 'external %s : %s = "%s"' % (name, ty, prim)
    if len(one) <= WIDTH:
        return [one]
    if len('external %s : %s' % (name, ty)) <= WIDTH:
        return ['external %s : %s' % (name, ty), '  = "%s"' % prim]
    return ['external %s :' % name, '  %s' % ty, '  = "%s"' % prim]


def fmt_body(indent, body, suffix=''):
    """[body suffix] at [indent]: on one line if it fits, else broken after the
    arrow of a final [(fun [@inline always] pat -> e)], else with the arguments
    packed on lines indented by 2 more (parenthesised groups kept whole)."""
    pad = ' ' * indent
    one = pad + body + suffix
    if len(one) <= WIDTH:
        return [one]
    k = body.find(' (fun [@inline always] ')
    if k > 0 and body.endswith(')'):
        arrow = body.index(' -> ', k) + 3
        first, rest = pad + body[:arrow], pad + '    ' + body[arrow + 1:] + suffix
        if len(first) <= WIDTH and len(rest) <= WIDTH:
            return [first, rest]
    words, depth, cur = [], 0, ''
    for ch in body:
        if ch == ' ' and depth == 0:
            words.append(cur)
            cur = ''
            continue
        depth += (ch == '(') - (ch == ')')
        cur += ch
    words.append(cur)
    lines, line = [], pad + words[0]
    for k, w in enumerate(words[1:]):
        last = len(suffix) if k == len(words) - 2 else 0
        if len(line) + 1 + len(w) + last > WIDTH:
            lines.append(line)
            line = pad + '  ' + w
            if len(line) + last > WIDTH and ' (fun [@inline always] ' in w:
                # (f (fun [@inline always] x ->
                #      e))
                arrow = w.index(' -> ') + 3
                lines.append(pad + '  ' + w[:arrow])
                line = pad + '       ' + w[arrow + 1:]
        else:
            line += ' ' + w
    lines.append(line + suffix)
    if any(len(l) > WIDTH for l in lines):
        raise SystemExit('line too long: ' + body)
    return lines


def fmt_let(indent, head, body, suffix=''):
    """[head body suffix] (head is [let ... =]); a multi-line local definition
    ends with [in] on a line of its own."""
    one = ' ' * indent + head + ' ' + body + suffix
    if len(one) <= WIDTH:
        return [one]
    if suffix == ' in':
        return ([' ' * indent + head] + fmt_body(indent + 2, body)
                + [' ' * indent + 'in'])
    return [' ' * indent + head] + fmt_body(indent + 2, body, suffix)


def let_lines(head, body):
    return fmt_let(0, head, body)


def pack(indent, items, sep, first, last):
    """Pack items on lines of at most WIDTH columns: first item sep item ... last."""
    lines, cur = [], ' ' * indent + first
    for k, it in enumerate(items):
        piece = it + (sep if k < len(items) - 1 else last)
        if len(cur) + 1 + len(piece) > WIDTH and cur.strip() != first.strip():
            lines.append(cur.rstrip())
            cur = ' ' * (indent + len(first)) + piece
        else:
            cur = cur + ('' if cur.endswith(first) else ' ') + piece
    lines.append(cur.rstrip())
    return lines


def observers():
    out = ['(* Observations of an integer result, folded when the result is a'
           ' constant *)']
    for t in TYPES:
        out += ext_decl('lt_%s' % t.ident, '%s -> %s -> bool' % (t.ty, t.ty),
                        '%%%s_lessthan' % t.prim)
        if t.prim == 'int64':
            out.append('let[@inline always] wide_%s (x : int64) = x' % t.ident)
        else:
            out += ext_decl('wide_%s' % t.ident, '%s -> int64' % t.ty,
                            '%%int64_of_%s' % t.prim)
        box = '%s x' % t.box if t.naked else 'x'
        body = 'Value (%s, lt_%s x %s, wide_%s x)' % (box, t.ident, t.zero(), t.ident)
        head = 'let[@inline always] obs_%s x =' % t.ident
        if len('  ' + body) <= WIDTH:
            out += let_lines(head, body)
        else:
            out += [head, '  Value (%s, lt_%s x %s,' % (box, t.ident, t.zero()),
                    '         wide_%s x)' % t.ident]
        out.append('')
    return out


class Values:
    """The value-list functions ([let[@inline always] NAME c = [| c ...; ... |]]),
    one per distinct list, named by the caller."""
    def __init__(self):
        self.defs, self.by_key = [], {}

    def get(self, name, cases):
        key = tuple(cases)
        if key in self.by_key:
            return self.by_key[key]
        self.by_key[key] = name
        self.defs += ['let[@inline always] %s c =' % name]
        self.defs += pack(2, ['c ' + c for c in cases], ';', '[| ', ' |]') + ['']
        return name


def lits(t, xs):
    return [t.lit(x) for x in xs]


def pair_lits(t, ps, t2=None):
    t2 = t2 or t
    return ['%s %s' % (t.lit(x), (('(%d)' % y if y < 0 else str(y)) if t2 == 'count'
                                  else t2.lit(y))) for x, y in ps]


def generate(sel):
    """Returns (OCaml text, stats rows, reference text)."""
    V = Values()
    # value lists, per base (naked types use the boxed inputs of their base)
    vnames = {}
    for b in BASES:
        t = BYPRIM[b[0]]
        w = t.width
        vnames[('unary', b[0])] = V.get('u_' + b[0], lits(t, unary_values(w)))
        ap = pairs(w, ARITH_EXTRA)
        vnames[('arith', b[0])] = V.get('a_' + b[0], pair_lits(t, ap))
        vnames[('nonzero', b[0])] = V.get(
            'z_' + b[0], pair_lits(t, [(x, y) for x, y in ap if y != 0]))
        vnames[('icmp', b[0])] = V.get('c_' + b[0], pair_lits(t, pairs(w, CMP_EXTRA)))
        for nk in (False, True):
            tt = BYPRIM[b[0] + ('#' if nk else '')]
            vnames[('shift', tt.prim)] = V.get('s_' + tt.ident,
                                               pair_lits(t, shift_cases(tt), 'count'))
        for d in BASES:
            wd = BYPRIM[d[0]].width
            nm = 'k_%s_%d' % (b[0], wd) if wd < w else 'k_' + b[0]
            vnames[('cast', b[0], d[0])] = V.get(nm, lits(t, cast_values(w, wd)))

    # per-type op builders: [o1_T p] (unary), [o2_T p] (binary), [os_T p]
    # (shift), [ob_T p] (comparison), [oc_T p] (three-way comparison) and, for a
    # naked T, [ov_T p] (cast to T from a boxed input)
    ob = ['(* Per type T, the op given to [test] for a primitive [p] of type T: [o1_T]',
          '   for neg succ pred bswap not (and casts to T from a boxed type), [o2_T]',
          '   for the other arithmetic, [os_T] for the shifts, [ob_T] for the',
          '   comparisons, [oc_T] for compare and unsigned_compare and, if T is',
          '   naked, [ov_T] for the casts to T from a boxed type.  The inputs are',
          '   boxed (or tagged); the primitive gets them unboxed (or untagged) if T',
          '   is naked. *)']
    fa = '(fun [@inline always] '
    for t in TYPES:
        o = 'obs_' + t.ident
        x, y = t.arg('x'), t.arg('y')
        defs = [('o1_%s p' % t.ident, '%sx -> %s (p %s))' % (fa, o, x)),
                ('o2_%s p' % t.ident, '%s(x, y) -> %s (p %s %s))' % (fa, o, x, y)),
                ('os_%s p' % t.ident, '%s(x, c) -> %s (p %s c))' % (fa, o, x)),
                ('ob_%s p' % t.ident, '%s(x, y) -> p %s %s)' % (fa, x, y)),
                ('oc_%s p' % t.ident, '%s(x, y) -> obs_int (p %s %s))' % (fa, x, y))]
        if t.naked:
            defs.append(('ov_%s p' % t.ident, '%sx -> %s (p x))' % (fa, o)))
        for head, body in defs:
            # [let f p = fun ... -> e]: drop the outer parentheses of the body
            ob += fmt_let(0, 'let[@inline always] %s =' % head, body[1:-1])
        ob.append('')
    # primitives
    exts, body, stats, ref = [], [], [], []
    total = 0
    for (name, cls, args, res) in sel:
        a = BYPRIM[args[0]]
        f = 'p_' + name[1:].replace('#', '_u')
        ty = ' -> '.join(('bool' if x == 'bool' else BYPRIM[x].ty)
                         for x in args + [res])
        exts += ext_decl(f, ty, name)
        unspec = not_run = 0
        s_in = 'show_' + a.base
        if cls == 'unary':
            call = 'un "%s" %s %s (o1_%s %s)' % (name, s_in, vnames[('unary', a.base)],
                                                a.ident, f)
            n = len(unary_values(a.width))
        elif cls == 'cast':
            d = BYPRIM[res]
            vals = cast_values(a.width, d.width)
            p = f
            if a.naked:
                p = '(fun [@inline always] x -> %s %s)' % (f, a.arg('x'))
            call = 'cv "%s" %s show_%s %s (%s_%s %s)' % (
                name, s_in, d.base, vnames[('cast', a.base, d.base)],
                'ov' if d.naked else 'o1', d.ident, p)
            n = len(vals)
        elif cls == 'arith':
            op = name[len(a.prim) + 2:]
            ap = pairs(a.width, ARITH_EXTRA)
            if op.startswith('unsafe_') and ('div' in op or 'mod' in op):
                n = len([q for q in ap if q[1] != 0])
                not_run = len(ap) - n
                call = 'ar "%s" ~not_run:%d %s %s (o2_%s %s)' % (
                    name, not_run, s_in, vnames[('nonzero', a.base)], a.ident, f)
            else:
                kind = 'dv' if ('div' in op or 'mod' in op) else 'ar'
                n = len(ap)
                call = '%s "%s" %s %s (o2_%s %s)' % (
                    kind, name, s_in, vnames[('arith', a.base)], a.ident, f)
        elif cls == 'shift':
            sc = shift_cases(a)
            n = len(sc)
            unspec = len([1 for (_, c) in sc if not (0 <= c < shift_limit(a))])
            call = 'sh "%s" ~limit:%d %s %s (os_%s %s)' % (
                name, shift_limit(a), s_in, vnames[('shift', a.prim)], a.ident, f)
        else:
            n = len(pairs(a.width, CMP_EXTRA))
            call = '%s "%s" %s %s (%s_%s %s)' % (
                'cm' if cls == 'icmp' else 'c3', name, s_in, vnames[('icmp', a.base)],
                'ob' if cls == 'icmp' else 'oc', a.ident, f)
        body += fmt_body(2, call, ';')
        total += n
        stats.append((name, cls, n, unspec, not_run))
        nr = '' if not not_run else ' (%d divisions by zero not run)' % not_run
        if unspec:
            ref.append('%s: %d specified cases: passed (%d unspecified not checked)%s'
                       % (name, n - unspec, unspec, nr))
        else:
            ref.append('%s: %d cases: passed%s' % (name, n, nr))
    last = '  print_endline "%d primitives, %d cases"' % (len(sel), total)
    ref.append('%d primitives, %d cases' % (len(sel), total))
    text = '\n'.join(
        [HEADER.replace('@N_PRIMS@', str(len(sel))).rstrip('\n'), ''] + observers()
        + ['(* Inputs: [u_B] for neg succ pred bswap not, [a_B] for the other',
           '   arithmetic, [z_B] for unsafe div and mod, [c_B] for the comparisons,',
           '   [s_T] for the shifts, [k_B_d] for a cast to a narrower type of width d',
           '   and [k_B] for the other casts, where B is the base type of the boxed',
           '   inputs *)']
        + V.defs + ob + ['(* The primitives *)'] + exts + ['', 'let () ='] + body
        + [last]) + '\n'
    for l in text.split('\n'):
        if len(l) > WIDTH:
            raise SystemExit('generated line over %d columns: %s' % (WIDTH, l))
    return text, stats, '\n'.join(ref) + '\n', total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out', help='the .ml file to write')
    ap.add_argument('--reference', help='the .reference file to write')
    ap.add_argument('--scalar-ml', help='typing/scalar.ml, to check the lists against')
    ap.add_argument('--check-names', metavar='OCAMLOPT',
                    help='check every name with this compiler\'s Scalar.Operation')
    ap.add_argument('--workdir', help='empty directory for --check-names')
    ap.add_argument('--only', default='', help='regexp: generate a subset (debugging)')
    ap.add_argument('--stats', help='write primitive/class/cases/unspecified/not_run')
    a = ap.parse_args()
    if a.scalar_ml:
        check_against_scalar_ml(a.scalar_ml)
    ops = enumerate_ops()
    if a.check_names:
        if not a.workdir:
            raise SystemExit('--check-names needs --workdir')
        check_names(ops, a.check_names, a.workdir)
    sel = [o for o in ops if re.search(a.only, o[0])] if a.only else ops
    text, stats, ref, total = generate(sel)
    with open(a.out, 'w') as fh:
        fh.write(text)
    if a.reference:
        with open(a.reference, 'w') as fh:
            fh.write(ref)
    if a.stats:
        with open(a.stats, 'w') as fh:
            fh.write('primitive\tclass\tcases\tunspecified\tnot_run\n')
            for s in stats:
                fh.write('%s\t%s\t%d\t%d\t%d\n' % s)
    print('%d primitives, %d cases' % (len(sel), total), file=sys.stderr)


if __name__ == '__main__':
    main()
