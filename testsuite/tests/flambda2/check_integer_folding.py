#!/usr/bin/env python3
"""Check that every case of integer_folding.ml is folded at compile time.

The test compares each primitive applied to literals (meant to be folded by
Flambda 2) with the same primitive applied at run time.  If a change to the test,
its generator or the compiler's inlining left some literal cases unfolded, the
test would still pass, comparing run time with run time.  This script reads the
-dflambda output of the test and fails unless, for every primitive in
integer_folding.reference, the function that tests it builds its cases as one
array of statically allocated constants.

Usage, from a directory holding integer_folding.ml (default level; the same
with -O3):

  ocamlopt.opt -nostdlib -I LIB -I LIB/stdlib_stable stdlib_stable.cmxa \
    -dcanonical-ids -dflambda -c integer_folding.ml 2> dflambda.txt
  python3 check_integer_folding.py dflambda.txt integer_folding.reference

where LIB is the installed compiler's lib/ocaml.  For each function given to
[run] (a code block of the -dflambda output that calls [test]) it checks that:
  1. the body binds exactly one computed variable, a Make_array (besides the
     Begin/End_try_region markers left where a folded division by zero was
     caught), and has no let_cont, switch or Invalid and exactly one apply, the
     call to [test];
  2. every Make_array argument is a symbol defined as a static constant: an
     Immutable_block whose fields are integers or such symbols, or a boxed
     integer or string constant;
  3. there are as many Make_array arguments as the reference says the
     primitive has cases (specified and unspecified);
  4. the op passed to [test] (the run-time side) computes something.
The primitive is the constant string passed to [test] as its name.  Functions
whose name argument is not a constant are the helpers' own copies, compiled in
case they are called from elsewhere; they are counted, not checked.
"""
import argparse, re, sys

# Bookkeeping left by a folded [match ... with exception]: it computes nothing.
REGION_MARKERS = {'Begin_try_region', 'Begin_try_region_ghost', 'End_try_region',
                  'End_try_region_ghost'}
SYMBOL = re.compile(r'((?:Integer_folding\.)?camlInteger_folding__[^\s()]+)')
SYM = r'(?:Integer_folding\.)?camlInteger_folding__\S+?'
DEF_RE = re.compile(r'^(\s*)(' + SYM + r')( ↤)?(?: =(.*))?$')


class Defs:
    """Index of every definition `NAME = (...)` / `NAME ↤ (...) = (...)` in the
    flattened dump (the printer stops indenting at column 68, so indentation cannot
    delimit definitions).  get(name) returns (offset, 0, [body]) where body is the
    balanced, string-aware s-expression after `=`."""
    DEF = re.compile(r'((?:Integer_folding\.)?camlInteger_folding__[^\s()]+?)'
                     r'(?: ↤ \([^()]*\))? = (?=\()')

    def __init__(self, lines):
        self.text = ' '.join(l.strip() for l in lines)
        self.at = {}
        for m in self.DEF.finditer(self.text):
            self.at[m.group(1)] = m.end()
        self.cache = {}

    def __contains__(self, name):
        return name in self.at

    def names(self):
        return self.at.keys()

    def get(self, name):
        if name not in self.at:
            return None
        if name in self.cache:
            return self.cache[name]
        t, k = self.text, self.at[name]
        depth, n, instr = 0, len(t), False
        j = k
        while j < n:
            ch = t[j]
            if instr:
                if ch == '\\':
                    j += 1
                elif ch == '"':
                    instr = False
            elif ch == '"':
                instr = True
            elif ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    break
            j += 1
        r = (k, 0, [t[k:j + 1]])
        self.cache[name] = r
        return r


def norm(sym):
    return sym if sym.startswith('Integer_folding.') else 'Integer_folding.' + sym


def is_static(defs, sym, seen):
    sym = norm(sym)
    if sym in seen:
        return seen[sym]
    seen[sym] = False
    d = defs.get(sym)
    if d is None:
        return False
    text = ' '.join(x.strip() for x in d[2]).strip()
    ok = False
    if re.match(r'^\((Boxed_int32|Boxed_int64|Boxed_nativeint) -?\d+\)$', text):
        ok = True
    elif text.startswith('(Immutable_string '):
        ok = True
    elif text.startswith('(Immutable_block '):
        # strip debuginfo, then fields must be ints or symbols
        t = re.sub(r'\b[\w.]+\.ml:[\d,\-;]+(?:[\w.]+\.ml:[\d,\-]+;?)*', '', text)
        if re.search(r'\S+/\d+\w*', t):          # a variable inside: not static
            ok = False
        else:
            subs = SYMBOL.findall(t)
            ok = all(is_static(defs, s, seen) for s in subs)
    seen[sym] = ok
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump', help='the -dflambda output (stderr of ocamlopt)')
    ap.add_argument('reference', help='integer_folding.reference')
    ap.add_argument('--out', help='also write a per-primitive table (TSV) here')
    a = ap.parse_args()
    lines = open(a.dump, encoding='utf-8').read().split('\n')
    defs = Defs(lines)
    expected = {}
    order = []
    for l in open(a.reference).read().split('\n'):
        m = re.match(r'(%\S+): (\d+) (?:specified )?cases: passed'
                     r'(?: \((\d+) unspecified not checked\))?', l)
        if m:
            expected[m.group(1)] = int(m.group(2)) + int(m.group(3) or 0)
            order.append(m.group(1))
    if not order:
        sys.exit('no primitive lines in ' + a.reference)
    found = {}
    problems = []
    generic = []
    seen = {}
    for name in list(defs.names()):
        if not re.search(r'camlInteger_folding__fn\[integer_folding\.ml:[\d,\-]+\]'
                         r'_\d+_\d+_code$', name):
            continue
        i, ind, body = defs.get(name)
        text = '\n'.join(body)
        if body[0].startswith('(Deleted)'):
            continue
        if not re.search(r'camlInteger_folding__test_inner_\d+', text):
            continue
        heads = re.findall(r'\S+/\d+\w* #\w+ = \(+([A-Za-z_]+)', text)
        n_binds = len(re.findall(r'\S+/\d+\w* #\w+ =', text))
        markers = [h for h in heads if h in REGION_MARKERS]
        binds = [h for h in heads if h not in REGION_MARKERS]
        if len(heads) != n_binds:
            binds.append('UNPARSED')
        applies = text.count('(apply')
        bad_kw = [kw for kw in ('let_cont', 'switch', 'Invalid', 'invalid')
                  if kw in text]
        mk = text.find('(Make_array')
        args = []
        if mk >= 0:
            seg = text[mk:]
            end = seg.find('integer_folding.ml:')
            args = SYMBOL.findall(seg[:end])
        # The arguments of the call to test (name, specified, not_run, show_input, show,
        # op, cases): read the balanced group after "(Some ...test_inner...)<k><k>".
        am = re.search(r'\(\(\(Some [^)]*test_inner[^)]*\)〈[^〉]*〉《[^》]*》\(', text)
        app_args = []
        if am:
            j = am.end() - 1
            k, depth = j, 0
            while k < len(text):
                depth += (text[k] == '(') - (text[k] == ')')
                if depth == 0:
                    break
                k += 1
            app_args = re.findall(
                r'((?:Integer_folding\.)?camlInteger_folding__[^\s()〈《]+)',
                text[j:k + 1])
        # the first argument is the primitive's name, a constant string; a function
        # whose name argument is not a constant is a helper's own (generic) copy
        prim = None
        d0 = defs.get(norm(app_args[0])) if app_args else None
        if d0:
            mm = re.search(r'\(Immutable_string "([^"]*)"\)', ' '.join(d0[2]))
            if mm and mm.group(1).startswith('%'):
                prim = mm.group(1)
        if prim is None:
            generic.append(name)
            continue
        # op is the last symbol argument (cases, the Make_array, is a variable)
        ops = app_args[-1:]
        static = [is_static(defs, s, seen) for s in args]
        op_binds = -1
        if len(ops) == 1:
            d = defs.get(norm(ops[0]))
            code = (re.search(r'(camlInteger_folding__\S+?_\d+_\d+_code)\)',
                              ' '.join(d[2])) if d else None)
            if code and code.group(1) in defs:
                op_body = '\n'.join(defs.get(code.group(1))[2])
                op_binds = len(re.findall(r'(\S+/\d+\w*) #\w+ =', op_body))
        rec = dict(prim=prim, line=i + 1, binds=len(binds), heads=sorted(set(binds)),
                   markers=len(markers), applies=applies, bad=bad_kw,
                   n_args=len(args), all_static=all(static) and len(args) > 0,
                   n_static=sum(static), op_binds=op_binds)
        if prim in found:
            problems.append('duplicate function for %s' % prim)
        found[prim] = rec
    rows = []
    ok_count = 0
    for p in order:
        r = found.get(p)
        if r is None:
            problems.append('%s: no per-primitive function found' % p)
            rows.append((p, expected[p], '-', '-', '-', '-', '-', 'MISSING'))
            continue
        ok = (r['binds'] == 1 and r['heads'] == ['Make_array'] and r['applies'] == 1
              and not r['bad'] and r['all_static'] and r['n_args'] == expected[p]
              and r['op_binds'] >= 1)
        if ok:
            ok_count += 1
        else:
            problems.append('%s: %r (expected %d cases)' % (p, r, expected[p]))
        rows.append((p, expected[p], r['n_args'], r['n_static'], r['binds'],
                     r['markers'], r['op_binds'], 'folded' if ok else 'NOT PROVED'))
    extra = [p for p in found if p not in expected]
    for p in extra:
        problems.append('unexpected function for %s' % p)
    total_cases = sum(expected.values())
    total_static = sum(found[p]['n_static'] for p in order if p in found)
    summary = ('%d of %d primitives: every case a static constant; %d of %d cases'
               ' static; %d problems; %d generic helper copies skipped (name argument'
               ' not a constant)' % (ok_count, len(order), total_static, total_cases,
                              len(problems), len(generic)))
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write('primitive\tcases\tmake_array_args\tstatic_args\tbindings'
                     '\ttry_region_markers\top_bindings\tverdict\n')
            for r in rows:
                fh.write('\t'.join(str(x) for x in r) + '\n')
            fh.write('# ' + summary + '\n')
            for pr in problems:
                fh.write('# PROBLEM ' + pr + '\n')
    for pr in problems[:20]:
        print('PROBLEM', pr)
    print(summary)
    sys.exit(0 if not problems and ok_count == len(order) else 1)


if __name__ == '__main__':
    main()
