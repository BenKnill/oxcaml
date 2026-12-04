#!/usr/bin/env bash
# Run the z3 checks here (algebraic_rules.py, float_annotations.py) and
# compare their output with the .expect-output files next to them.
# `make check-flambda2-z3` and `make promote-flambda2-z3` call this.
#
#   check.sh            exit 1 if an output differs from its .expect-output
#                       (the diff is shown) or a script exits non-zero
#   check.sh --promote  write the new outputs into the .expect-output files
#
# With --lowering it runs the checks that need a compiler instead:
# validate_lowering.py (the Cmm of each primitive of the model of
# algebraic_rules.py), validate_lowering_extra.py (the Cmm of byte swaps,
# conversions and float primitives) and validate_instances.py (the Cmm of
# instances of the rewrite rules, of each binary primitive with a constant
# operand, and of compositions of two primitives).
# `make check-flambda2-lowering` and `make promote-flambda2-lowering` call
# it.  OCAMLOPT selects the compiler; by default it is
# $OXCAML_INSTALL/bin/ocamlopt.opt (OXCAML_INSTALL defaults to _install at
# the root of the tree), run with OCAMLLIB pointing at its library unless
# OCAMLLIB is set.  The expected outputs are those of the compiler built
# from this tree.
#
# The outputs name rules by id, not by line, so moving code does not change
# them: a difference means a rule, an annotation or a verdict changed.
#
# The checks need Python 3 with the z3 module (pip install z3-solver).
# PYTHON selects the interpreter (default python3).  If it cannot import z3,
# this says so and exits 0, so the target is harmless where z3 is not
# installed; Z3_REQUIRED=1 makes that an error instead.

set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}

promote=false
lowering=false
for arg in "$@"; do
  case "$arg" in
    --promote) promote=true ;;
    --lowering) lowering=true ;;
    *) echo "usage: $0 [--lowering] [--promote]" >&2; exit 2 ;;
  esac
done

if ! "$python" -c 'import z3' 2> /dev/null; then
  why="$python cannot import z3 (pip install z3-solver, or set PYTHON)"
  name="flambda2 z3 checks"
  [ "$lowering" = true ] && name="flambda2 lowering checks"
  if [ "${Z3_REQUIRED-}" = 1 ]; then
    echo "error: $name: $why" >&2
    exit 1
  fi
  echo "$name: SKIPPED: $why"
  exit 0
fi

checks="algebraic_rules float_annotations"
args=()
what="flambda2 z3 checks"
promote_target=promote-flambda2-z3
if [ "$lowering" = true ]; then
  checks="validate_lowering validate_lowering_extra validate_instances"
  what="flambda2 lowering checks"
  promote_target=promote-flambda2-lowering
  ocamlopt=${OCAMLOPT-}
  if [ -z "$ocamlopt" ]; then
    install=${OXCAML_INSTALL:-$(cd "$here/../../.." && pwd)/_install}
    ocamlopt=$install/bin/ocamlopt.opt
    export OCAMLLIB="${OCAMLLIB:-$install/lib/ocaml}"
  fi
  if [ ! -x "$ocamlopt" ]; then
    echo "error: $what: no compiler at $ocamlopt (build and install" \
      "one, or set OCAMLOPT)" >&2
    exit 1
  fi
  args=(--ocamlopt "$ocamlopt")
fi

status=0
for check in $checks; do
  expect="$here/$check.expect-output"
  rc=0
  # Command substitution drops the final newline; printf puts it back.
  out=$("$python" "$here/$check.py" ${args[@]+"${args[@]}"}) || rc=$?
  if [ "$promote" = true ]; then
    if [ "$rc" -ge 2 ]; then
      printf '%s\n' "$out" >&2
      echo "$check.py could not read the rules: $check.expect-output" \
        "not changed" >&2
      status=1
      continue
    fi
    printf '%s\n' "$out" > "$expect"
    echo "promoted $check.expect-output"
  elif ! printf '%s\n' "$out" \
      | diff -u -L "$check.expect-output" -L "$check.py output" "$expect" -
  then
    echo "$check.py: output differs from $check.expect-output" \
      "(make $promote_target accepts it)" >&2
    status=1
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$check.py exited with status $rc" >&2
    status=1
  fi
done

if [ "$status" -eq 0 ] && [ "$promote" = false ]; then
  echo "$what: OK (outputs match the .expect-output files)"
fi
exit "$status"
