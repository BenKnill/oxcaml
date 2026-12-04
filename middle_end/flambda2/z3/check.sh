#!/usr/bin/env bash
# Run the z3 checks here (algebraic_rules.py, float_annotations.py) and
# compare their output with the .expect-output files next to them.
# `make check-flambda2-z3` and `make promote-flambda2-z3` call this.
#
#   check.sh            exit 1 if an output differs from its .expect-output
#                       (the diff is shown) or a script exits non-zero
#   check.sh --promote  write the new outputs into the .expect-output files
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
case "${1-}" in
  "") ;;
  --promote) promote=true ;;
  *) echo "usage: $0 [--promote]" >&2; exit 2 ;;
esac

if ! "$python" -c 'import z3' 2> /dev/null; then
  why="$python cannot import z3 (pip install z3-solver, or set PYTHON)"
  if [ "${Z3_REQUIRED-}" = 1 ]; then
    echo "error: flambda2 z3 checks: $why" >&2
    exit 1
  fi
  echo "flambda2 z3 checks: SKIPPED: $why"
  exit 0
fi

status=0
for check in algebraic_rules float_annotations; do
  expect="$here/$check.expect-output"
  rc=0
  # Command substitution drops the final newline; printf puts it back.
  out=$("$python" "$here/$check.py") || rc=$?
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
      "(make promote-flambda2-z3 accepts it)" >&2
    status=1
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$check.py exited with status $rc" >&2
    status=1
  fi
done

if [ "$status" -eq 0 ] && [ "$promote" = false ]; then
  echo "flambda2 z3 checks: OK (outputs match the .expect-output files)"
fi
exit "$status"
