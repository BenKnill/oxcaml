(* TEST
 arch64;
 flambda2;
 include stdlib_stable;
 stderr = "${test_build_directory}/float_int_conversion_folding.unspecified";
 native;
*)

(* Compile-time folding of int <-> float conversions must agree with run time.

   number_adjuncts.ml states that the Flambda 2 constant folding of
   int <-> float conversions "should always match that of runtime evaluation
   by the processor", and its CR asks for that to be machine-checked.  This test
   applies every int <-> float and int <-> float32 conversion primitive (all
   integer widths, boxed and unboxed spellings) to edge-case inputs, twice:
   once to a literal, which Flambda 2 folds, and once to the same value hidden
   behind [Sys.opaque_identity], which runs the generated code.  The two
   results must have the same bit pattern.

   Inputs: integers at and next to the bounds of each width, powers of two,
   the round-to-nearest ties of float32 and float64 (including values that
   double-round through float64, as in oxcaml#6474), and floats at and around
   the bounds of each integer width, +-0, subnormals, infinities and NaNs.

   OCaml leaves a float -> int conversion unspecified when the input is NaN or
   its truncation does not fit the destination width.  Those cases are
   written to stderr (float_int_conversion_folding.unspecified in the test
   build directory) and are asserted only when [check_unspecified] is true;
   stdout, which is compared with the reference, only shows per-primitive
   counts and failures. *)

(* Folding is meant to match the processor even on unspecified inputs (see
   number_adjuncts.ml), but the %int32*_of_float* primitives currently fold
   NaN and out-of-range inputs to the C cast's value, while the generated code
   converts to 64 bits and keeps the low 32 bits.  So these cases are only
   printed. *)
let check_unspecified = false

external f32_of_f64 : float -> float32 = "%float32_of_float"

module Float32 = Stdlib_stable.Float32
module Int8 = Stdlib_stable.Int8
module Int16 = Stdlib_stable.Int16

(* Exact printers *)
let show_float x = Printf.sprintf "0x%016Lx" (Int64.bits_of_float x)

let show_float32 x = Printf.sprintf "0x%08lx" (Float32.to_bits x)

let show_int = Int.to_string

let show_int8 x = Int.to_string (Int8.to_int x)

let show_int16 x = Int.to_string (Int16.to_int x)

let show_int32 = Int32.to_string

let show_int64 = Int64.to_string

let show_nativeint = Nativeint.to_string

let input_float x = Printf.sprintf "%h (%s)" x (show_float x)

let input_float32 x =
  Printf.sprintf "%h (float32 %s)" (Float32.to_float x) (show_float32 x)

(* OCaml specifies a float -> int conversion when the input is not NaN and its
   truncation fits in the destination's [bits]. *)
let fits ~bits x =
  let t = Float.trunc x and bound = Float.ldexp 1.0 (bits - 1) in
  t >= -.bound && t < bound

let fits32 ~bits x = fits ~bits (Float32.to_float x)

type ('a, 'b) test =
  { name : string;
    specified : 'a -> bool;
    show_input : 'a -> string;
    show : 'b -> string;
    mutable n_specified : int;
    mutable n_unspecified : int;
    mutable failed : int
  }

let start name ~specified ~show_input ~show =
  { name; specified; show_input; show; n_specified = 0; n_unspecified = 0;
    failed = 0 }

(* [x] is the input; [folded] and [runtime] are the results of the conversion
   applied to the literal (folded by Flambda 2) and to [Sys.opaque_identity]
   of it. *)
let[@inline never] check t x folded runtime =
  let folded = t.show folded and runtime = t.show runtime in
  let same = String.equal folded runtime in
  let specified = t.specified x in
  if specified
  then t.n_specified <- t.n_specified + 1
  else begin
    t.n_unspecified <- t.n_unspecified + 1;
    Printf.eprintf "%s %s: folded %s, run time %s%s\n" t.name
      (t.show_input x) folded runtime
      (if same then "" else "  DIFFERS")
  end;
  if (not same) && (specified || check_unspecified)
  then begin
    t.failed <- t.failed + 1;
    Printf.printf "FAILED: %s %s: folded %s, run time %s\n" t.name
      (t.show_input x) folded runtime
  end

let finish t =
  let verdict = if t.failed = 0 then "passed" else "FAILED" in
  if t.n_unspecified = 0
  then Printf.printf "%s: %d cases: %s\n" t.name t.n_specified verdict
  else if check_unspecified
  then
    Printf.printf "%s: %d specified + %d unspecified cases: %s\n" t.name
      t.n_specified t.n_unspecified verdict
  else
    Printf.printf "%s: %d specified cases: %s (%d unspecified not checked)\n"
      t.name t.n_specified verdict t.n_unspecified

(* Each primitive is tested in a function of its own, to keep the functions
   the compiler sees small. *)
let[@inline never] run f = f ()

let[@inline always] int_to_float name inputs show_input show conv =
  let t = start name ~specified:(fun _ -> true) ~show_input ~show in
  inputs (fun [@inline always] x ->
      check t x (conv x) (conv (Sys.opaque_identity x)));
  finish t

let[@inline always] float_to_int name inputs fits show_input ~bits show conv =
  let t = start name ~specified:(fits ~bits) ~show_input ~show in
  inputs (fun [@inline always] x ->
      check t x (conv x) (conv (Sys.opaque_identity x)));
  finish t

(* Boxing, so that every primitive is tested through a boxed interface *)
external unbox_int8 : int8 -> int8# = "%untag_int8"
external box_int8 : int8# -> int8 = "%tag_int8"
external unbox_int16 : int16 -> int16# = "%untag_int16"
external box_int16 : int16# -> int16 = "%tag_int16"
external unbox_int32 : int32 -> int32_u = "%unbox_int32"
external box_int32 : int32_u -> int32 = "%box_int32"
external unbox_int64 : int64 -> int64_u = "%unbox_int64"
external box_int64 : int64_u -> int64 = "%box_int64"
external unbox_nativeint : nativeint -> nativeint_u = "%unbox_nativeint"
external box_nativeint : nativeint_u -> nativeint = "%box_nativeint"
external unbox_int : int -> int# = "%untag_int"
external box_int : int# -> int = "%tag_int"
external unbox_float : float -> float# = "%unbox_float"
external box_float : float# -> float = "%box_float"
external unbox_float32 : float32 -> float32_u = "%unbox_float32"
external box_float32 : float32_u -> float32 = "%box_float32"

(* Inputs.  Each [f] call sees a literal once these functions are inlined. *)
let[@inline always] int8_inputs f =
  f (-128s); f (-127s); f (-3s); f (-2s); f (-1s); f 0s; f 1s; f 2s; f 3s;
  f 126s; f 127s

let[@inline always] int16_inputs f =
  f (-32768S); f (-32767S); f (-129S); f (-128S); f (-127S); f (-3S); f (-2S);
  f (-1S); f 0S; f 1S; f 2S; f 3S; f 127S; f 128S; f 129S; f 32766S; f 32767S

let[@inline always] int32_inputs f =
  f (-2147483648l); f (-2147483647l); f (-16777220l); f (-16777219l);
  f (-16777218l); f (-16777217l); f (-16777216l); f (-16777215l); f (-32769l);
  f (-32768l); f (-32767l); f (-129l); f (-128l); f (-127l); f (-3l); f (-2l);
  f (-1l); f 0l; f 1l; f 2l; f 3l; f 127l; f 128l; f 129l; f 32767l; f 32768l;
  f 32769l; f 16777215l; f 16777216l; f 16777217l; f 16777218l; f 16777219l;
  f 16777220l; f 2147483646l; f 2147483647l

let[@inline always] int64_inputs f =
  f (-9223372036854775808L); f (-9223372036854775807L);
  f (-4611686293305294849L); f (-4611686018427387905L);
  f (-4611686018427387904L); f (-4611686018427387903L);
  f (-2305843421530554369L); f (-2305843421530554368L);
  f (-2305843421530554367L); f (-2305843146652647425L);
  f (-2305843146652647424L); f (-2305843146652647423L);
  f (-2305843009213694721L); f (-2305843009213694720L);
  f (-2305843009213694719L); f (-2305843009213694209L);
  f (-2305843009213694208L); f (-2305843009213694207L);
  f (-18014399583223809L); f (-9007199254740996L); f (-9007199254740995L);
  f (-9007199254740994L); f (-9007199254740993L); f (-9007199254740992L);
  f (-9007199254740991L); f (-2147484033L); f (-2147484032L); f (-2147484031L);
  f (-2147483777L); f (-2147483776L); f (-2147483775L); f (-2147483649L);
  f (-2147483648L); f (-2147483647L); f (-16777220L); f (-16777219L);
  f (-16777218L); f (-16777217L); f (-16777216L); f (-16777215L); f (-32769L);
  f (-32768L); f (-32767L); f (-129L); f (-128L); f (-127L); f (-3L); f (-2L);
  f (-1L); f 0L; f 1L; f 2L; f 3L; f 127L; f 128L; f 129L; f 32767L; f 32768L;
  f 32769L; f 16777215L; f 16777216L; f 16777217L; f 16777218L; f 16777219L;
  f 16777220L; f 2147483647L; f 2147483648L; f 2147483649L; f 2147483775L;
  f 2147483776L; f 2147483777L; f 2147484031L; f 2147484032L; f 2147484033L;
  f 9007199254740991L; f 9007199254740992L; f 9007199254740993L;
  f 9007199254740994L; f 9007199254740995L; f 9007199254740996L;
  f 18014399583223809L; f 2305843009213694207L; f 2305843009213694208L;
  f 2305843009213694209L; f 2305843009213694719L; f 2305843009213694720L;
  f 2305843009213694721L; f 2305843146652647423L; f 2305843146652647424L;
  f 2305843146652647425L; f 2305843421530554367L; f 2305843421530554368L;
  f 2305843421530554369L; f 4611686018427387903L; f 4611686018427387904L;
  f 4611686018427387905L; f 4611686293305294849L; f 9223372036854775806L;
  f 9223372036854775807L

let[@inline always] nativeint_inputs f =
  f (-9223372036854775808n); f (-9223372036854775807n);
  f (-4611686293305294849n); f (-4611686018427387905n);
  f (-4611686018427387904n); f (-4611686018427387903n);
  f (-2305843421530554369n); f (-2305843421530554368n);
  f (-2305843421530554367n); f (-2305843146652647425n);
  f (-2305843146652647424n); f (-2305843146652647423n);
  f (-2305843009213694721n); f (-2305843009213694720n);
  f (-2305843009213694719n); f (-2305843009213694209n);
  f (-2305843009213694208n); f (-2305843009213694207n);
  f (-18014399583223809n); f (-9007199254740996n); f (-9007199254740995n);
  f (-9007199254740994n); f (-9007199254740993n); f (-9007199254740992n);
  f (-9007199254740991n); f (-2147484033n); f (-2147484032n); f (-2147484031n);
  f (-2147483777n); f (-2147483776n); f (-2147483775n); f (-2147483649n);
  f (-2147483648n); f (-2147483647n); f (-16777220n); f (-16777219n);
  f (-16777218n); f (-16777217n); f (-16777216n); f (-16777215n); f (-32769n);
  f (-32768n); f (-32767n); f (-129n); f (-128n); f (-127n); f (-3n); f (-2n);
  f (-1n); f 0n; f 1n; f 2n; f 3n; f 127n; f 128n; f 129n; f 32767n; f 32768n;
  f 32769n; f 16777215n; f 16777216n; f 16777217n; f 16777218n; f 16777219n;
  f 16777220n; f 2147483647n; f 2147483648n; f 2147483649n; f 2147483775n;
  f 2147483776n; f 2147483777n; f 2147484031n; f 2147484032n; f 2147484033n;
  f 9007199254740991n; f 9007199254740992n; f 9007199254740993n;
  f 9007199254740994n; f 9007199254740995n; f 9007199254740996n;
  f 18014399583223809n; f 2305843009213694207n; f 2305843009213694208n;
  f 2305843009213694209n; f 2305843009213694719n; f 2305843009213694720n;
  f 2305843009213694721n; f 2305843146652647423n; f 2305843146652647424n;
  f 2305843146652647425n; f 2305843421530554367n; f 2305843421530554368n;
  f 2305843421530554369n; f 4611686018427387903n; f 4611686018427387904n;
  f 4611686018427387905n; f 4611686293305294849n; f 9223372036854775806n;
  f 9223372036854775807n

let[@inline always] int_inputs f =
  f (-4611686018427387904); f (-4611686018427387903); f (-2305843421530554369);
  f (-2305843421530554368); f (-2305843421530554367); f (-2305843146652647425);
  f (-2305843146652647424); f (-2305843146652647423); f (-2305843009213694721);
  f (-2305843009213694720); f (-2305843009213694719); f (-2305843009213694209);
  f (-2305843009213694208); f (-2305843009213694207); f (-18014399583223809);
  f (-9007199254740996); f (-9007199254740995); f (-9007199254740994);
  f (-9007199254740993); f (-9007199254740992); f (-9007199254740991);
  f (-2147484033); f (-2147484032); f (-2147484031); f (-2147483777);
  f (-2147483776); f (-2147483775); f (-2147483649); f (-2147483648);
  f (-2147483647); f (-16777220); f (-16777219); f (-16777218); f (-16777217);
  f (-16777216); f (-16777215); f (-32769); f (-32768); f (-32767); f (-129);
  f (-128); f (-127); f (-3); f (-2); f (-1); f 0; f 1; f 2; f 3; f 127; f 128;
  f 129; f 32767; f 32768; f 32769; f 16777215; f 16777216; f 16777217;
  f 16777218; f 16777219; f 16777220; f 2147483647; f 2147483648; f 2147483649;
  f 2147483775; f 2147483776; f 2147483777; f 2147484031; f 2147484032;
  f 2147484033; f 9007199254740991; f 9007199254740992; f 9007199254740993;
  f 9007199254740994; f 9007199254740995; f 9007199254740996;
  f 18014399583223809; f 2305843009213694207; f 2305843009213694208;
  f 2305843009213694209; f 2305843009213694719; f 2305843009213694720;
  f 2305843009213694721; f 2305843146652647423; f 2305843146652647424;
  f 2305843146652647425; f 2305843421530554367; f 2305843421530554368;
  f 2305843421530554369; f 4611686018427387902; f 4611686018427387903

let[@inline always] float_inputs f =
  f (Int64.float_of_bits 0xfff0000000000000L); f (-0x1.fffffffffffffp+1023);
  f (-0x1.7e43c8800759cp+996); f (-0x1.0000000000001p+64); f (-0x1p+64);
  f (-0x1p+63); f (-0x1.fffffffffffffp+62); f (-0x1p+62);
  f (-0x1.fffffffffffffp+61); f (-0x1.0000000000001p+32); f (-0x1p+32);
  f (-0x1.00000002p+31); f (-0x1.00000001p+31); f (-0x1p+31);
  f (-0x1.fffffffffffffp+30); f (-0x1.fffffffep+30);
  f (-0x1.0000000000001p+16); f (-0x1p+16); f (-0x1.0002p+15);
  f (-0x1.0001p+15); f (-0x1p+15); f (-0x1.fffffffffffffp+14);
  f (-0x1.fffep+14); f (-0x1.0000000000001p+8); f (-0x1p+8); f (-0x1.02p+7);
  f (-0x1.01p+7); f (-0x1p+7); f (-0x1.fffffffffffffp+6); f (-0x1.fep+6);
  f (-0x1.8p+0); f (-0x1p-1); f (-0x1.fffffffffffffp-2);
  f (-0x0.0000000000001p-1022); f 0x0p+0; f (-0x0p+0);
  f 0x0.0000000000001p-1022; f 0x1.fffffffffffffp-2; f 0x1p-1; f 0x1.8p+0;
  f 0x1.fep+6; f 0x1.fffffffffffffp+6; f 0x1p+7; f 0x1.01p+7; f 0x1.02p+7;
  f 0x1p+8; f 0x1.0000000000001p+8; f 0x1.fffep+14; f 0x1.fffffffffffffp+14;
  f 0x1p+15; f 0x1.0001p+15; f 0x1.0002p+15; f 0x1p+16;
  f 0x1.0000000000001p+16; f 0x1.fffffffep+30; f 0x1.fffffffffffffp+30;
  f 0x1p+31; f 0x1.00000001p+31; f 0x1.00000002p+31; f 0x1p+32;
  f 0x1.0000000000001p+32; f 0x1.fffffffffffffp+61; f 0x1p+62;
  f 0x1.fffffffffffffp+62; f 0x1p+63; f 0x1p+64; f 0x1.0000000000001p+64;
  f 0x1.7e43c8800759cp+996; f 0x1.fffffffffffffp+1023;
  f (Int64.float_of_bits 0x7ff0000000000000L);
  f (Int64.float_of_bits 0x7ff0000000000001L);
  f (Int64.float_of_bits 0x7ff8000000000000L);
  f (Int64.float_of_bits 0xfff8000000000000L);
  f (Int64.float_of_bits 0x7ff8000000000001L)

let[@inline always] float32_inputs f =
  f (f32_of_f64 (Int64.float_of_bits 0xfff0000000000000L));
  f (-0x1.fffffep+127s); f (-0x1p+64s); f (-0x1.000002p+63s); f (-0x1p+63s);
  f (-0x1.fffffep+62s); f (-0x1.000002p+62s); f (-0x1p+62s);
  f (-0x1.fffffep+61s); f (-0x1p+32s); f (-0x1.000002p+31s); f (-0x1p+31s);
  f (-0x1.fffffep+30s); f (-0x1p+16s); f (-0x1.0002p+15s);
  f (-0x1.000002p+15s); f (-0x1p+15s); f (-0x1.fffffep+14s); f (-0x1p+8s);
  f (-0x1.02p+7s); f (-0x1.01p+7s); f (-0x1.000002p+7s); f (-0x1p+7s);
  f (-0x1.fffffep+6s); f (-0x1.fep+6s); f (-0x1.8p+0s); f (-0x1p-1s);
  f (-0x1p-149s); f (-0x0p+0s); f 0x0p+0s; f 0x1p-149s; f 0x1p-1s; f 0x1.8p+0s;
  f 0x1.fep+6s; f 0x1.fffffep+6s; f 0x1p+7s; f 0x1.000002p+7s; f 0x1.01p+7s;
  f 0x1.02p+7s; f 0x1p+8s; f 0x1.fffffep+14s; f 0x1p+15s; f 0x1.000002p+15s;
  f 0x1.0002p+15s; f 0x1p+16s; f 0x1.fffffep+30s; f 0x1p+31s;
  f 0x1.000002p+31s; f 0x1p+32s; f 0x1.fffffep+61s; f 0x1p+62s;
  f 0x1.000002p+62s; f 0x1.fffffep+62s; f 0x1p+63s; f 0x1.000002p+63s;
  f 0x1p+64s; f 0x1.fffffep+127s;
  f (f32_of_f64 (Int64.float_of_bits 0x7ff0000000000000L));
  f (f32_of_f64 (Int64.float_of_bits 0x7ff8000000000000L));
  f (f32_of_f64 (Int64.float_of_bits 0xfff8000000000000L));
  f (f32_of_f64 (Int64.float_of_bits 0x7ff8000020000000L))

(* The primitives: 96 = 6 integer types x 2 float types x 2 directions x 2
   boxed/unboxed sources x 2 boxed/unboxed destinations *)
external float_of_int8 : int8 -> float = "%float_of_int8"
external float_of_int8_u : int8# -> float = "%float_of_int8#"
external float_u_of_int8 : int8 -> float# = "%float#_of_int8"
external float_u_of_int8_u : int8# -> float# = "%float#_of_int8#"
external float_of_int16 : int16 -> float = "%float_of_int16"
external float_of_int16_u : int16# -> float = "%float_of_int16#"
external float_u_of_int16 : int16 -> float# = "%float#_of_int16"
external float_u_of_int16_u : int16# -> float# = "%float#_of_int16#"
external float_of_int32 : int32 -> float = "%float_of_int32"
external float_of_int32_u : int32_u -> float = "%float_of_int32#"
external float_u_of_int32 : int32 -> float# = "%float#_of_int32"
external float_u_of_int32_u : int32_u -> float# = "%float#_of_int32#"
external float_of_int64 : int64 -> float = "%float_of_int64"
external float_of_int64_u : int64_u -> float = "%float_of_int64#"
external float_u_of_int64 : int64 -> float# = "%float#_of_int64"
external float_u_of_int64_u : int64_u -> float# = "%float#_of_int64#"
external float_of_nativeint : nativeint -> float = "%float_of_nativeint"
external float_of_nativeint_u : nativeint_u -> float = "%float_of_nativeint#"
external float_u_of_nativeint : nativeint -> float# = "%float#_of_nativeint"
external float_u_of_nativeint_u : nativeint_u -> float#
  = "%float#_of_nativeint#"
external float_of_int : int -> float = "%float_of_int"
external float_of_int_u : int# -> float = "%float_of_int#"
external float_u_of_int : int -> float# = "%float#_of_int"
external float_u_of_int_u : int# -> float# = "%float#_of_int#"
external float32_of_int8 : int8 -> float32 = "%float32_of_int8"
external float32_of_int8_u : int8# -> float32 = "%float32_of_int8#"
external float32_u_of_int8 : int8 -> float32_u = "%float32#_of_int8"
external float32_u_of_int8_u : int8# -> float32_u = "%float32#_of_int8#"
external float32_of_int16 : int16 -> float32 = "%float32_of_int16"
external float32_of_int16_u : int16# -> float32 = "%float32_of_int16#"
external float32_u_of_int16 : int16 -> float32_u = "%float32#_of_int16"
external float32_u_of_int16_u : int16# -> float32_u = "%float32#_of_int16#"
external float32_of_int32 : int32 -> float32 = "%float32_of_int32"
external float32_of_int32_u : int32_u -> float32 = "%float32_of_int32#"
external float32_u_of_int32 : int32 -> float32_u = "%float32#_of_int32"
external float32_u_of_int32_u : int32_u -> float32_u = "%float32#_of_int32#"
external float32_of_int64 : int64 -> float32 = "%float32_of_int64"
external float32_of_int64_u : int64_u -> float32 = "%float32_of_int64#"
external float32_u_of_int64 : int64 -> float32_u = "%float32#_of_int64"
external float32_u_of_int64_u : int64_u -> float32_u = "%float32#_of_int64#"
external float32_of_nativeint : nativeint -> float32 = "%float32_of_nativeint"
external float32_of_nativeint_u : nativeint_u -> float32
  = "%float32_of_nativeint#"
external float32_u_of_nativeint : nativeint -> float32_u
  = "%float32#_of_nativeint"
external float32_u_of_nativeint_u : nativeint_u -> float32_u
  = "%float32#_of_nativeint#"
external float32_of_int : int -> float32 = "%float32_of_int"
external float32_of_int_u : int# -> float32 = "%float32_of_int#"
external float32_u_of_int : int -> float32_u = "%float32#_of_int"
external float32_u_of_int_u : int# -> float32_u = "%float32#_of_int#"
external int8_of_float : float -> int8 = "%int8_of_float"
external int8_of_float_u : float# -> int8 = "%int8_of_float#"
external int8_u_of_float : float -> int8# = "%int8#_of_float"
external int8_u_of_float_u : float# -> int8# = "%int8#_of_float#"
external int16_of_float : float -> int16 = "%int16_of_float"
external int16_of_float_u : float# -> int16 = "%int16_of_float#"
external int16_u_of_float : float -> int16# = "%int16#_of_float"
external int16_u_of_float_u : float# -> int16# = "%int16#_of_float#"
external int32_of_float : float -> int32 = "%int32_of_float"
external int32_of_float_u : float# -> int32 = "%int32_of_float#"
external int32_u_of_float : float -> int32_u = "%int32#_of_float"
external int32_u_of_float_u : float# -> int32_u = "%int32#_of_float#"
external int64_of_float : float -> int64 = "%int64_of_float"
external int64_of_float_u : float# -> int64 = "%int64_of_float#"
external int64_u_of_float : float -> int64_u = "%int64#_of_float"
external int64_u_of_float_u : float# -> int64_u = "%int64#_of_float#"
external nativeint_of_float : float -> nativeint = "%nativeint_of_float"
external nativeint_of_float_u : float# -> nativeint = "%nativeint_of_float#"
external nativeint_u_of_float : float -> nativeint_u = "%nativeint#_of_float"
external nativeint_u_of_float_u : float# -> nativeint_u
  = "%nativeint#_of_float#"
external int_of_float : float -> int = "%int_of_float"
external int_of_float_u : float# -> int = "%int_of_float#"
external int_u_of_float : float -> int# = "%int#_of_float"
external int_u_of_float_u : float# -> int# = "%int#_of_float#"
external int8_of_float32 : float32 -> int8 = "%int8_of_float32"
external int8_of_float32_u : float32_u -> int8 = "%int8_of_float32#"
external int8_u_of_float32 : float32 -> int8# = "%int8#_of_float32"
external int8_u_of_float32_u : float32_u -> int8# = "%int8#_of_float32#"
external int16_of_float32 : float32 -> int16 = "%int16_of_float32"
external int16_of_float32_u : float32_u -> int16 = "%int16_of_float32#"
external int16_u_of_float32 : float32 -> int16# = "%int16#_of_float32"
external int16_u_of_float32_u : float32_u -> int16# = "%int16#_of_float32#"
external int32_of_float32 : float32 -> int32 = "%int32_of_float32"
external int32_of_float32_u : float32_u -> int32 = "%int32_of_float32#"
external int32_u_of_float32 : float32 -> int32_u = "%int32#_of_float32"
external int32_u_of_float32_u : float32_u -> int32_u = "%int32#_of_float32#"
external int64_of_float32 : float32 -> int64 = "%int64_of_float32"
external int64_of_float32_u : float32_u -> int64 = "%int64_of_float32#"
external int64_u_of_float32 : float32 -> int64_u = "%int64#_of_float32"
external int64_u_of_float32_u : float32_u -> int64_u = "%int64#_of_float32#"
external nativeint_of_float32 : float32 -> nativeint = "%nativeint_of_float32"
external nativeint_of_float32_u : float32_u -> nativeint
  = "%nativeint_of_float32#"
external nativeint_u_of_float32 : float32 -> nativeint_u
  = "%nativeint#_of_float32"
external nativeint_u_of_float32_u : float32_u -> nativeint_u
  = "%nativeint#_of_float32#"
external int_of_float32 : float32 -> int = "%int_of_float32"
external int_of_float32_u : float32_u -> int = "%int_of_float32#"
external int_u_of_float32 : float32 -> int# = "%int#_of_float32"
external int_u_of_float32_u : float32_u -> int# = "%int#_of_float32#"

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int8"
      int8_inputs show_int8 show_float
      (fun [@inline always] x ->
        float_of_int8 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int8#"
      int8_inputs show_int8 show_float
      (fun [@inline always] x ->
        float_of_int8_u (unbox_int8 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int8"
      int8_inputs show_int8 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int8 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int8#"
      int8_inputs show_int8 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int8_u (unbox_int8 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int16"
      int16_inputs show_int16 show_float
      (fun [@inline always] x ->
        float_of_int16 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int16#"
      int16_inputs show_int16 show_float
      (fun [@inline always] x ->
        float_of_int16_u (unbox_int16 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int16"
      int16_inputs show_int16 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int16 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int16#"
      int16_inputs show_int16 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int16_u (unbox_int16 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int32"
      int32_inputs show_int32 show_float
      (fun [@inline always] x ->
        float_of_int32 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int32#"
      int32_inputs show_int32 show_float
      (fun [@inline always] x ->
        float_of_int32_u (unbox_int32 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int32"
      int32_inputs show_int32 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int32 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int32#"
      int32_inputs show_int32 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int32_u (unbox_int32 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int64"
      int64_inputs show_int64 show_float
      (fun [@inline always] x ->
        float_of_int64 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int64#"
      int64_inputs show_int64 show_float
      (fun [@inline always] x ->
        float_of_int64_u (unbox_int64 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int64"
      int64_inputs show_int64 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int64 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int64#"
      int64_inputs show_int64 show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int64_u (unbox_int64 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_nativeint"
      nativeint_inputs show_nativeint show_float
      (fun [@inline always] x ->
        float_of_nativeint x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_nativeint#"
      nativeint_inputs show_nativeint show_float
      (fun [@inline always] x ->
        float_of_nativeint_u (unbox_nativeint x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_nativeint"
      nativeint_inputs show_nativeint show_float
      (fun [@inline always] x ->
        box_float (float_u_of_nativeint x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_nativeint#"
      nativeint_inputs show_nativeint show_float
      (fun [@inline always] x ->
        box_float (float_u_of_nativeint_u (unbox_nativeint x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int"
      int_inputs show_int show_float
      (fun [@inline always] x ->
        float_of_int x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float_of_int#"
      int_inputs show_int show_float
      (fun [@inline always] x ->
        float_of_int_u (unbox_int x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int"
      int_inputs show_int show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float#_of_int#"
      int_inputs show_int show_float
      (fun [@inline always] x ->
        box_float (float_u_of_int_u (unbox_int x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int8"
      int8_inputs show_int8 show_float32
      (fun [@inline always] x ->
        float32_of_int8 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int8#"
      int8_inputs show_int8 show_float32
      (fun [@inline always] x ->
        float32_of_int8_u (unbox_int8 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int8"
      int8_inputs show_int8 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int8 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int8#"
      int8_inputs show_int8 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int8_u (unbox_int8 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int16"
      int16_inputs show_int16 show_float32
      (fun [@inline always] x ->
        float32_of_int16 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int16#"
      int16_inputs show_int16 show_float32
      (fun [@inline always] x ->
        float32_of_int16_u (unbox_int16 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int16"
      int16_inputs show_int16 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int16 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int16#"
      int16_inputs show_int16 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int16_u (unbox_int16 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int32"
      int32_inputs show_int32 show_float32
      (fun [@inline always] x ->
        float32_of_int32 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int32#"
      int32_inputs show_int32 show_float32
      (fun [@inline always] x ->
        float32_of_int32_u (unbox_int32 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int32"
      int32_inputs show_int32 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int32 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int32#"
      int32_inputs show_int32 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int32_u (unbox_int32 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int64"
      int64_inputs show_int64 show_float32
      (fun [@inline always] x ->
        float32_of_int64 x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int64#"
      int64_inputs show_int64 show_float32
      (fun [@inline always] x ->
        float32_of_int64_u (unbox_int64 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int64"
      int64_inputs show_int64 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int64 x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int64#"
      int64_inputs show_int64 show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int64_u (unbox_int64 x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_nativeint"
      nativeint_inputs show_nativeint show_float32
      (fun [@inline always] x ->
        float32_of_nativeint x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_nativeint#"
      nativeint_inputs show_nativeint show_float32
      (fun [@inline always] x ->
        float32_of_nativeint_u (unbox_nativeint x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_nativeint"
      nativeint_inputs show_nativeint show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_nativeint x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_nativeint#"
      nativeint_inputs show_nativeint show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_nativeint_u (unbox_nativeint x))))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int"
      int_inputs show_int show_float32
      (fun [@inline always] x ->
        float32_of_int x))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32_of_int#"
      int_inputs show_int show_float32
      (fun [@inline always] x ->
        float32_of_int_u (unbox_int x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int"
      int_inputs show_int show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int x)))

let () =
  run (fun [@inline never] () ->
    int_to_float "%float32#_of_int#"
      int_inputs show_int show_float32
      (fun [@inline always] x ->
        box_float32 (float32_u_of_int_u (unbox_int x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8_of_float"
      float_inputs fits input_float ~bits:8 show_int8
      (fun [@inline always] x ->
        int8_of_float x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8_of_float#"
      float_inputs fits input_float ~bits:8 show_int8
      (fun [@inline always] x ->
        int8_of_float_u (unbox_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8#_of_float"
      float_inputs fits input_float ~bits:8 show_int8
      (fun [@inline always] x ->
        box_int8 (int8_u_of_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8#_of_float#"
      float_inputs fits input_float ~bits:8 show_int8
      (fun [@inline always] x ->
        box_int8 (int8_u_of_float_u (unbox_float x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16_of_float"
      float_inputs fits input_float ~bits:16 show_int16
      (fun [@inline always] x ->
        int16_of_float x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16_of_float#"
      float_inputs fits input_float ~bits:16 show_int16
      (fun [@inline always] x ->
        int16_of_float_u (unbox_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16#_of_float"
      float_inputs fits input_float ~bits:16 show_int16
      (fun [@inline always] x ->
        box_int16 (int16_u_of_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16#_of_float#"
      float_inputs fits input_float ~bits:16 show_int16
      (fun [@inline always] x ->
        box_int16 (int16_u_of_float_u (unbox_float x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32_of_float"
      float_inputs fits input_float ~bits:32 show_int32
      (fun [@inline always] x ->
        int32_of_float x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32_of_float#"
      float_inputs fits input_float ~bits:32 show_int32
      (fun [@inline always] x ->
        int32_of_float_u (unbox_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32#_of_float"
      float_inputs fits input_float ~bits:32 show_int32
      (fun [@inline always] x ->
        box_int32 (int32_u_of_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32#_of_float#"
      float_inputs fits input_float ~bits:32 show_int32
      (fun [@inline always] x ->
        box_int32 (int32_u_of_float_u (unbox_float x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64_of_float"
      float_inputs fits input_float ~bits:64 show_int64
      (fun [@inline always] x ->
        int64_of_float x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64_of_float#"
      float_inputs fits input_float ~bits:64 show_int64
      (fun [@inline always] x ->
        int64_of_float_u (unbox_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64#_of_float"
      float_inputs fits input_float ~bits:64 show_int64
      (fun [@inline always] x ->
        box_int64 (int64_u_of_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64#_of_float#"
      float_inputs fits input_float ~bits:64 show_int64
      (fun [@inline always] x ->
        box_int64 (int64_u_of_float_u (unbox_float x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint_of_float"
      float_inputs fits input_float ~bits:64 show_nativeint
      (fun [@inline always] x ->
        nativeint_of_float x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint_of_float#"
      float_inputs fits input_float ~bits:64 show_nativeint
      (fun [@inline always] x ->
        nativeint_of_float_u (unbox_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint#_of_float"
      float_inputs fits input_float ~bits:64 show_nativeint
      (fun [@inline always] x ->
        box_nativeint (nativeint_u_of_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint#_of_float#"
      float_inputs fits input_float ~bits:64 show_nativeint
      (fun [@inline always] x ->
        box_nativeint (nativeint_u_of_float_u (unbox_float x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int_of_float"
      float_inputs fits input_float ~bits:63 show_int
      (fun [@inline always] x ->
        int_of_float x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int_of_float#"
      float_inputs fits input_float ~bits:63 show_int
      (fun [@inline always] x ->
        int_of_float_u (unbox_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int#_of_float"
      float_inputs fits input_float ~bits:63 show_int
      (fun [@inline always] x ->
        box_int (int_u_of_float x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int#_of_float#"
      float_inputs fits input_float ~bits:63 show_int
      (fun [@inline always] x ->
        box_int (int_u_of_float_u (unbox_float x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8_of_float32"
      float32_inputs fits32 input_float32 ~bits:8 show_int8
      (fun [@inline always] x ->
        int8_of_float32 x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8_of_float32#"
      float32_inputs fits32 input_float32 ~bits:8 show_int8
      (fun [@inline always] x ->
        int8_of_float32_u (unbox_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8#_of_float32"
      float32_inputs fits32 input_float32 ~bits:8 show_int8
      (fun [@inline always] x ->
        box_int8 (int8_u_of_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int8#_of_float32#"
      float32_inputs fits32 input_float32 ~bits:8 show_int8
      (fun [@inline always] x ->
        box_int8 (int8_u_of_float32_u (unbox_float32 x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16_of_float32"
      float32_inputs fits32 input_float32 ~bits:16 show_int16
      (fun [@inline always] x ->
        int16_of_float32 x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16_of_float32#"
      float32_inputs fits32 input_float32 ~bits:16 show_int16
      (fun [@inline always] x ->
        int16_of_float32_u (unbox_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16#_of_float32"
      float32_inputs fits32 input_float32 ~bits:16 show_int16
      (fun [@inline always] x ->
        box_int16 (int16_u_of_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int16#_of_float32#"
      float32_inputs fits32 input_float32 ~bits:16 show_int16
      (fun [@inline always] x ->
        box_int16 (int16_u_of_float32_u (unbox_float32 x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32_of_float32"
      float32_inputs fits32 input_float32 ~bits:32 show_int32
      (fun [@inline always] x ->
        int32_of_float32 x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32_of_float32#"
      float32_inputs fits32 input_float32 ~bits:32 show_int32
      (fun [@inline always] x ->
        int32_of_float32_u (unbox_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32#_of_float32"
      float32_inputs fits32 input_float32 ~bits:32 show_int32
      (fun [@inline always] x ->
        box_int32 (int32_u_of_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int32#_of_float32#"
      float32_inputs fits32 input_float32 ~bits:32 show_int32
      (fun [@inline always] x ->
        box_int32 (int32_u_of_float32_u (unbox_float32 x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64_of_float32"
      float32_inputs fits32 input_float32 ~bits:64 show_int64
      (fun [@inline always] x ->
        int64_of_float32 x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64_of_float32#"
      float32_inputs fits32 input_float32 ~bits:64 show_int64
      (fun [@inline always] x ->
        int64_of_float32_u (unbox_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64#_of_float32"
      float32_inputs fits32 input_float32 ~bits:64 show_int64
      (fun [@inline always] x ->
        box_int64 (int64_u_of_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int64#_of_float32#"
      float32_inputs fits32 input_float32 ~bits:64 show_int64
      (fun [@inline always] x ->
        box_int64 (int64_u_of_float32_u (unbox_float32 x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint_of_float32"
      float32_inputs fits32 input_float32 ~bits:64 show_nativeint
      (fun [@inline always] x ->
        nativeint_of_float32 x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint_of_float32#"
      float32_inputs fits32 input_float32 ~bits:64 show_nativeint
      (fun [@inline always] x ->
        nativeint_of_float32_u (unbox_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint#_of_float32"
      float32_inputs fits32 input_float32 ~bits:64 show_nativeint
      (fun [@inline always] x ->
        box_nativeint (nativeint_u_of_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%nativeint#_of_float32#"
      float32_inputs fits32 input_float32 ~bits:64 show_nativeint
      (fun [@inline always] x ->
        box_nativeint (nativeint_u_of_float32_u (unbox_float32 x))))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int_of_float32"
      float32_inputs fits32 input_float32 ~bits:63 show_int
      (fun [@inline always] x ->
        int_of_float32 x))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int_of_float32#"
      float32_inputs fits32 input_float32 ~bits:63 show_int
      (fun [@inline always] x ->
        int_of_float32_u (unbox_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int#_of_float32"
      float32_inputs fits32 input_float32 ~bits:63 show_int
      (fun [@inline always] x ->
        box_int (int_u_of_float32 x)))

let () =
  run (fun [@inline never] () ->
    float_to_int "%int#_of_float32#"
      float32_inputs fits32 input_float32 ~bits:63 show_int
      (fun [@inline always] x ->
        box_int (int_u_of_float32_u (unbox_float32 x))))
