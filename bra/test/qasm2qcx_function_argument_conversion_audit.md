# Built-in function argument conversion order: Stage 1 audit

This assessment supports #808 and the converter policy agreed during #806:
evaluate and convert each built-in function argument before evaluating the
next. It records current behavior without changing the converter. This timing
is a converter policy; the OpenQASM passages examined so far do not explicitly
settle implicit-conversion timing relative to the next argument.

## Observed behavior

On the 32-bit native INT test host, `mod(u,1/z)` reaches division by zero
before checking the first argument's UINT-to-INT conversion when `u` is a
UINT variable, a named UINT constant in a runtime call, a runtime-indexed
UINT array read, or a computed UINT expression, each holding UINT_MAX. The
explicit form `mod(int(u),1/z)` instead reports the conversion error first.
A constant-context `const int R=mod(U,1/0)` with UINT_MAX `U` reports the
first argument's conversion error during conversion. A runtime call inside a
false `&&` RHS completes without executing either check.

A representative specialized rotation probe with an invalid first register
range and an out-of-range UINT distance reached the range bounds failure
first. These probes are not an exhaustive survey of all built-ins, source
types, or specialized expression trees.

## Implementation paths

`__function_call_info` resolves an overload from source types without
evaluating runtime operands. Constant calls then visit and convert each
argument in sequence in `visit_FunctionCall`, respecting the existing
`__evaluate_constant` handling for skipped constant Boolean operands.

Runtime ordinary mathematical calls enter `__visit_runtime_function`, which
visits arguments in order and delegates conversion to
`__runtime_function_operand`. For an INT parameter, that helper can return
the deferred string `:INT:<operand>` without emitting a check. Later
argument evaluation can therefore run before the cast is read by `%=` or
`APPLY`. Other value types can likewise be returned as references or deferred
casts; same-type LVALUEs may not be snapshotted at argument evaluation time.
Nonfinite literal and complex-component paths have special handling that a
fix must preserve rather than forcing values through a lossy conversion.

The runtime function scope saves prior expression state and the set of
already-used temporaries. Its `finally` releases newly acquired temporaries,
except the returned result when successful. Materialized argument temporaries
must stay reserved across subsequent argument evaluation and function
emission, and must be released on failure without releasing enclosing-owned
storage. The result must not alias an argument or a captured destination
index. Repeated calls and nested calls must restore state correctly.

The ordinary shared mathematical path currently has two-argument `mod`
overloads for INT and FLOAT; most other signatures on this path are unary.
`rotl`, `rotr`, and `popcount`, including angle and bit-register variants,
dispatch to specialized paths. Their argument handling must be regression
tested separately; they should not be silently rerouted through generic
lowering. User-defined and external classical functions are outside the
currently supported call subset and outside this fix.

## Proposed implementation and validation

- For the shared runtime path, evaluate each argument and materialize its
  selected parameter-type value before visiting the next argument. Handle
  literal, LVALUE, and TEMPORARY sources and preserve existing overload
  selection, exact integer conversions, complex signed zeros, and nonfinite
  literal behavior. Avoid introducing eager checks on skipped runtime paths.
- Keep all argument values alive through the function operation and release
  them on both success and errors. Preserve caller-owned temporaries and
  expression state. Test indexed destinations and nested calls.
- Test conversion failures versus later zero divisors and bounds errors in
  both orders; compare explicit and implicit casts; cover successful UINT,
  BOOL, INT, REAL, and COMPLEX promotions where supported. Exercise constants
  in runtime calls, true constant contexts, short-circuiting, and branches.
- Run existing unary math, `mod`, rotation, and population-count numerical
  checks with bra, then document the selected conversion-order policy.
