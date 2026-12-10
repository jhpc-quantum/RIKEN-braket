# Constant self-reference assessment

This assessment supports [issue #769](https://github.com/jhpc-quantum/RIKEN-braket/issues/769). OpenQASM requires constant initializers to be compatible constant expressions and requires symbols to be defined before use. See [constant expressions](https://openqasm.com/language/types.html#compile-time-constants) and [scope](https://openqasm.com/language/scope.html).

## Observed behavior

Small converter probes on the current branch produced the following results:

| Declaration or form | Result |
| --- | --- |
| Direct `const int`, `uint`, `float`, or `complex` self-reference | Accepted |
| `const int N=N+1`, `const uint[4] N=N+1`, or `const int N=int(N)` | Accepted |
| Self-reference in a short-circuited Boolean expression inside an integer cast | Accepted |
| Direct `const bool`, scalar `bit`, `bit[2]`, or `angle[4]` self-reference | Rejected with a missing-variable error |
| Forward reference to another constant | Rejected with a missing-variable error |
| Local `const int` shadowing an already declared outer `N` via `N+1` | Accepted and uses the outer value |
| `const uint[N] N=1`, `const int[N] N=1`, `const bit[N] N="1"`, or `const angle[N] N=0.0` | Rejected with a missing-variable error |
| `const float[N] N=1.0` | Accepted; existing scalar float widths are not validated or enforced |

These probes establish specific examples, not exhaustive behavior. In particular, direct rejection in one specialized path does not prove all nested or skipped forms are rejected.

## Cause and implementation considerations

`visit_ConstantDeclaration` registers the source name and invokes `__make_constant_variable` before evaluating generic numeric initializers. That helper publishes zero-filled INT, UINT, REAL, and COMPLEX entries. A self-reference can therefore see the fabricated value. Boolean constants do not publish a placeholder, and scalar-bit, bit-register, and angle constants use separate paths that publish their values only after successful evaluation.

The fix should reserve the identifier for duplicate checking but prevent initializer analysis and evaluation from reading the constant being declared. Publishing only after a successful evaluation is preferable if the existing conversion and width metadata can be retained without exposing a placeholder. It must account for casts, nested expressions, function arguments, and short-circuit branches: an invalid dependency cannot become valid merely because evaluation skips an operand. Explicit type-width expressions also need a self-reference check, including currently ignored float/complex widths, without claiming that broader width enforcement is implemented.

Local constants are renamed by lexical binding before conversion. In a valid shadowing initializer, a reference to the enclosing constant resolves to the enclosing name, not the new local's generated name. Any dependency check must operate on these resolved identities and preserve that behavior, including nested blocks and loops. Source-order visibility and forward-reference rejection must remain intact.

## Proposed next steps

1. Add regression tests for direct and nested self-reference across supported constant types, short-circuit operands, casts and calls, and explicit widths. Include valid references to earlier constants, valid local shadowing, forward references, runtime dependencies, and skipped control-flow bodies.
2. Refactor publication or add equivalent identity-aware validation before evaluation; reject invalid references without partial output. Preserve existing error handling and all supported constant conversions.
3. Run the full converter suite and relevant bra numerical checks. Document only the relevant self-reference behavior; do not imply that explicit floating-point widths are otherwise enforced.

General float/complex width validation and precision enforcement are separate limitations. If a fix cannot safely address references in these width expressions without broadening semantics, retain an explicit documented limitation rather than silently treating the declaration as valid.
