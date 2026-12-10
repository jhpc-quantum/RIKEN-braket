# Block-local integer constant assessment

This assessment supports [issue #767](https://github.com/jhpc-quantum/RIKEN-braket/issues/767). OpenQASM requires a `const` initializer to be a compatible constant expression and disallows later assignment. Local blocks inherit enclosing bindings and allow shadowing. See [compile-time constants](https://openqasm.com/language/types.html#compile-time-constants) and [block scope](https://openqasm.com/language/scope.html#block-scope).

## Current behavior

The local resolver rejects `ast.ConstantDeclaration` in every supported block. It binds and renames mutable declarations and their references before deep-copying the program. Its declaration collection currently contains only mutable declarations; every entry is registered as mutable and later receives a QCX storage slot. Local constants need distinct bookkeeping so they are not declared as runtime variables.

Top-level constants are evaluated during the initialization traversal by `visit_ConstantDeclaration`. Their source types and values live in type-specific maps. During the output traversal, `__declared_constant_variables` tracks which constants have been encountered; readers use it to reject forward references. Unsized `const int` uses the existing native INT bounds and constant arithmetic checks.

An important existing behavior needs care: a probe of `const int N=N;` is accepted at top level because the generic constant path creates its constant storage before evaluating the initializer. The local implementation must not publish a placeholder value to the initializer, nor accidentally change the meaning of an existing top-level declaration. A local initializer must be resolved before its new name is bound; a same-name enclosing constant can then be read, while an unbound self-reference must fail. This is a required check for local constants; the observed top-level behavior warrants separate consideration.

Constant-loop validation runs before unrolling and visits empty bodies without inventing iterator values. Local constant declarations are currently rejected there. Their values need to be available for later declarations and width checks in the same lexical scope even when no iterations execute. Iterator dependency must be rejected before substitution or evaluation, including expanded loops and shadowed iterator names. Local source order, nested scopes, skipped branches, forward references, and read-only enforcement all need explicit tests.

## Proposed stages

1. Support only initialized, unsized scalar `const int` declarations initially. Extend scope resolution and renaming to distinguish local constants from mutable locals, resolve their initializers before binding, and allocate no QCX variable for them.
2. Evaluate constants in lexical declaration order through the existing integer-constant rules, publishing a value only after successful validation. Preserve independent identities for shadowed constants, reject same-scope duplicates and assignments, and make valid values available to later constant expressions and supported width checks. Guard visibility outside the scope and before the declaration.
3. Add a non-executing discovery/validation path for branches, switch arms, and loop bodies, including empty loops. Reject runtime and iterator-dependent initializers before unrolling, even if an iterator has a known expanded value. Ensure independent skipped runtime computations are not evaluated accidentally.
4. Add converter and bra numerical tests for supported scope, compile-time width use, repeated visits, invalid forward/self references and assignments, nested shadowing, and empty loops. Document the supported subset and run the converter and numerical suites.

Sized local constants, other scalar types, local constant bit registers, iterator-dependent constants, and changes to top-level constant semantics remain outside the initial subset unless separately assessed.
