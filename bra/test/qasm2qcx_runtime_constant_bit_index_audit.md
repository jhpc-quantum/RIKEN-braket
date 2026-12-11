# Runtime single-bit reads from constant registers

This assessment supports issue #786. The published OpenQASM specification
describes integer indexing of classical registers and recognizes that register
indices can be runtime values. The live specification explicitly describes a
single integer index of `bit[n]` as yielding scalar `bit`; see [OpenQASM 3.0
types](https://openqasm.com/versions/3.0/language/types.html#classical-bits-and-registers)
and the [live type rules](https://openqasm.com/language/types.html#classical-bits-and-registers).
Local constant registers are a documented converter extension.

## Existing paths

`__runtime_bit_read` and `__runtime_bit_access` read a mutable register's
runtime single index into a temporary with BIT typing. The common
`__capture_array_index` evaluates the index, stores it in an INT temporary,
asserts `-width <= index < width`, and adds the width to a negative index.
Its INT/UINT conversion and size limits must be preserved, including errors
for values not representable by the QCX INT index. The generated checks execute
only when the access is reached.

For constant registers, a direct indexed read currently goes through
`__constant_bit_element` and its static selection path; a runtime index is
rejected. Probes confirmed this for both top-level and local constants. A static
single-index read works, as does a runtime singleton index-set selection
`A[{i}]`, which is a one-bit register rather than a scalar bit. A runtime
single-index expression also cannot initialize a compile-time constant.

`__prepare_constant_bit_lookup` and `__copy_prepared_constant_bit` implement
runtime constant-register reads for index sets and singleton loops. Values that
fit one native UINT word use a literal; wider values are stored in temporary
UINT words. After index capture and validation, the lookup chooses a word and
offset and writes the selected value to a destination. Its output-size guard
and temporary lifetimes should also apply to the new path.

## Implementation considerations

- Distinguish a single expression index from a range or discrete set, and
  preserve the scalar BIT result rather than a `bit[1]` register.
- Validate names, source visibility, index types, source width and skipped
  paths without evaluating runtime indices. Capture and check each reached
  index exactly once before extracting the bit.
- Reuse the existing lookup and release scratch temporaries without releasing
  the returned result. Preserve constant-only contexts: a runtime index makes
  the result runtime, not a compile-time constant.
- Preserve local-scope shadowing and iterator bindings; reject writes and
  measurement destinations targeting a constant register.
- Cover singleton and wide constants, word boundaries, INT and UINT indices,
  negative and out-of-range indices, nested expressions and loops, skipped
  branches, and local/top-level sources. Verify values and failure timing with
  numerical tests, then document the supported subset.
