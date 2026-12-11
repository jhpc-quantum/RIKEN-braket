# bra

## Introduction

*bra* is an interpreter of "quantum assembler" codes to perform simulation of quantum computers.

## Requirements

*bra* requires a C++14 compliant compiler and the [Boost C++ library](https://www.boost.org/).
Any [MPI](https://www.mpi-forum.org/) libaries are also required if you would like to use *bra* in massively parallel supercomputers.

## How to build *bra*

### Using Makefile

It is not difficult to build *bra* if you have [GCC](https://gcc.gnu.org/) in your environment.
Usually *bra* can be built just by using `make`:

```bash
$ cd /path/to/RIKEN-braket/bra
$ make <command>
$ ls bin/
bra
$
```

You can specify `<command>` in the form of either `[nompi-]<build>[-<fp>]` or `nompi[-<fp>]`, where `[]` means optional.
For example, the realease version of *bra* in which single-precision floating-point numbers are used is built by the comand `make release-float`.

* `<build>` is to specify if the release version or the debug version is built. Possible values are "release" and "debug".
* `<fp>` is to specify which tpye of floating-point numbers is used in the simulator *bra* to represent real and imaginary parts of complex numbers. Possible values are "float" and "long", and `float` and `long double` is used, respectively. If `<fp>` is unspecified (e.g., `make release`), `double` is used by default.
* `nompi-*` represents *bra* without using an MPI library is built. MPI version is built by default if `nompi-` is unspecified (e.g., `make release`).

Note that, if no `<command>` is specified (just `make`), the release version with linking an MPI library and with using `double` as a type of floating-point numbers are built, which means `make release` is the default command.

You can build *bra* on (the login servers of) the supercomputer Fugaku in the same way, without editing Makefile.
Note that the Fujitsu C++ compiler `FCCpx` is used in this case.

### Editing Makefile

You would like to edit Makefile to build *bra* if, for example,
* you want to use a compiler other than GCC,
* you use the Fujitsu compiler, but you use other than the supercomputer Fugaku,
* you don't have the Boost library on your environment, so you download its tarball or any kinds of archive file from the [official web page](https://www.boost.org/users/download/), or
* you would like to add other compile/link options to build *bra*.

#### Other compiler

The compiler to build *bra* is specified via `CXX`.
The easiest way to change to your compiler is to replace `$(CXX)` to the command you want to use.

https://github.com/jhpc-quantum/RIKEN-braket/blob/ec5460b24455de307949ad1289752af94415ef29/bra/Makefile#L174-L180

#### Fujitsu compiler, but you use other than the supercomputer Fugaku

The Makefile uses the command `uname -n` to know the hostname of the login server.
After that, it uses the `findstring` function to understand if the login server is on the supercomputer Fugaku or not.

https://github.com/jhpc-quantum/RIKEN-braket/blob/ec5460b24455de307949ad1289752af94415ef29/bra/Makefile#L44-L50

You can build by using the Makefile if you change the conditional directives in the Makefile appropriately.

#### Adding include path of Boost library

The directories of libraries are specified at the line starts with `library_dirs`.

https://github.com/jhpc-quantum/RIKEN-braket/blob/ec5460b24455de307949ad1289752af94415ef29/bra/Makefile#L18-L20

Add the directory of the Boost library you expanded, `/path/to/boost`, to the line.
Don't specify the *include path* itself `/path/to/boost/include` there.

#### Adding other options

Edit the lines start with `common_flags` or `cxx_flags` to add other options.

https://github.com/jhpc-quantum/RIKEN-braket/blob/ec5460b24455de307949ad1289752af94415ef29/bra/Makefile#L171-L172

If you would like to add options only to the linker, edit the line starts with `LDFLAGS`.

https://github.com/jhpc-quantum/RIKEN-braket/blob/ec5460b24455de307949ad1289752af94415ef29/bra/Makefile#L34-L36

## Usage

### Nompi version

*bra* can be used in the following way:

```bash
$ ./bin/bra --file <path> --threads <threads> --num-cache-qubits <cache-qubits> --seed <seed>
```

* `--file <path>`: specifies the path of "quantum assembler" file. If this option is omitted, "quantum assembler" code is read from the standard input. Therefore `./bin/bra < <path>` and `/path/to/script_generating_my_excellent_quantum_circuit | ./bin/bra` are OK.
* `--threads <threads>`: specifies the number of threads. The default value is `1` if this option is omitted.
* `--num-cache-qubits <cache-qubits>`: specifies the number of on-cache qubits used by gate fusion. The default value is `KET_DEFAULT_NUM_ON_CACHE_QUBITS` (or `16` if the macro is not defined). A hardware-cache-sized value enables cache-efficient fusion. For MPI simulations, specifying the number of local qubits allows a larger fusion block to reduce communication; fusion falls back to the non-cache algorithm when its number of operated qubits is greater than or equal to this value.
* `--seed <seed>`: specifies the initial seed of the random number generator. You can omit this option, too.

### MPI version

There are additional options other than ones of the nompi version of *bra*.

```bash
$ mpiexec -n <processes> ./bin/bra --file <path> --threads <threads> --num-cache-qubits <cache-qubits> --seed <seed> --mode <mode> --unit-qubits <unit-qubits> --unit-processes <unit-processes> --page-qubits <page-qubits>
```

`--page-qubits` defaults to `2`. Set it to `0` to use a non-paged state;
otherwise, it must be strictly smaller than the number of local qubits. The
number of non-page local qubits must also be at least the largest number of
qubits operated on by any gate in the circuit. For small circuits, explicitly
passing `--page-qubits 0` can satisfy these requirements.

## Quantum assembler

So-called "quantum assembler" code is required to use *bra*.
*bra* supports all instructions presented in Appendix of [our paper](https://doi.org/10.1016/j.cpc.2018.11.005), but more gates are also supported.

The instruction set supported by *bra* is as follows.

Gate control operands accept `wire`, `wire#1`, or `wire#0`. A bare wire and
`wire#1` are positive controls (required value one); `wire#0` is a negative
control (required value zero). Mixed controls can appear in any order. Existing
mnemonics and operand order are unchanged: controls precede targets.

```text
CH 0#0 1              ! H on wire 1 when wire 0 is zero
C2X 0#0 1#1 2         ! X on wire 2 when wire 0 is zero and wire 1 is one
TOFFOLI 0#0 1 2       ! same mixed controls; bare wire 1 means positive
U1 0#0 0.5            ! phase exp(i*0.5) on the zero component of wire 0
```

The suffix is allowed in every control slot, including the intrinsic phase
controls of `Z`, `SZ`, `S`, `T`, `U1`, `R`, and their adjoint/controlled forms.
For example, `CU1 0#0 1 0.5` requires wire 0 to be zero and wire 1 to be one.
Multi-target parity operands such as those of `ZZ` are targets, not control
slots. Target operands cannot carry a control-value suffix. Values other than
`0` or `1`, malformed suffixes, out-of-range indices, and repeated wire indices
(even with different control values) are rejected. Qubit operands currently
require literal wire indices; classical-variable-selected wires remain future
work. The `#` separator keeps control values distinct from classical array
indexing with `:`. Only `!`, not `#`, starts a QCX comment.

Negative controls use native value-aware ket operations, including inside
`BEGIN FUSION` / `END FUSION`; they are not emulated by surrounding X gates.
Gate representations preserve bare positive controls and print negative
controls with `#0`. MPI execution remains subject to local/non-page qubit
capacity: negative controls can require localization and more communication
than positive-only rank/unit filtering. Fusion retains zero-controls inside the
fused block rather than factoring them into its positive-only outer mask.

`PHASE theta` multiplies the entire state by `exp(i*theta)`, where `theta`
is a radian literal or REAL-valued operand. It has no qubit operands, works
with `QUBITS 0`, and supports normal and fused execution. Inversion uses a
negated phase operand, not a separate `PHASE+` instruction. The OpenQASM
converter also uses it for binary contributions of uncontrolled fixed-point
angles; see [angle-valued global phase](../bra/qcx/qasm2qcx.md#angle-valued-global-phase).

* `I i`: identity gate operated on qubit $i$, $I (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + a_1 \ket{1}$. This gate performs MPI communication of a gate with one qubit, e.g., `X i`.
* `IC c`: identity gate operated on control qubit $c$, $I_\mathrm{C} (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + a_1 \ket{1}$. This gate performs MPI communication of a gate with one control qubit, e.g., `Z c`.
* `CCCIII c1 c2 c3 t1 t2 t3` or `C3I3 c1 c2 c3 t1 t2 t3`: the controlled identity gate. Qubits $c_1$, ..., $c_3$ are control qubits and $t_1$, ..., $t_3$ are target qubits. If you use two control qubits and two target qubits, use `CCII c1 c2 t1 t2` or `C2I2 c1 c2 t1 t2` instead. This gate performs MPI comunication of a gate with control and target qubits, e.g., `CCCZZZ c1 c2 c3 t1 t2 t3`.
* `CCCCCIC c1 c2 c3 c4 c5 c6` or `C5IC c1 c2 c3 c4 c5 c6`: the controlled identity gate. Qubits $c_1$, ..., $c_6$ are control qubits. If you use three control qubits, use `CCIC c1 c2 c3` or `C2IC c1 c2 c3 c3` instead. This gate performs MPI comunication of a gate with control qubits, e.g., `CCCCCZ c1 c2 c3 c4 c5 c6`.
* `H t`: the Hadamard gate operated on qubit $t$, $H (a_0 \ket{0} + a_1 \ket{1}) = \dfrac{a_0 + a_1}{\sqrt{2}} \ket{0} + \dfrac{a_0 - a_1}{\sqrt{2}} \ket{1}$
* `CCCCCH c1 c2 c3 c4 c5 t` or `C5H c1 c2 c3 c4 c5 t`: the controlled Hadamard gate. Qubits $c_1$, ..., $c_5$ are control qubits, and qubit $t$ is a target qubit. If you use three control qubits, use `CCCH c1 c2 c3 t` or `C3H c1 c2 c3 t` instead.
* `NOT t`: the NOT gate operated on qubit $t$. Note that `NOT` is an alias of `X`.
* `CCCCCNOT c1 c2 c3 c4 c5 t` or `C5NOT c1 c2 c3 c4 c5 t`: the controlled NOT gate. This is an alias of `CCCCCX c1 c2 c3 c4 c5 t` or `C5X c1 c2 c3 c4 c5 t`.
* `X t`: the Pauli $X$ gate operated on qubit $t$, $X (a_0 \ket{0} + a_1 \ket{1}) = a_1 \ket{0} + a_0 \ket{1}$
* `Y t`: the Pauli $Y$ gate operated on qubit $t$, $Y (a_0 \ket{0} + a_1 \ket{1}) = -\mathrm{i}a_1 \ket{0} + \mathrm{i}a_0 \ket{1}$
* `Z c`: the Pauli $Z$ gate operated on control qubit $c$, $Z (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} - a_1 \ket{1}$
* `XXXXXX t1 t2 t3 t4 t5 t6` or `X6 t1 t2 t3 t4 t5 t6`: the Pauli $X$ gates operated on qubits $t1$, ..., $t6$. If you use two qubits, use `XX t1 t2` or `X2 t1 t2` instead. The Pauli $Y$ and $Z$ versions are also supported.
* `CCCXXX c1 c2 c3 t1 t2 t3` or `C3X3 c1 c2 c3 t1 t2 t3`: the controlled Pauli $X$ gates. Qubits $c_1$, $c_2$, $c_3$ are control qubits, and qubits $t_1$, $t_2$, and $t_3$ are target qubits. If you use two target qubits and two control qubits, use `CCXX c1 c2 t1 t2` or `C2X2 c1 c2 t1 t2` instead. The Pauli $Y$ and $Z$ versions are also supported. Note that qubits of `CCCCCZ` or any `CnZ` gates are control ones.
* `SWAP t1 t2`: the SWAP gate operated on qubits $t1$ and $t2$, $P (a_{00} \ket{00} + a_{01} \ket{01} + a_{10} \ket{10} + a_{11} \ket{11}) = a_{00} \ket{00} + a_{10} \ket{01} + a_{01} \ket{10} + a_{11} \ket{11}$
* `CCCCSWAP c1 c2 c3 c4 t1 t2` or `C4SWAP c1 c2 c3 c4 t1 t2`: the controlled SWAP gate. Qubits $c_1$, ..., $c_4$ are control qubits, and qubits $t_1$ and $t_2$ are target qubits. If you use two control qubits, use `CCSWAP c1 c2 t1 t2` or `C2SWAP c1 c2 t1 t2` instead.
* `SX t`: the square-root Pauli $\sqrt{X}$ gate operated on qubit $t$, $\sqrt{X} (a_0 \ket{0} + a_1 \ket{1}) = \biggl( \frac{1 + \mathrm{i}}{2} a_0 + \frac{1 - \mathrm{i}}{2} a_1 \biggr) \ket{0} + \biggl( \frac{1 - \mathrm{i}}{2} a_0 + \frac{1 + \mathrm{i}}{2} a_1 \biggr) \ket{1}$
* `SX+ t`: the square-root Pauli $\sqrt{X}^\dagger$ gate operated on qubit $t$, $\sqrt{X}^\dagger (a_0 \ket{0} + a_1 \ket{1}) = \biggl( \frac{1 - \mathrm{i}}{2} a_0 + \frac{1 + \mathrm{i}}{2} a_1 \biggr) \ket{0} + \biggl( \frac{1 + \mathrm{i}}{2} a_0 + \frac{1 - \mathrm{i}}{2} a_1 \biggr) \ket{1}$
* `SY t`: the square-root Pauli $\sqrt{Y}$ gate operated on qubit $t$, $\sqrt{Y} (a_0 \ket{0} + a_1 \ket{1}) = \biggl( \frac{1 + \mathrm{i}}{2} a_0 - \frac{1 + \mathrm{i}}{2} a_1 \biggr) \ket{0} + \biggl( \frac{1 + \mathrm{i}}{2} a_0 + \frac{1 + \mathrm{i}}{2} a_1 \biggr) \ket{1}$
* `SY+ t`: the square-root Pauli $\sqrt{Y}^\dagger$ gate operated on qubit $t$, $\sqrt{Y}^\dagger (a_0 \ket{0} + a_1 \ket{1}) = \biggl( \frac{1 - \mathrm{i}}{2} a_0 + \frac{1 - \mathrm{i}}{2} a_1 \biggr) \ket{0} + \biggl( -\frac{1 - \mathrm{i}}{2} a_0 + \frac{1 - \mathrm{i}}{2} a_1 \biggr) \ket{1}$
* `SZ c`: the square-root Pauli $\sqrt{Z}$ gate operated on control qubit $c$, $\sqrt{Z} (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + \mathrm{i} a_1 \ket{1}$
* `SZ+ c`: the square-root Pauli $\sqrt{Z}^\dagger$ gate operated on control qubit $c$, $\sqrt{Z}^\dagger (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} - \mathrm{i} a_1 \ket{1}$
* `CCCCCSX c1 c2 c3 c4 c5 t` or `C5SX c1 c2 c3 c4 c5 t`: the controlled $\sqrt{X}$ gate. Qubits $c_1$, ..., $c_5$ are control qubits, and qubit $t$ is a target qubit. If you use three control qubits, use `CCCSX c1 c2 c3 t` or `C3SX c1 c2 c3 t` instead. Similar instructions with control qubits for `SX+`, `SY`, `SY+` are also supported.
* `CCCSZZZ c1 c2 c3 t1 t2 t3` or `C3SZ3 c1 c2 c3 t1 t2 t3`: the controlled $\sqrt{Z}$ gate. Qubits $c_1$, ..., $c_3$ are control qubits, and qubits $t_1$, ..., $t_3$ is target qubits. If you use two target qubits and two control qubits, use `CCSZZ c1 c2 t1 t2` or `C2SZ2 c1 c2 t1 t2` instead. Similar instructions with control qubits for `SZ+` are also supported.
* `S c`: the $S$ gate operated on control qubit $c$. Note that `S` is an alias of `SZ`.
* `S+ c`: the $S^\dagger$ gate operated on control qubit $c$. Note that `S+` is an alias of `SZ+`.
* `T c`: the $T$ gate operated on control qubit $c$, $T (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + \dfrac{1 + \mathrm{i}}{\sqrt{2}} a_1 \ket{1}$
* `T+ c`: the $T^\dagger$ gate operated on control qubit $c$, $T^\dagger (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + \dfrac{1 - \mathrm{i}}{\sqrt{2}} a_1 \ket{1}$
* `CCCCCS c1 c2 c3 c4 c5 c6` or `C5S c1 c2 c3 c4 c5 c6`: the controlled $S$ gate. Qubits $c_1$, ..., $c_6$ are control qubits. If you use three control qubits, use `CCS c1 c2 c3` or `C2S c1 c2 c3` instead. The $S^\dagger$, $T$, and $T^\dagger$ versions are also supported.
* `U1 c lambda`: the phase-shift gate, or $U_1(\lambda)$ operation, on control qubit $c$, $U_1(\lambda) (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + \mathrm{e}^{\mathrm{i} \lambda} a_1 \ket{1}$
* `U2 t phi lambda`: $U_2(\phi, \lambda)$ operation on qubit $t$, $U_2(\phi, \lambda) (a_0 \ket{0} + a_1 \ket{1}) = \dfrac{a_0 - \mathrm{e}^{\mathrm{i} \lambda} a_1}{\sqrt{2}} \ket{0} + \mathrm{e}^{\mathrm{i} \phi} \dfrac{a_0 + \mathrm{e}^{\mathrm{i} \lambda} a_1}{\sqrt{2}} \ket{1}$
* `U3 t theta phi lambda`: $U_3(\theta, \phi, \lambda)$ operation on qubit $t$, $U_3(\theta, \phi, \lambda) (a_0 \ket{0} + a_1 \ket{1}) = [\cos(\theta/2) a_0 - \sin(\theta/2) \mathrm{e}^{\mathrm{i} \lambda} a_1] \ket{0} + \mathrm{e}^{\mathrm{i} \phi} [\sin(\theta/2) a_0 + \cos(\theta/2) \mathrm{e}^{\mathrm{i} \lambda} a_1] \ket{1}$
* `CCCCCU1 c1 c2 c3 c4 c5 c6 lambda` or `C5U1 c1 c2 c3 c4 c5 c6 lambda`: the controlled phase-shift gate. Qubits $c_1$, ..., $c_6$ are control qubits. If you use three control qubits, use `CCU1 c1 c2 c3 lambda` or `C2U1 c1 c2 c3 lambda` instead.
* `CCCCCU2 c1 c2 c3 c4 c5 t phi lambda` or `C5U2 c1 c2 c3 c4 c5 t phi lambda`: the controlled $U_2(\phi, \lambda)$ gate. Qubits $c_1$, ..., $c_5$ are control qubits, and qubit $t$ is a target qubit. If you use three control qubits, use `CCCU2 c1 c2 c3 t phi lambda` or `C3U2 c1 c2 c3 t phi lambda` instead. The $U_3$ versions are also supported.
* `+X t`: the +X gate which rotates qubit $t$ by $-\pi/2$ about the $x$-axis, $X_+ (a_0 \ket{0} + a_1 \ket{1}) = \dfrac{a_0 + \mathrm{i} a_1}{\sqrt{2}} \ket{0} + \dfrac{\mathrm{i} a_0 + a_1}{\sqrt{2}} \ket{1}$
* `-X t`: the -X gate which rotates qubit $t$ by $+\pi/2$ about the $x$-axis, $X_- (a_0 \ket{0} + a_1 \ket{1}) = \dfrac{a_0 - \mathrm{i} a_1}{\sqrt{2}} \ket{0} + \dfrac{-\mathrm{i} a_0 + a_1}{\sqrt{2}} \ket{1}$
* `+Y t`: the +Y gate which rotates qubit $t$ by $-\pi/2$ about the $y$-axis, $Y_+ (a_0 \ket{0} + a_1 \ket{1}) = \dfrac{a_0 + a_1}{\sqrt{2}} \ket{0} + \dfrac{-a_0 + a_1}{\sqrt{2}} \ket{1}$
* `-Y t`: the -Y gate which rotates qubit $t$ by $+\pi/2$ about the $y$-axis, $Y_- (a_0 \ket{0} + a_1 \ket{1}) = \dfrac{a_0 - a_1}{\sqrt{2}} \ket{0} + \dfrac{a_0 + a_1}{\sqrt{2}} \ket{1}$
* `CCCCC+X c1 c2 c3 c4 c5 t` or `C5+X c1 c2 c3 c4 c5 t`: the controlled +X gate. Qubits $c_1$, ..., $c_5$ are control qubits, and qubit $t$ is a target qubit. If you use three control qubits, use `CCC+X c1 c2 c3 t` or `C3+X c1 c2 c3 t` instead. The -X, +Y, -Y versions are also supported.
* `R c k`: the phase-shift gate which changes the phase of control qubit $c$ by an angle $2\pi/2^k$, $R(k) (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + \mathrm{e}^{2\pi\mathrm{i}/2^k} a_1 \ket{1}$. Note that `R c -k` is an alias of `R+ c k`.
* `R+ c k`: the phase-shift gate which changes the phase of control qubit $c$ by an angle $-2\pi/2^k$, $R^\dagger(k) (a_0 \ket{0} + a_1 \ket{1}) = a_0 \ket{0} + \mathrm{e}^{-2\pi\mathrm{i}/2^k} a_1 \ket{1}$. Note that `R+ c -k` is an alias of `R c k`.
* `CCCCCR c1 c2 c3 c4 c5 c6 k` or `C5R c1 c2 c3 c4 c5 c6 k`: the controlled phase-shift gate which changes the phase by an angle $2\pi/2^k$. Note that qubits $c_1$, ..., $c_6$ are control qubits. If you use three control qubits, use `CCR c1 c2 c3 k` or `C2R c1 c2 c3 k` instead. The `R+` version is also supported.
* `U c1 c2 k`: the controlled phase-shift gate. This is an alias of `CR c1 c2 k`.
* `U+ c1 c2 k`: the controlled phase-shift gate. This is an alias of `CR+ c1 c2 k`.
* `TOFFOLI c1 c2 t1`: the TOFFOLI gate. This is an alias of `CCNOT c1 c2 t1`.
* `EX t theta`: the exponential Pauli $X$ gate $\exp(\mathrm{i} \theta X) = I \cos \theta + \mathrm{i} X \sin \theta$ operated on qubit $t$.
* `EY t theta`: the exponential Pauli $Y$ gate $\exp(\mathrm{i} \theta Y) = I \cos \theta + \mathrm{i} Y \sin \theta$ operated on qubit $t$.
* `EZ t theta`: the exponential Pauli $Z$ gate $\exp(\mathrm{i} \theta Z) = I \cos \theta + \mathrm{i} Z \sin \theta$ operated on qubit $t$.
* `EXXXXXX t1 t2 t3 t4 t5 t6 theta` or `EX6 t1 t2 t3 t4 t5 t6 theta`: the exponential Pauli $X$ gates operated on qubits $t_1$, ..., $t_6$. If you use two qubits, use `EXX t1 t2 theta` or `EX2 t1 t2 theta` instead. The Pauli $Y$ and $Z$ versions are also supported.
* `CCCEXXX c1 c2 c3 t1 t2 t3 theta` or `C3EX3 c1 c2 c3 t1 t2 t3 theta`: the controlled exponential Pauli $X$ gates. Qubits $c_1$, $c_2$, $c_3$ are control qubits, and qubits $t_1$, $t_2$, and $t_3$ are target qubits. If you use two target qubits and two control qubits, use `CCEXX c1 c2 t1 t2 theta` or `C2EX2 c1 c2 t1 t2 theta` instead. The Pauli $Y$ and $Z$ versions are also supported.
* `ESWAP t1 t2 theta`: the exponential SWAP gate $\exp(\mathrm{i} \theta P) = I \cos \theta + \mathrm{i} P \sin \theta$ operated on qubits $t_1$ and $t_2$.
* `CCCCESWAP c1 c2 c3 c4 t1 t2 theta` or `C4ESWAP c1 c2 c3 c4 t1 t2 theta`: the controlled exponential SWAP gate. Qubits $c_1$, ..., $c_4$ are control qubits, and qubits $t_1$ and $t_2$ are target qubits. If you use two control qubits, use `CCESWAP c1 c2 t1 t2 theta` or `C2ESWAP c1 c2 t1 t2 theta` instead.
* `DO MEASUREMENT [p]`: computes and prints the expectation values of all qubits. The integer value $p$ specifies precision of outputs. If $p$ is not specified, the precision is assumed to be 3. If $p$ is negative, the precision is assume to be $-p$, and the floating values are outputted in a general form. System default is used if $p=0$. `BEGIN MEASUREMENT` can be used but it is deprecated.
* `DO AMPLITUDES [n1 n2 ...]`: prints the amplitudes of the state vector. Indices can be specified by `n1`, `n2`, ..., while all amplitudes are outputed if no indices are specified.
* `GENERATE EVENTS n seed`: computes the probabilities of each of the basis states and exits. It generates $n$ events by using random number generator with the initial seed `seed` and prints out the states according to these probabilites.
* `M i`: projective measurement on qubit $i$. Its result is assigned to `:OUTCOME` AND `:OUTCOME:i`.
* `RESET i`: resets qubit $i$ to $\ket{0}$ by projective measurement followed by a Pauli $X$ operation when the outcome is one. The internal measurement result is not assigned to `:OUTCOME`. Because reset is nonunitary, it cannot be used inside a gate-fusion block.
* `CIRCUITS n`: specifies the number of quantum circuits. This should be placed before the `QUBITS` instruction. If this `CIRCUITS` instruction is omitted, the number of circuits is assumed to be 1.
* `QUBITS n`: specifies the number of qubits. This should be placed before any insstructions except for the `CIRCUITS` instruction.
* `BIT ASSIGNMENT i j k...`: specifies the initial permutation of qubits by listing the logical qubit at each permuted position, from the least significant local position to the most significant global position. The number of qubits specified as arguments of this instruction must be equal to the number of qubits specified in the `QUBITS n` instruction.
* `SHORBOX nx G y`
* `CLEAR i`: projects the state of qubit $i$ to $\ket{0}$.
* `SET i`: projects the state of qubit $i$ to $\ket{1}$.
* `DEPOLARIZING CHANNEL P_X=px,P_Y=py,P_Z=pz,SEED=seed`: inserts the Pauli $X$, $Y$, and $Z$ gates with specified probabilities to all qubits. For example, the Pauli $X$ gate is inserted with probability $p_x$. The random number generator uses the `seed` value as its initial seed. If the specified `seed` is negative, the value specified in the command line option of *bra* is used as the initial seed.
* `EXIT`: measures all qubits and terminate execution.
* `BEGIN FUSION`/`END FUSION`: starts/ends gate fusion.
* `BEGIN CIRCUIT n`/`END CIRCUIT`: starts/ends description of quantum gates in the quantum circuit with specified circuit index $n$. The index $n$ should be less than the number of quantum circuits specified in the `CIRCUITS` instruction. The gates out of `BEGIN CIRCUIT`/`END CIRCUIT` are assumed to be gates in the quantum circuit $0$.
* `VAR name type [size]`: declares classical variable/array whose name is `name`, type is `type`, and size is `size`. Possible `type`'s are `INT`, `UINT`, `REAL`, `COMPLEX`, or `PAULISS`. If `size` is not specified, array size is assumed to be 1. Note that classical variable is just an array whose size is 1. In order to get an element of array `XS`, specify such as `XS:0`, which corresponds to `XS[0]` in C/C++. In this quantum assembly language, `A:B:C:D` is for example a valid expression, and corresponding to `A[B[C[D]]]` in C/C++.
* There are built-in constants/immutable variables; `:INT:x`, `:OUTDOME`, `:OUTCOMES:n` for `INT` type, `:UINT:x` for `UINT` type, `:REAL:x`, `:IMAG:x`, `:PI`, `:HALF_PI`, `:TWO_PI`, `:ROOT_TWO`, `:HALF_ROOT_TWO` for `REAL` type, `:COMPLEX:x`, `:I`, `:MINUS_I`, `:RESULT` for `COMPLEX` type, and `:PAULIS:x` for `PAULISS` type. Note that `PAULISS` stands for Pauli string space, whose elements are linear combinations of Pauli strings with complex scalars.
  `:INT:x` converts a REAL value by truncating toward zero. It rejects a nonfinite value or a truncated value outside the native `INT` range with `std::out_of_range` and the diagnostic `REAL to INT conversion out of range`. Conversion of a COMPLEX value uses its real component and the same checks. For example, `:INT:3.9` is `3` and `:INT:-3.9` is `-3`. A fractional value just outside the range can still be accepted if truncation brings it into range. Failed evaluation does not write the destination, and skipped instructions do not evaluate their operands. Literal parsing can fail separately before a REAL value is produced.
* `LET lhs op rhs`: applies an operation `op` to `lhs` and `rhs`, and assign the value to `lhs`. Possible `op`'s are `:=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, and `>>=`. While only classical variables can be specified to `lhs`, compatible variables and literals can be set to `rhs`.
  For native `INT` destinations, `+=`, `-=`, and `*=` throw `std::overflow_error` if the mathematical result is outside the native range. The diagnostic identifies the instruction, and the destination is unchanged on overflow. The checks apply to scalar and indexed destinations only when the instruction executes; skipped instructions do not throw. `UINT` arithmetic retains its unsigned wrapping behavior.
  Integer `/=` truncates toward zero. If the evaluated integer divisor is zero, it throws `bra::integer_zero_divisor_error` (a `std::runtime_error`) before modifying the destination. The error message identifies the `LET` instruction. This check occurs only when the instruction executes, so instructions skipped by `JUMP` or `JUMPIF` do not trigger it. For `INT_MIN / -1`, bra throws `std::overflow_error` before modifying the destination and identifies the instruction. Floating-point and complex division behavior is unchanged. Unsigned arithmetic wraps as described below.
  Remainder `%=` requires an `INT` or `UINT` destination, optionally indexed.
  For `INT`, a nonzero result has the dividend's sign: `LET N %= 3` with `N = -7` produces `-1`, while `LET N %= -3` with `N = 7` produces `1`.
  The native minimum `INT` value modulo `-1` is defined as zero without evaluating an overflowing division. For `UINT`, the result is the nonnegative unsigned remainder.
  The RHS must have the destination's integer type, or be a compatible integer literal; mixing `INT` and `UINT` requires an explicit `:INT:...` or `:UINT:...` cast. Bare negative literals are not `UINT` operands. Bare non-integer operands and non-integer destinations are rejected.
  Destination and operand indices are bounds-checked, including nested indices; explicit floating-point-to-integer casts reject nonfinite or out-of-range results. Both operands are captured before writing, and evaluation errors leave the destination unchanged.
  A zero divisor throws `bra::integer_zero_divisor_error` with an `integer remainder by zero in LET ... %= ...` diagnostic. Evaluation and checks occur only when the instruction executes, including inside fusion; skipped instructions do not throw these runtime errors.
  Bitwise AND `&=`, OR `|=`, and XOR `^=` require an `INT` or `UINT` destination, optionally indexed. For an `INT` destination, the RHS accepts integer literals, `INT` variables or indexed elements, integer built-in symbols, and explicit `:INT:...` casts using the existing conversion rules. For a `UINT` destination, it accepts unsigned integer literals, `UINT` variables or indexed elements, and explicit `:UINT:...` casts. Mixing `INT` and `UINT` operands requires an explicit cast. Bare `REAL`, `COMPLEX`, or `PAULISS` operands are rejected. A non-integer destination throws `bra::wrong_assignment_argument_error`; failed RHS evaluation leaves the destination unchanged. Operands are evaluated only when the instruction executes, so skipped instructions do not trigger these errors.
  `INT` uses native signed C++ `int`; a compile-time check requires two's-complement representation. These bitwise operators support negative values and integer endpoints without arithmetic overflow. They do not enforce a user-selected bit width. `LET N ^= -1` complements every integer bit. For a value restricted to zero or one, `LET B ^= 1` flips just its single bit.
  Left shift `<<=` and right shift `>>=` require an `INT` or `UINT` destination, optionally indexed. The count independently accepts an `INT` or `UINT` variable or indexed element, integer literal, integer built-in symbol, or explicit integer cast; it does not change the destination's type. Bare non-integer operands are rejected. For native width $W$, the count must satisfy $0 \leq k < W$; a negative or oversized count throws `std::out_of_range`. An `INT` left shift computes exact multiplication by $2^k$, including for negative values, and throws `std::overflow_error` if the result cannot fit `INT`. An `INT` right shift sign-extends and rounds division by $2^k$ toward negative infinity, so `-3 >>= 1` produces `-2`. A `UINT` left shift discards high bits, and a `UINT` right shift fills with zeroes. Count and overflow checks happen before modifying the destination and only when the instruction executes; skipped shifts do not throw. Diagnostic messages identify the failed `LET` instruction.
* `APPLY destination... <- function operand...`: invokes a typed classical function. See [Classical function invocation](#classical-function-invocation) for signatures, conversions, and numerical behavior.
* `@label`: declares label `label`. Do not insert any spaces between `@` and `label`.
* `JUMP label`/`JUMPIF label lhs op rhs`: jumps to the label `label`. In the case of `JUMPIF`, one can specify a condition to jump by `lhs op rhs`, where possible `op`'s are `==`, `\=`, `>`, `<`, `<=`, and `>=`. The `lhs` operand must be an `INT`, `UINT`, or `REAL` variable, optionally with an array index. The `rhs` operand may be a compatible variable, indexed element, literal, or built-in constant. `COMPLEX` comparisons are not supported.
* `EXPECTATION operator q1 q2 q3 q4`: calculates expectation value of `operator` for the present circuit[^1]. This `operator` should be a classical variable of type `PAULISS`, and its length of Pauli string should be equal to the number of qubits specified in this instruction (`q1 q2 q3 q4` in this example). The result of this instruction is assigned to `:RESULT` whose type is `COMPLEX`.
* `INNERPROD (n | ALL) [operator q1 q2 q3 q4]`: calculates inner product of two or more quantum states.
  - If a non-negative integer `n` is specified, it calculates inner product of the quantum state in the present circuit $k$ and one in the circuit $n$, that is, $\braket{\Psi_n | \Psi_k}$. If `operator` and `qn`'s are specified, the calculated quantity becomes $\bra{\Psi_n} H \ket{\Psi_k}$, where $H$ is a given operator by `operator`. This `operator` should be a classical variable of type `PAULISS`, and its length of Pauli string should be equal to the number of qubits specified in this instruction (`q1 q2 q3 q4` in this example). The result of this instruction is assigned to `:RESULT` whose type is `COMPLEX`.
  - If `ALL` is specified, it calculates inner product of quantum state in the circuit $0$ and one in the present circuit $k$, that is, $\braket{\Psi_k | \Psi_0}$. If `operator` and `qn`'s are specified, the calculated quantity becomes $\bra{\Psi_k} H \ket{\Psi_0}$, where $H$ is a given operator by `operator`. This `operator` should be a classical variable of type `PAULISS`, and its length of Pauli string should be equal to the number of qubits specified in this instruction (`q1 q2 q3 q4` in this example). The result of this instruction is assigned to `:RESULT` whose type is `COMPLEX`.
* `FIDELITY (n | ALL) [operator q1 q2 q3 q4]`: calculates fidelity of two or more quantum states, or norm of inner product. See the description of `INNERPROD ...` for more detail. Note that the result is assigned to a complex variable `:RESULT` although fidelity itself is actually real.
* `ASSERT lhs op rhs`: checks a comparison using the same operand types and operators as `JUMPIF`. The `lhs` must be an `INT`, `UINT`, or `REAL` variable, optionally indexed; the `rhs` may be a compatible variable, indexed element, literal, or built-in constant. If the comparison is false, it throws `bra::assertion_error` (a `std::runtime_error`) identifying the failed instruction and evaluated operands. A successful assertion does not change classical variables or jump state. Assertions skipped by control flow are not evaluated. This is a runtime instruction and remains enabled in release builds; for example, `ASSERT STEP \= 0` checks that an integer step is nonzero.
* `PRINT var [...]`/`PRINTLN var [...]`: prints classical variables `var`, `...` with single-space separators.

### Classical function invocation

`APPLY` invokes a typed classical function without changing the existing `LET`
operations or conversion/component-extraction operands.

```text
APPLY destination... <- function operand...
```

`<-` is a separate token delimiting destinations from the function name. Names
follow the assembler's case-insensitive convention. The function signature
specifies the exact number and types of operands and destinations. Initially
every function returns one result, but the syntax and signature representation
allow multiple results in future extensions. Neither nested function calls nor
general expressions are operands; use temporary variables for intermediate
results. Destinations are mutable classical variables or indexed elements,
not literals, casts, or built-in constants.

`ANGLEBITS2RADIANS` additionally accepts an optional literal half-angle selector
and `INV`/`POW` chain after its two typed operands. These are instruction metadata;
their grammar and precision rules are described below.

#### Initial signatures and operand typing

| Function | Operand types | Result types |
|---|---|---|
| `EXP` | `REAL` | `REAL` |
| `EXP` | `COMPLEX` | `COMPLEX` |
| `ARG` | `COMPLEX` | `REAL` |
| `ABS` | `COMPLEX` | `REAL` |
| `SQRT` | `REAL` | `REAL` |
| `SQRT` | `COMPLEX` | `COMPLEX` |
| `LOG` | `REAL` | `REAL` |
| `SIN` | `REAL` | `REAL` |
| `COS` | `REAL` | `REAL` |
| `TAN` | `REAL` | `REAL` |
| `ARCSIN` | `REAL` | `REAL` |
| `ARCCOS` | `REAL` | `REAL` |
| `ARCTAN` | `REAL` | `REAL` |
| `CEILING` | `REAL` | `REAL` |
| `FLOOR` | `REAL` | `REAL` |
| `MOD` | `REAL`, `REAL` | `REAL` |
| `COMPLEX` | `REAL`, `REAL` | `COMPLEX` |
| `RADIANS2ANGLEBITS` | `REAL`, `INT` | `UINT` |
| `ANGLEBITS2RADIANS` | `UINT`, `INT`, followed by optional literal descriptors | `REAL` |

Only operand types select an overload. Destination types must then match the
result types exactly; they never select an overload. There is no implicit
numeric promotion. Use existing explicit casts such as `:REAL:N` or
`:COMPLEX:X` when a conversion is required.

For `APPLY`, a bare decimal integer literal, optionally signed, has type `INT`
and must fit native `INT`. A decimal floating-point literal containing a decimal
point or exponent has type `REAL`. Explicit typed operands such as `:UINT:1`,
`:REAL:1`, and `:COMPLEX:1` determine their corresponding types. Variables,
indexed elements, and built-in symbols retain their declared types. `:REAL:Z`
and `:IMAG:Z` continue to extract real and imaginary components of a complex
operand; they are not new functions.

Within `APPLY`, the signed typed literals `:REAL:+inf`, `:REAL:-inf`, and
`:REAL:+nan` capture nonfinite representations for execution-time function
validation. They cannot collide with variable identifiers; bare `inf` and `nan`
retain normal identifier lookup. Functions reject these inputs without updating
destinations. Calls skipped by a jump do not evaluate them.

`APPLY` rejects a variable name declared in more than one type-specific storage
map as ambiguous; casts convert values rather than select a storage map.
Indices require `INT` values (or explicit `:INT:` casts), and all indexed
accesses, including nested ones, are bounds-checked. Integer casts used by
`APPLY` reject nonfinite or out-of-range floating-point values before conversion.
An operand-conversion failure inside `APPLY` is reported as `bra::apply_error`
with the instruction and underlying diagnostic; destinations remain unchanged.

For example, assuming `X` and `Y` are `REAL`, `N` is `INT`, and `Z` is `COMPLEX`:

```text
APPLY Y <- EXP X
APPLY Y <- EXP 1.0
APPLY Y <- EXP :REAL:N
APPLY Z <- EXP :COMPLEX:X
APPLY Y <- ARG Z
APPLY Y <- ABS Z
APPLY Y <- LOG X
APPLY Y <- SIN X
APPLY Y <- COS :REAL:N
APPLY Y <- TAN X
APPLY Y <- ARCSIN 0.5
APPLY Y <- ARCCOS 0.5
APPLY Y <- ARCTAN X
APPLY Y <- CEILING X
APPLY Y <- FLOOR X
APPLY Z <- COMPLEX X -0.0
APPLY X <- EXP X
```

`APPLY Y <- EXP 1` has no matching overload (`INT` input). A complex destination
does not make `EXP X` use complex arithmetic: `APPLY Z <- EXP X` is a result-type
error, not an implicit conversion.

#### Evaluation and destination updates

Resolve destination locations from left to right, then read operands from left
to right, all against the pre-invocation state. Resolve each destination once
and capture each operand once. Evaluate and validate every result before
writing any destination. Destinations may overlap inputs, allowing in-place
calls. Reject destinations resolving to the same storage location, even when
their textual indices differ. A failed invocation leaves all destinations
unchanged. Future multiple-result calls follow the same rules.

Instructions skipped by classical control flow evaluate neither operands nor
destination indices. Syntax errors can still be detected while parsing the
program; skipping does not make malformed instruction syntax valid. Initial
functions are deterministic and side-effect-free. Stateful and user-defined
functions are outside this initial implementation.

#### Numerical behavior and diagnostics

Functions use bra's configured `REAL` and `COMPLEX` precision. Reject nonfinite
inputs, including a complex input with either component nonfinite. Reject
invalid domains and overflow/nonfinite results before updating destinations.
Ordinary underflow, including subnormal results and zero, is allowed. These
checks must remain effective in supported release builds. `LET` does not gain
new domain or finiteness checks.

`APPLY` uses the existing build options and floating-point environment, without
changing compiler options or floating-point control modes. Underflow follows
that environment: subnormal results can be retained or flushed to zero, and
subnormal operands can be treated as zero in library arithmetic. Gradual
underflow is not guaranteed in every release configuration. Nonfinite and
exact-zero classification, and the explicit axis rules for `ARG`, inspect the
stored values rather than relying on arithmetic comparisons under fast-math.

`EXP` computes the real or complex exponential according to the input type.
Extremely negative real arguments are bounded within the already-underflowing
region before library evaluation, avoiding overflow in optimized range
reduction. The library and current environment still determine the underflow
result; the imaginary argument is not changed.
For imaginary operands, `EXP` evaluates the complex exponential directly,
including large finite angles; it does not first reduce the angle modulo a
machine approximation of $2\pi$.

`COMPLEX` constructs a complex value directly from its real and imaginary
`REAL` operands, in that order. It preserves the stored components, including
both signs of zero and subnormal values, without arithmetic assembly. Like
the other `APPLY` functions, it rejects a nonfinite operand before changing
the destination. Integer operands need explicit `:REAL:` casts. This is a
native QCX constructor, not a new OpenQASM built-in function or a replacement
for the one-operand `:COMPLEX:` cast.

`SQRT` computes the real or complex principal square root. Real negative
nonzero inputs are domain errors (including stored negative subnormals);
real `-0` is valid and returns `-0`. Complex roots have a nonnegative real
component. On the negative real axis, imaginary `+0` selects the positive
imaginary root, while imaginary `-0` selects the negative imaginary root.
On the nonnegative real axis the imaginary zero sign is preserved, and
zero complex inputs return real `+0` with the input imaginary zero sign.
Nearby inputs are not snapped to the cut. Scaled library evaluation avoids
unnecessary overflow for large finite components; subnormal arithmetic
still inherits the existing floating-point environment.

`LOG` computes the natural logarithm of a strictly positive finite `REAL`.
Both signs of zero, negative inputs (including stored negative subnormals),
and nonfinite inputs are errors. There is no complex overload. A failure
leaves the destination unchanged, including when input and destination alias.
For IEEE binary `REAL` representations, positive stored subnormals are
normalized before library evaluation, so they remain valid even when the
environment treats subnormal arithmetic operands as zero. This does not
change compiler flags or floating-point control modes. With other `REAL`
representations, subnormal inputs are explicitly rejected with a domain
error; positive normal inputs remain supported.

`SIN`, `COS`, and `TAN` compute real trigonometric functions with arguments
in radians. They require finite `REAL` inputs and reject nonfinite results
before changing the destination. There are no complex overloads or implicit
integer promotions. `SIN` and `TAN` preserve the sign of zero; `COS` returns
positive one for either sign of zero. Subnormal arithmetic follows the native
library and existing floating-point environment, including possible flushing
to zero.

These functions call the C-library entry points for the configured precision,
without preliminary angle reduction, build-option changes, or changes to
floating-point control modes. This avoids restricted-range x87 expansions
of C++ wrappers in optimized long-double builds. Values near zeros or tangent
poles are not snapped: a floating-point approximation of π/2 is not treated
as an exact pole, and a large finite tangent is valid. Library accuracy and
argument reduction determine the result for each stored finite operand.

`ARCSIN`, `ARCCOS`, and `ARCTAN` compute principal real inverse trigonometric
values in radians. Their only signatures are `REAL -> REAL`, with finite
inputs and results required. `ARCSIN` and `ARCCOS` require an input in
`[-1, 1]`, including both endpoints. Values outside the domain, even the
immediately adjacent representable values, are rejected rather than clamped.
`ARCTAN` accepts every finite real input, including large magnitudes.

The principal ranges are [-π/2, π/2] for `ARCSIN`, [0, π] for `ARCCOS`, and
(-π/2, π/2) for `ARCTAN`; floating-point rounding can produce either endpoint
for large finite `ARCTAN` arguments. `ARCSIN` and `ARCTAN` preserve signed
zero, `ARCCOS(±0)` returns π/2, and `ARCCOS(1)` returns positive zero.
These functions use direct C-library entry points at the configured precision,
without build-option or floating-point-control-mode changes. Subnormal
arithmetic follows that library and environment. Invalid domains and
nonfinite inputs/results leave the destination unchanged, including in-place
calls. Skipped instructions do not evaluate their operands or domain checks.

`CEILING` rounds toward positive infinity and `FLOOR` toward negative infinity.
Both have only a `REAL -> REAL` signature: their results are floating-point
integral values, not `INT` or `UINT`. Finite inputs and results are required;
errors leave the destination unchanged. Large finite inputs outside native
integer ranges are supported without conversion through native integers.

Both functions preserve either sign of exact zero. `CEILING` also returns
negative zero for inputs in (-1, 0), while `FLOOR` returns positive zero for
inputs in (0, 1). Stored nonzero subnormals retain their directed-rounding
meaning even under DAZ: positive values give `CEILING = 1` and `FLOOR = +0`;
negative values give `CEILING = -0` and `FLOOR = -1`. Representation-based
classification substitutes a same-sign normal representative before the
library call, without arithmetic on the original subnormal. An input already
flushed to zero by earlier arithmetic cannot be recovered.

Direct C-library calls use the configured `REAL` precision. Results do not
depend on the caller's rounding direction, and calls do not change compiler
options or floating-point control modes. Skipped calls do not evaluate
operands, finiteness checks, or rounding.

`MOD` computes the truncation-toward-zero remainder of its first operand divided
by its second: `APPLY R <- MOD X Y`. Its only signature is `(REAL, REAL) -> REAL`;
use explicit casts for integer inputs, or `LET ... %= ...` for integer remainder.
For example, `MOD -7.5 3.0` gives `-1.5`, while `MOD 7.5 -3.0` gives `1.5`.
A nonzero result has the dividend's sign, and a zero result preserves that sign,
including exact `-0` inputs and negative exact multiples of the divisor.

Both inputs must be finite and the divisor must not be either sign of zero.
Failures leave the destination unchanged and identify the complete `APPLY`
instruction, with `MOD domain error: nonfinite input` or
`MOD domain error: zero divisor` as appropriate. Aliasing the destination with
either input is supported: both values are captured before the result is stored.
Skipped calls, including those inside fusion, do not evaluate operands or checks.

Evaluation uses the configured precision's C-library `fmod`, not IEEE
nearest-quotient `remainder` or an explicit division/multiplication/subtraction
expansion. Large finite ratios do not require a representable intermediate
quotient. Stored representations are classified independently of arithmetic
DAZ/FTZ settings, including in mixed optimized/unoptimized builds. A stored
nonzero subnormal divisor is not rejected as exact zero; normal-significand
reduction avoids library calculations that could mistake it for zero under DAZ.
Final subnormal results may still flush to signed zero according to the existing
underflow environment, and operands already flushed by earlier arithmetic cannot
be recovered. No compiler options or floating-point control modes are changed.

`ANGLEBITS` and `ANGLEBITS2PHASE` remain accepted as compatibility aliases for
`RADIANS2ANGLEBITS` and `ANGLEBITS2RADIANS`, respectively.

`RADIANS2ANGLEBITS` converts a finite radian value to an unsigned fixed-point angle bit
pattern: `APPLY BITS <- RADIANS2ANGLEBITS RADIANS WIDTH`. Its signature is
`(REAL, INT) -> UINT`, with width in `[1, native UINT width]`. It does not declare
a native ANGLE storage type. A stored result `m` represents a fraction
`m / 2^WIDTH` of a full turn.

The full turn is the configured REAL representation of `:TWO_PI`. Quantization
uses the exact ratio of the stored input and that full turn, rounds to nearest
with ties to even, and wraps modulo `2^WIDTH`. Negative inputs and rounding
across the full-turn boundary wrap naturally. Integer significand arithmetic
avoids a prematurely rounded floating-point quotient, including for huge finite
values. Both signs of zero produce zero. Invalid widths and nonfinite inputs
are errors, leave the destination unchanged, and identify `RADIANS2ANGLEBITS` in the
diagnostic. Calls do not change rounding direction or floating-point controls.

`bra/test/classical_function_angle_numerical.py` compares the kernel with an
independent exact-rational oracle in all three REAL precisions and debug,
release, and mixed-release modes; `--sanitize` adds UBSan. It covers rounding
ties and adjacent inputs, wraparound, huge values, stored subnormals, invalid
inputs, and preservation of floating-point controls.

`ANGLEBITS2RADIANS` evaluates ordered powers and inversions of a fixed-point
angle and returns its principal phase in radians:

```text
APPLY RESULT <- ANGLEBITS2RADIANS BITS WIDTH [HALF | NEG_HALF] [INV | POW exponent]...
```

`BITS` must be a `UINT` in `[0, 2^WIDTH)` and `WIDTH` an `INT` in
`[1, native UINT width]`. Ordinary APPLY scalar operands, including indexed
elements and explicit casts, are accepted for these two inputs. An empty
descriptor chain returns the initial principal phase. No ANGLE storage type
is introduced.

Without a selector, the initial phase is `BITS / 2^WIDTH` turns. A leading
`HALF` or `NEG_HALF` instead selects `BITS / 2^(WIDTH+1)` or its negative,
respectively. The input width limit remains native UINT width; the additional
denominator bit is handled internally. The selector must appear at most once,
before any `INV` or `POW`. It is case-insensitive and does not count toward
the modifier limit. For example, with `BITS = 3` and `WIDTH = 2`:

```text
APPLY PLUS <- ANGLEBITS2RADIANS BITS WIDTH HALF POW 2 POW 0.5
APPLY MINUS <- ANGLEBITS2RADIANS BITS WIDTH NEG_HALF POW 2 POW 0.5
```

The results are `-pi/4` and `pi/4`. Each selected phase is processed through
the complete chain independently, including principal-branch selection.

Descriptors act **left to right**. `INV` negates the phase; `POW exponent`
selects the current principal phase and multiplies it by the exponent. Exact
dyadic turn arithmetic retains branch decisions throughout the chain, using
the interval `(-1/2, 1/2]` turns and selecting the positive half-turn at the
negative-real endpoint. Phases may be reduced modulo one turn after each step.
This is an explicit spectral-power policy, separate from general `ARG`.

Each exponent must be an optionally signed decimal integer or a decimal
floating literal containing a point or exponent marker. Variables, casts,
symbols, expressions, hexadecimal forms, NaN, and infinity are not accepted.
Integer factors remain exact beyond native INT/UINT range. Floating factors
are decoded as IEEE binary64 with nearest-even rounding, independently of
backend REAL precision and the caller's rounding/control modes. Their exact
stored binary values are then used. Thus `9007199254740993` differs from
`9007199254740993.0`; a literal rounding to binary64 zero is accepted, while
one rounding to infinity is rejected. These literal rules apply only after
`POW`, not to the two ordinary typed operands.

Only the final exact turn fraction is multiplied by the stored backend REAL
`:TWO_PI` and rounded once to REAL, nearest with ties to even. Intermediate
floating overflow/underflow and branch loss are avoided. Final underflow is
allowed, including signed zero for a nonzero negative phase; subsequent gate
arithmetic still follows the existing floating-point environment. Build
options and floating-point control modes are unchanged.

Limits are 1,024 modifiers, 4,096 characters per exponent literal including
its sign, and 65,536 bits in each reduced exact numerator or denominator.
Every descriptor is validated at instruction construction, even after a zero
factor and in skipped calls. Operand values and intermediate arithmetic sizes
are checked only on reached invocations. A later zero does not suppress input
validation or an earlier arithmetic-size error. Failures leave the destination
unchanged and identify the complete APPLY instruction.

<!-- anglebits2phase-example -->
```text
QUBITS 0
VAR BITS UINT
VAR RESULT REAL
LET BITS := :UINT:1
APPLY RESULT <- ANGLEBITS2RADIANS BITS 1 INV POW 0.5
PRINTLN RESULT
APPLY RESULT <- ANGLEBITS2RADIANS BITS 1 POW 0.5 INV
PRINTLN RESULT
APPLY RESULT <- ANGLEBITS2RADIANS BITS 1 POW 2 POW 0.5
PRINTLN RESULT
```

The three results are `pi/2`, `-pi/2`, and zero. Separate REAL-returning calls
for successive modifiers are not equivalent to a whole-chain invocation.
See the [design contract](anglebits2phase-design.md) for the exact grammar and
the [converter's angle powers](../bra/qcx/qasm2qcx.md#floating-powers-of-angle-valued-phase-gates)
for OpenQASM modifier order. `bra/test/anglebits2phase_numerical.py` compares
stored native results with an independent exact-turn reference across all
three REAL precisions, optimization modes, rounding modes, and DAZ/FTZ settings;
`--sanitize` adds UBSan.

`ARG` computes the complex argument in radians and rejects zero, including all
combinations of signed-zero components. For a negative real component,
an imaginary component of `+0` gives $+\pi$ and `-0` gives $-\pi$. For a positive
real component it preserves the sign of an imaginary zero in the resulting
zero angle. Nearby values retain their side of the branch cut; do not apply
tolerance-based snapping. Converter-specific normalization of exact
negative-real eigenvalues to $+\pi$ is separate from general `ARG` semantics.
Away from the explicit axis rules, `ARG` uses the magnitude from the library's
`atan2` operation and restores the stored imaginary sign; computations involving
subnormal components inherit the environment limitations described above.
Stored nonzero subnormal inputs are not rejected as an exactly zero complex
input. If library arithmetic on such components
produces a nonfinite result, `APPLY` reports a nonfinite-result error even though
the stored inputs are finite.

`ABS` computes the complex magnitude as a `REAL`, using a scaled library
`hypot` calculation rather than directly squaring and adding the components.
This avoids unnecessary overflow or underflow when the magnitude is
representable. Both components must be finite; even an infinity paired with
a NaN is rejected. Zero is valid, and all combinations of signed-zero
components return positive zero. An overflowing or nonfinite library result
is an overflow/nonfinite-result error and leaves the destination unchanged.
Subnormal arithmetic follows the existing environment described
above. Only the `COMPLEX` overload is currently supported; explicitly cast
real or integer operands when needed, for example `APPLY Y <- ABS :COMPLEX:X`.

Diagnostics must identify the failed `APPLY` invocation and distinguish:

- Malformed syntax or an unknown function name.
- Unsupported operand signatures or wrong operand counts.
- Wrong destination counts/types or duplicate destination locations.
- Operand conversion/index errors.
- Nonfinite inputs, domain errors, and overflow/nonfinite results.

Runtime invocation failures throw `bra::apply_error` (a `std::runtime_error`)
whose message identifies the instruction and reason. Malformed instruction
syntax is rejected during parsing using the existing interpreter diagnostics;
unknown function names are also rejected during parsing. Public classification
predicates (`ISFINITE`, `ISNAN`, and `ISINF`) are deferred until native `BOOL`
and predicate result types are settled; internal numerical checks do not require
these functions.

#### Example: using a phase angle's principal argument

```text
QUBITS 1
VAR THETA REAL
VAR COEFFICIENT COMPLEX
VAR BETA REAL
LET THETA := :TWO_PI
LET THETA *= 0.75
LET COEFFICIENT := :I
LET COEFFICIENT *= :COMPLEX:THETA
APPLY COEFFICIENT <- EXP COEFFICIENT
APPLY BETA <- ARG COEFFICIENT
H 0
U1 0 BETA
DO AMPLITUDES
```

`BETA` is approximately $-\pi/2$, and `THETA` is unchanged. Evaluating the complex
exponential first follows the intended phase-gate exponential for very large
angles; reducing modulo a machine approximation of $2\pi$ need not do so.
This example does not impose the separate branch-endpoint policy needed for
fractional gate powers.

Native phase-gate equivalence is tested with the default-double executable.
The native `ket::utility::exp_i` implementation also preserves the complex
exponential's library call boundary. This avoids an optimized GCC/x86
long-double calculation that previously lost accuracy or produced nonfinite
coefficients for large finite angles. Its standalone tests cover all three
precisions and ordinary/fused phase gates; see
[phase coefficients in ket](ket.md#phase-coefficients).

#### Tests

With a default-double, non-MPI executable:

```bash
python3 bra/test/apply_infrastructure.py --bra /path/to/bra
python3 bra/test/apply_numerical.py --bra /path/to/bra
```

The standalone numerical kernel tests build their own executables for `float`,
`double`, and `long double`, using the existing debug/release options. They also
check that floating-point control modes remain unchanged:

```bash
python3 bra/test/classical_function_numerical.py
python3 bra/test/classical_function_numerical.py --sanitize
```

The second command enables UBSan and requires a compiler supporting its flags.

### Phase-exponent gates

For `R`, `R+`, and their controlled forms, the magnitude of the `INT` exponent
`k` specifies an angle of $2\pi/2^{|k|}$. A negative exponent exchanges the
forward and adjoint operations, as described above; it does not make the angle
$2\pi\,2^{|k|}$. Literal and variable exponents use the same rules.

Phase exponents are not limited by the circuit's qubit count or by the machine
integer shift width. Missing phase coefficients are computed directly, without
growing the state-sized coefficient cache. Very large magnitudes produce angles
that round to zero at native floating-point precision; this also handles
`INT_MIN` without overflowing signed negation. These rules apply to fused and
unfused execution and ensure `S`, `T`, and their controlled/adjoint forms work
on small states as well.

The OpenQASM converter uses these existing instructions to decompose scalar
angle-valued phase gates into binary phase contributions. See
[angle-valued phase gates](../bra/qcx/qasm2qcx.md#angle-valued-phase-gates) for
the supported gates, modifiers, runtime bit tests, and conversion semantics.
For angle-valued `gphase`, one condition qubit uses `R`, two use `CR`, and
additional conditions use the corresponding multi-controlled form, without
an extra target. Uncontrolled global phase uses `PHASE` instead.

The native regression suite checks complex amplitudes on one- through four-qubit
states, including cache boundaries, signed exponents, integer endpoints, variable
operands, and fusion:

```console
python3 bra/test/phase_shift_numerical.py --bra bra/bin/bra
```

### Unsigned integers

`UINT` uses native C++ `unsigned int`, the unsigned counterpart of `INT` (`int`).
Its width $W$ is determined by the platform, not by the assembly program; its range is $0$ through $2^W-1$.
It does not provide arbitrary-width or OpenQASM-sized integers.
`VAR U UINT [size]` declares a zero-initialized scalar or array with a positive size (one by default).
A `UINT` declaration cannot reuse a name already declared with any type, and later declarations cannot reuse a `UINT` name.
`U` refers to element zero; `U:index` selects an element using an `INT` index expression.
Negative or out-of-range indices throw an exception. A `UINT` index requires an explicit checked cast, for example `U::INT:INDEX`.

Unsigned literals are decimal digits with an optional leading `+`, within the native `UINT` range.
Bare negative or floating-point literals are not unsigned operands.
`LET` supports `:=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, and `>>=` for `UINT` destinations.
Addition, subtraction, and multiplication wrap modulo $2^W$; division computes the unsigned integer quotient, and remainder computes the unsigned integer remainder.
A zero divisor throws `bra::integer_zero_divisor_error` before changing the destination, as for `INT`.
Bitwise operations act on all $W$ bits; `LET U ^= :UINT:-1` complements every bit.
Shift counts may have either integer type, independently of the destination, and must be below $W$ as described above.
`ASSERT` and `JUMPIF` perform unsigned comparisons when their left operand is a `UINT` variable or indexed element.
Assignment, arithmetic other than shift counts, and comparison operands do not implicitly mix `INT` and `UINT`.
`PRINT` and `PRINTLN` print unsigned values in decimal, including values above `INT`'s maximum.

Explicit conversions use the existing colon-prefix syntax:

* `:UINT` is unsigned zero; `:UINT:operand` converts an operand to `UINT`.
* Converting an `INT` value to `UINT` reduces it modulo $2^W$, so `:UINT:-1` is the native unsigned maximum. Negative integer literals in this conversion must fit `INT`; positive integer literals must fit `UINT`.
* Converting a `REAL` value truncates toward zero, then requires the result to be in $[0,2^W)$. Non-finite values and out-of-range results throw `std::out_of_range`. Thus `:UINT:3.9` is `3`, `:UINT:-0.9` is `0`, but `:UINT:-1.0` is rejected rather than wrapped.
* Converting a `COMPLEX` operand uses its real component and applies the same checked floating-point conversion.
* `:INT:U` requires `U` to fit `INT`; otherwise it throws `std::out_of_range` rather than narrowing or wrapping.
* `:REAL:U` and `:COMPLEX:U` convert to the configured floating-point type and may lose integer precision. `:IMAG:U` evaluates the unsigned operand and returns zero.

Failed RHS evaluation or conversion leaves the assignment destination unchanged.
Operands are evaluated only when the instruction executes, so skipped instructions do not trigger conversion or division errors.

For example, this prints `0 3 3` on every supported native integer width:

```text
QUBITS 0
VAR U UINT 2
VAR S INT
LET U := :UINT:-1
LET U += 1
ASSERT U == 0
LET U:1 := :UINT:3.9
LET S := :INT:U:1
PRINTLN U U:1 S
```

### UINT communication between circuits

Both non-MPI and MPI builds support the following unsigned transfers:

* `SEND destination variable UINT [count]` / `RECEIVE source variable UINT [count]`
* `BROADCAST root variable UINT [count]`
* `GATHER root variable UINT [count] [TO destination_variable]`
* `SCATTER root variable UINT [count] [FROM source_variable]`

Circuit indices are zero-based. The transfer count defaults to one and must be positive.
Buffers must be declared `UINT` variables; an indexed name selects the beginning of a contiguous range.
The complete range must fit within the array, or an exception is thrown.
Transfers preserve every unsigned bit, including values above `INT`'s maximum; they do not cast between types.
SEND and RECEIVE must agree on peer, type, and count; a transfer to the same circuit is a no-op.
All circuits must participate in a collective operation with the same root, type, and count.

BROADCAST copies the root's range to each circuit's range.
GATHER concatenates contributions in circuit-index order; the root's destination must hold `count * CIRCUITS` elements.
If `TO` is omitted, GATHER operates in place: the root's contribution must already occupy its own block in the full destination range.
SCATTER distributes blocks in circuit-index order; the root's source must hold `count * CIRCUITS` elements.
If `FROM` is omitted, SCATTER operates in place and the root keeps its complete source buffer unchanged.
When `TO` or `FROM` is specified, use a separate, non-overlapping root buffer.

Declare `CIRCUITS` before `QUBITS`. In an MPI launch, use `--file` so that every rank can read the same assembly program.
The following program prints `7` from circuit one:

```text
CIRCUITS 2
QUBITS 2
BEGIN CIRCUIT 0
VAR A UINT
LET A := 7
SEND 1 A UINT
END CIRCUIT
BEGIN CIRCUIT 1
VAR B UINT
RECEIVE 0 B UINT
ASSERT B == 7
PRINTLN B
END CIRCUIT
```

The OpenQASM converter maps scalar `uint` declarations to native `UINT` storage; see [qasm2qcx.md](../bra/qcx/qasm2qcx.md) for supported widths and operations.

[^1]: To be more precise, `EXPECTATION H ...` calculates $\bra{\Psi} (H \ket{\Psi})$ for given operator $H$ and state $\ket{\Psi}$. It becomes the expectation value of $H$ if $H$ is Hermitian.
