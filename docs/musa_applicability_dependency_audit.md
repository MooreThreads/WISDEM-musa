# MUSA applicability and dependency audit

**Scope.** This is a repository-owned applicability and dependency baseline for
the first MUSA 5.2.0 adaptation task. It is not a claim that WISDEM supports
MUSA, GPUs, or any whole-project acceleration. No GPU code, token probe, or
renaming was added.

## Source identity and harness

The audit was run in the queued project worktree, `/workspace`, rather than
from catalog text. The checkout was clean before the audit and was detached at
the exact source used for all commands:

```
$ git rev-parse --show-toplevel
/workspace
$ git rev-parse HEAD
584c39191b61ab2654c1f1fab2871e0f5bec4064
$ git rev-parse HEAD^{tree}
9ed58bda311558774e0ab511cd6f9416c0e8b6a2
$ git describe --always --dirty --tags
v4.2.6
$ git status --porcelain=v1
<empty>
```

Task harness: node `MTT S5000 host`, profile `musa-scope-dependency-audit-v1`, runtime
`musa-5.2.0`, resource `cpu`, one CPU, no GPU indices, and
`OMP_NUM_THREADS=2`. All commands below are deterministic, read-only census or
bounded probes unless noted as a future command.

## Language and build census

Command:

```
SRC=584c39191b61ab2654c1f1fab2871e0f5bec4064
for ext in py f90 c h; do
  files=$(git ls-tree -r --name-only "$SRC" | grep -E "\\.${ext}$")
  n=$(printf '%s\n' "$files" | sed '/^$/d' | wc -l)
  l=$(while IFS= read -r f; do git show "$SRC:$f"; done <<< "$files" | wc -l)
  printf '.%-4s files=%s lines=%s\n' "$ext" "$n" "$l"
done
for ext in cu cuh hip musa mpp sycl cpp cxx cc cl; do
  printf '.%-4s %s\n' "$ext" "$(git ls-tree -r --name-only "$SRC" | grep -E "\\.${ext}$" | wc -l)"
done
```

Observed output:

```
.py   files=284 lines=106230
.f90  files=2   lines=2767
.c    files=8   lines=6797
.h    files=11  lines=1511
.cu   0
.cuh  0
.hip  0
.musa 0
.mpp  0
.sycl 0
.cpp  0
.cxx  0
.cc   0
.cl   0
```

The only active native build is CPU C/Fortran. `meson.build:11,16-17` sets C11
and adds a Fortran compiler; `wisdem/meson.build:4-37` obtains NumPy/f2py
headers and builds `_fortranobject`; `wisdem/ccblade/meson.build:1-14` builds
the `_bem` Python extension from `src/bem.f90`; and
`wisdem/pyframe3dd/meson.build:2-31` builds the `_pyframe3dd` shared library
from C. The legacy Makefile also selects `clang`/`gcc` and `-fPIC`
(`wisdem/pyframe3dd/src/Makefile:1-37`). `wisdem/meson.build:41` explicitly
comments out the old native PreComp subdirectory, although
`wisdem/precomp/src/PreCompPy.f90` remains tracked.

Native source line counts are 1,335 (`wisdem/ccblade/src/bem.f90`), 1,432
(`wisdem/precomp/src/PreCompPy.f90`), 6,797 across the eight PyFrame3DD C
files, and 1,511 across the eleven headers.

## GPU, device, and accelerator census

The following search is over all tracked non-binary text (`git grep -I`), with
case-insensitive whole-word API names and CUDA/HIP/MUSA kernel qualifiers:

```
SRC=584c39191b61ab2654c1f1fab2871e0f5bec4064
GPU_RE='(^|[^[:alnum:]_])(cuda|hip|musa|rocm|gpu|opencl|sycl|kokkos|cupy|numba\.cuda|torch\.cuda)([^[:alnum:]_]|$)|__(global|device|host)__'
git grep -I -i -n -E "$GPU_RE" "$SRC" -- . | sed "s#^$SRC:##"
```

Result: **0 matching lines, 0 paths**. The equivalent tracked-file suffix
census above also found zero `.cu`, `.cuh`, `.hip`, `.musa`, `.mpp`, `.sycl`,
`.cpp`, `.cxx`, `.cc`, or `.cl` files.

Device-assumption search:

```
SRC=584c39191b61ab2654c1f1fab2871e0f5bec4064
git grep -I -i -n -E '(^|[^[:alnum:]_])device([^[:alnum:]_]|$)|__device__' "$SRC" -- . | sed "s#^$SRC:##"
```

Result: **1 line, 1 path**, exactly:

```
wisdem/pyframe3dd/src/HPGutil.h:11:// ... requires ANSI.SYS and the line   DEVICE = C:\ANSI.SYS  in  C:\CONFIG.SYS
```

This is an old DOS display-driver comment, not a compute-device assumption or
runtime API. There are no repository-owned CUDA/HIP/MUSA/ROCm/OpenCL/SYCL
runtime calls, kernel qualifiers, device buffers, or accelerator build flags.

Numba is a separate optional CPU-JIT concern, not GPU code:

```
SRC=584c39191b61ab2654c1f1fab2871e0f5bec4064
git grep -I -n -E '(^|[^[:alnum:]_])numba([^[:alnum:]_]|$)' "$SRC" -- wisdem examples test | sed "s#^$SRC:##"
```

Result: **21 lines in 4 paths** (`wisdem/optimization_drivers/nsga2/{algo_nsga2,
crowding_distance_assignment,fast_nondom_sort,genetic_functions}.py`). The code
uses `numba.njit`, typed lists, and `numba.prange`; it contains no
`numba.cuda`. `genetic_functions.py:10` even forces `compile_numba = False` for
the current implementation. Numba is not declared in `pyproject.toml` or
either environment file, so this is an undeclared optional CPU dependency,
not a MUSA adaptation surface.

## Dependency disposition and orchestration boundary

The declared runtime dependency list is the 15 entries at
`pyproject.toml:50-66`: `jsonmerge`, `jsonschema`, `moorpy==1.2.1`, `numpy`,
`openmdao`, `openpyxl`, `orbit-nrel>=1.2.6`, `pandas`, `pydoe3`, `pyyaml`,
`scipy`, `sortedcontainers`, `statsmodels>=0.14.5`, `windIO`, and
`wombat>=0.13.1`. Optional build/test/docs/optimization groups are at
`pyproject.toml:76-89`; `meson`, `ninja`, `swig`, and `pytest` are optional
there, not GPU dependencies. `environment.yml:5-34` and
`environment_dev.yml:5-47` add CPU build/test packages (including compilers,
MPI/PETSc, Meson, Ninja, and pytest); neither mentions MUSA, CUDA, HIP, ROCm,
GPU, or RAFT.

Exact metadata search:

```
SRC=584c39191b61ab2654c1f1fab2871e0f5bec4064
git grep -I -i -n -E 'cuda|hip|musa|rocm|gpu|device|opencl|sycl|kokkos|cupy|numba|torch' \
  "$SRC" -- pyproject.toml setup.py environment.yml environment_dev.yml meson.build \
     meson_options.txt wisdem/meson.build wisdem/**/meson.build \
     wisdem/**/Makefile .github
```

Result: **0 lines**. `git grep -I -i -n` for the whole word `raft` over the
repository gives **5 lines in 2 paths**, all non-dependency text: three
“calculations from RAFT” comments in `wisdem/commonse/frustum.py` and two
concrete-foundation uses of “raft” in `wisdem/landbosse/model/FoundationCost.py`.
There is no RAFT import or package declaration.

Production-source import counts (excluding `wisdem/test`) are:

| dependency/edge | matching lines | matching paths | disposition |
| --- | ---: | ---: | --- |
| OpenMDAO | 158 | 52 | External required CPU orchestration/API (`openmdao.api`, MPI utilities). |
| NumPy | 691 | 85 | External required CPU array/math layer. |
| SciPy | 39 | 28 | External required CPU numerical routines. |
| CCBlade | 79 | 10 | Repository-owned Python package and Fortran extension; not an external dependency. |
| PyFrame3DD | 47 | 8 | Repository-owned Python/ C shared-library boundary; not an external dependency. |
| RAFT | 5 | 2 | Comments/unrelated noun only; no dependency. |

The 232 OpenMDAO reference lines in 130 paths across production, tests,
examples, and docs show that OpenMDAO supplies the orchestration layer; it does
not introduce a repository GPU backend. WISDEM's numerical modules exchange
ordinary NumPy arrays through OpenMDAO components and use Python loops,
SciPy, MPI, and the native CPU extensions described above.

## First downstream boundary and bounded next slice

No direct GPU migration point exists in this source commit. The first
MUSA-relevant *boundary to characterize later* is the existing CCBlade native
call, not a MUSA implementation:

* `wisdem/rotorse/rotor_power.py:338-362` constructs `CCBlade`; its OpenMDAO
  wrapper is `wisdem/ccblade/ccblade_component.py:612-700` (`CCBladeEvaluate`).
* `wisdem/ccblade/ccblade.py:606-620` (`CCBlade.__runBEM`) calls
  `_bem.relativewind` and `_bem.inductionfactors`; the production evaluator
  is `CCBlade.evaluate` at `:1133` and integrates with `_bem.thrusttorque` at
  `:1248-1258`. Derivative calls are explicit at `:679`, `:747`, `:823`, and
  `:1490`.
* The offline source/build set for that future slice is exactly
  `wisdem/ccblade/ccblade.py`, `wisdem/ccblade/ccblade_component.py`,
  `wisdem/ccblade/src/bem.f90`, `wisdem/ccblade/meson.build`, top-level
  `meson.build`, and `wisdem/meson.build`, plus NumPy/SciPy/OpenMDAO and the
  existing CCBlade tests. No RAFT package is needed.
* The CPU oracle is the existing `wisdem/test/test_ccblade/test_ccblade.py`
  (`TestNREL5MW.test_thrust_torque`) and gradient tests under
  `wisdem/test/test_ccblade/`. The repository CI build/run form is
  `python3 -m pip install --no-build-isolation --no-deps -e . -v` followed by
  `python3 -m pytest -q -p no:warnings --disable-warnings
  wisdem/test/test_ccblade/test_ccblade.py
  wisdem/test/test_ccblade/test_om_gradients.py`; these commands are recorded
  for a provisioned Python ≥3.11 CPU environment and were not silently
  substituted here.

The second native boundary is PyFrame3DD: `wisdem/pyframe3dd/pyframe3dd.py:450-477`
loads `_pyframe3dd` with ctypes and `:717-925` calls its C `run` API, built by
`wisdem/pyframe3dd/meson.build:2-31`. It is also CPU-only and is outside the
first bounded slice. Dynamic-GPU validation is therefore **not applicable to
this audit**; it must be designed only after a real MUSA kernel/backend is
implemented, with the CPU oracle above, numerical tolerance checks, explicit
MUSA device selection, and a profiler/device-activity check.

## Runtime limitations and decision

Probe (with `OMP_NUM_THREADS=2`) used Python's standard-library module and
metadata discovery:

```
python=3.10.12
numpy: spec=False version=<not-installed>
scipy: spec=False version=<not-installed>
openmdao: spec=False version=<not-installed>
numba: spec=False version=<not-installed>
raft: spec=False version=<not-installed>
musa: spec=False version=<not-installed>
cupy: spec=False version=<not-installed>
torch: spec=False version=<not-installed>
```

`python3 -m pip --version`, `python3 -m pytest --version`,
`python3 -m mesonbuild.mesonmain --version`, `meson --version`, and
`gfortran --version` all failed because the tools/modules are absent. The
requested CPU oracle collection (`python3 -m pytest -q -p no:cacheprovider
wisdem/test/test_ccblade/test_ccblade.py`) consequently exited 1 with
`No module named pytest`. `MUSA_HOME=/usr/local/musa` is present in the
environment, but `musacc`, `musa-clang`, and `musa-g++` are not on PATH; this
does not establish a usable MUSA 5.2.0 toolchain.

**Decision / next action: INCONCLUSIVE.** Static evidence is sufficient for a
**NO_GO** on an immediate GPU port (there is no repository-owned GPU kernel or
device API), and it identifies the bounded CCBlade `_bem` boundary for the next
real slice. Runtime correctness and dynamic MUSA relevance cannot be
established in this checkout until a Python ≥3.11 environment with the declared
CPU dependencies, Meson, a Fortran compiler, and an actual MUSA 5.2.0 toolchain
is provisioned. Re-run the recorded CPU oracle first; do not add a token probe
or claim whole-project MUSA support from this audit.
