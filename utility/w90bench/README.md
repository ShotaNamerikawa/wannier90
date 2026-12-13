# w90bench

Stage-by-stage timing of the QE + Wannier90 workflow: `pw.x` scf, nscf, `wannier90.x -pp`, `pw2wannier90.x`, `wannier90.x`.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # important: otherwise BLAS threads oversubscribe the MPI ranks
QE_BIN=... W90_BIN=... PSEUDO=... python3 bench.py tutorials/tutorial11 silicon --nk 8 --np 4 [--unk]
```

Writes `runs/<case>_k<nk>_np<np>/result.json` with wall times per stage, the pw2wannier90 internal clocks
(compute_amn, compute_mmn, ...), and the Wannier90 timing table.

`qe-patches/01-radialpart-tab.patch` (against QE 7.6) tabulates the radial Bessel integrals of the
hydrogenic guiding functions once per projection instead of recomputing them for every G vector at every k point.
Si 8x8x8 (4 MPI): compute_amn 10.0 s -> 0.3 s, pw2wannier90 total 15.1 s -> 5.7 s, max |ΔA_mn| = 2e-8.

Run pw2wannier90 with `-nk <nprocs>` (pools): G-vector distribution alone scales poorly for small cells.
See CYCLES.md for the log of speed-up iterations.

## Verification procedure (baseline: QE develop)

Agreement with the unmodified code is not enough: in QE 7.6 the reference itself was wrong
(see below), and a faithful speed-up reproduced that error. Every change is therefore checked
against quantities with a known exact value first, then against the baseline.

1. **Exact values** — `check_radial.py QE_SRC QE_BUILD` cuts `radialpart` (and
   `interp_radial_tab`, if present) out of `PP/src/pw2wannier90.f90`, compiles them with QE's
   upflib, and compares the radial Fourier transforms of the hydrogenic guiding functions
   (r = 1, 2, 3; l = 0..3; alpha = 0.5, 1, 2 bohr^-1; 0 <= q <= 12 bohr^-1) with closed-form
   results (l <= 2, derived with sympy) or adaptive quadrature (l = 3). Error is relative to
   max_q |F| of each (alpha, r, l); the check fails above 1e-6.
2. **Baseline** — `cmp_p2w.py` (Amn, Mmn) and `compare_w90.py` (Omega, centres, spreads,
   interpolated bands on 300 random k) against QE develop and the original Wannier90.
3. **Run-to-run reference** — for slowly converging cases, the baseline run on a different MPI
   rank count gives the size of rounding-level trajectory differences.

Result of step 1 (2026-12-13):

| tree | direct integral, worst | table + interpolation, worst | |
|---|---|---|---|
| QE develop fdfd371 | 1.8e-7 | 6.6e-7 | PASS |
| QE 7.6 release | r=1: 5.6e-3, r=2: 0.46, r=3: 0.99 | (not present) | FAIL |

QE 7.6 integrates on a log mesh cut at r = 10/alpha. That is a ~0.3-0.6 % error for r = 1, and
for r = 2, 3 (radial decay exp(-alpha r/2), exp(-alpha r/3)) most of the function is cut off.
develop (MR !2966) integrates on a uniform mesh out to 30 r/alpha. qe-patches/01 was written
against 7.6, kept its integration, and is superseded by develop: do not use it.

### End-to-end Amn check (`check_amn.py`)

Recomputes A_mn(k) = <psi_mk|g_n> in Python from the plane-wave coefficients in `PREFIX.save`
and the closed-form guiding functions (nothing taken from pw2wannier90), then compares with
the `.amn` files. Norm-conserving, collinear runs only. Case: `cases/si_amncheck`
(Si, NC pseudopotential, 4x4x4 k, 16 bands; projections Si:s r=1, Si:p r=2 zona=1.3, and a
d r=3 zona=0.8 off-site with rotated axes; 13 projections). Result (2026-12-13):

| pw2wannier90 | max abs(dA) (max abs(A) = 1.95) |
|---|---|
| QE develop fdfd371 | 6.2e-8 |
| QE develop + qe-patches/02 | 6.2e-8 |
| QE 7.6 release | 1.6 (r=1: 2e-3, r=2: 0.5, r=3: up to 2) |

### End-to-end Mmn check (`check_mmn.py`)

Recomputes M_mn(k,b) = sum_G c*_mk(G) c_n,k2(G+G0) from the saved wavefunctions (NC, collinear).
cases/si_amncheck with QE develop + qe-patches/02: max abs(dM) = 7.0e-13 (2026-12-13).
