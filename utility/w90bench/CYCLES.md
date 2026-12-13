# Speed-up cycles (measure -> fix the largest cost -> verify against the original)

Machine: cloud container, x86_64 4 cores, gfortran/OpenMPI/OpenBLAS, 4 MPI ranks, OMP/BLAS threads = 1.
Verification: same nscf, original vs modified pw2wannier90 (+ wannier90), compare Amn/Mmn,
final Omega, centres, spreads and Wannier-interpolated bands on 300 random k (see compare_pw2wan.sh).

| Cycle | Change | Where | Benchmark | Before | After | Verification |
|---|---|---|---|---|---|---|
| 1 | Tabulate radial integrals of guiding functions (4-point Lagrange) | QE pw2wannier90 (`qe-patches/`) | Si 4WF 8^3, compute_amn | 10.0 s | 0.29 s | Si/Cu/BaTiO3/Si-8WF: |dA| <= 2e-8, Omega & centres identical, bands <= 0.02 meV |
| 2 | Run pw2wannier90 with k-point pools (`-nk = nprocs`) instead of G-vector distribution only | usage (bench.py) | Si 4WF 8^3, PW2WANNIER clock | 4.2 s | 2.4 s | Amn/Mmn identical to 1e-12 |
| 3 | wannierise: diagonalise the search direction once per iteration and reuse it for the trial and the optimal step; disentangle: Z matrix by gather + ZHERK instead of a strided triple loop, ZHEEVR for only the needed eigenpairs instead of all with ZHPEVX | src/wannierise.F90, src/disentangle.F90 | Si 8-atom cell, 32 WF from 40 bands, 4^3 (new benchmark `cases/si8`), wannier90.x wall (best of 3) | 9.13 s | 7.03 s | 5 systems (compare_w90.py): Omega diff <= 1e-7 A^2, centres <= 1e-6 A, spreads <= 4e-7 A^2, bands <= 0.01 meV |

Notes for cycle 3: u_and_m 2.9 s -> 1.1-1.7 s, zmatrix 0.60 s -> 0.33 s. extract_3 is dominated by the
all-reduce of u_matrix_opt and did not change. Timings in this container vary by about +-10 %.
| 4 | Mmn: apply the k+b reciprocal-lattice shift by re-indexing G vectors instead of an inverse FFT, a phase multiply and a forward FFT per band (used when the FFT grid is not distributed, i.e. one process per pool; falls back to FFT otherwise) | QE pw2wannier90 (`qe-patches/02-mmn-gshift-reindex.patch`, on top of 01) | pw2wannier90 -nk 4 wall; compute_u_kb | Si8: 4.45 s (u_kb 1.46 s); Si 8^3: 2.77 s (0.89 s) | Si8: 3.41 s (0.66 s); Si 8^3: 2.05 s (0.32 s) | Si/Cu/BaTiO3/Si8: Amn identical, Mmn differ by <= 1e-12 (print precision) (cmp_p2w.py) |
| 5 | wannierise: search-direction eigen-decomposition with ZHEEVD and a queried workspace (was ZHEEV with the minimal 4N workspace, i.e. unblocked) | src/wannierise.F90 | Si8 wannier90.x wall, best of 3 (4 MPI) | 7.03 s | 6.39 s (ref 9.25 s) | 5 systems: Omega <= 2e-8 A^2, centres <= 1e-6 A, bands <= 0.01 meV. Serial dir_eig 2.9 s -> 1.6 s |
| 6 | disentangle: one pass over (k,b) after the U update computes M U_{k+b} once and gives Omega_I, the frozen-state part of the next Omega_I1, and the next Z matrix (previously three passes with their own ZGEMMs) | src/disentangle.F90 | Si8 dis: main (serial) / wannier90.x wall (4 MPI, interleaved with cycle-5 binary) | 6.65 s / 6.84-7.40 s | 4.60 s / 6.63-7.06 s | 5 systems: Omega <= 2e-8 A^2, centres <= 1e-6 A; disentanglement iterations print identical values |

From cycle 6 on, timings are compared against the previous cycle's binary in interleaved runs because the
container's run-to-run variation (+-10 %) is as large as the remaining gains.
| 7 | wannierise: trial step of the line search computes only diag(cdq_k^+ M cdq_{k+b}) (one ZGEMM instead of two per (k,b), no U update, no M backup/restore); Omega_OD from Omega_I by Frobenius-norm invariance. Standard functional only (not SS, selective localisation or site symmetry) | src/wannierise.F90 | Si8 wannier90.x wall (4 MPI, interleaved with cycle-6 binary); serial wann: main | 6.07-7.09 s; 8.95 s | 5.64-5.83 s; 7.34 s | 5 systems vs original: Omega <= 3e-7 A^2, centres <= 2e-6 A, spreads <= 6e-6 A^2, bands <= 0.02 meV (the trial spread differs at rounding level, so the iteration path is not bit-identical) |
| 8 | disentangle: Z-matrix diagonalisation with ZHEEVR RANGE='A' and keep the top num_wann-ndimfroz pairs, instead of RANGE='I' (the subset path is ~2x slower for 24x24 in OpenBLAS LAPACK) | src/disentangle.F90 | Si8 serial wannier90.x (interleaved with cycle-7 binary); dis: extract_3 | 13.1-14.0 s; 2.39-2.45 s | 12.3-13.1 s; 1.34-1.45 s | 4 systems vs original: Omega <= 9e-8 A^2, centres <= 1e-6 A, spreads <= 8e-7 A^2, bands <= 0.015 meV |
| - | (tried, reverted) replace the per-iteration MPI_Allreduce of cdq / u_matrix_opt with an in-place MPI_Allgatherv | src/comms.F90 etc. | Si8 wannier90.x 4 MPI interleaved | 5.03-5.72 s | 5.01-5.28 s | within noise on one 4-core node (micro-benchmark: 0.5 -> 0.16 ms per 1 MB call); may matter on multi-node runs. Patch kept out of the branch |
| 9 | overlap_read: every rank still reads the whole .mmn, but only parses the blocks of its own k-points and skips the other records unconverted | src/overlap.F90 | Si8 wannier90.x 4 MPI (interleaved with cycle-8 binary); overlap: read | 5.68-6.09 s; 0.58-0.79 s | 5.19-5.45 s; 0.32-0.48 s | 4 systems (4 MPI) + Cu (3 MPI, uneven split) vs original: results identical to cycle 8 |

## End-to-end after cycle 9 (Si8 32WF, 4x4x4 k, 4 MPI, 3 interleaved runs)

| | pw2wannier90.x | wannier90.x | total |
|---|---|---|---|
| original QE 7.6 + Wannier90 | 21.6-24.8 s | 7.6-9.2 s | 29.1-34.0 s |
| cycles 1-9 | 3.7-3.8 s | 5.1-5.3 s | 8.9-9.1 s |

Final Omega differs by 3e-7 A^2. Stopped here: every remaining item is below ~0.6 s
(wannierise ZHEEVD/ZGEMM on 32x32 matrices already run near the single-core BLAS peak,
the Z-matrix ZHEEVR, formatted .mmn write/read, wavefunction reads in pw2wannier90),
and changing any one of them moves the total by less than the run-to-run noise.

## Heavier check: Bi2Te3 with SOC (cases/bi2te3)

Rhombohedral 5 atoms, PseudoDojo FR ONCV (Bi 5d, Te 4d in valence), 45 Ry, noncollinear + SOC,
4x4x4 k (64 points, no symmetry), nbnd 100, exclude_bands 1-60, num_bands 40, 30 spinor WFs (Bi p, Te p),
dis_froz_max = E_F + 1 eV (E_F = 9.44 eV; replace FROZMAX in bt.win). 4 MPI.

| stage | original | cycles 1-9 |
|---|---|---|
| scf / nscf (pw.x, unchanged) | 8.4 min / 24 min | same |
| pw2wannier90.x (original without -nk / with -nk 4) | 120.8 s / 108.7 s | 12.1 s (compute_u_kb 69 s -> 5.9 s, compute_amn 45 s -> 0.9 s) |
| wannier90.x, 200 iterations | 9.6 s | 7.7 s |
| wannier90.x, 3000 iterations | 77 s | 48 s |

Mmn identical (1e-12), Amn 5e-9. Disentanglement identical. Wannierisation is not converged after 200
(or even 3000) iterations in this case (flat spread functional), so rounding-level differences move the
trajectory: after 200 iterations dOmega = 9e-6 A^2 of 380 A^2, centres 1.6e-5 A, bands 0.009 meV; the
original code alone run on 3 instead of 4 MPI ranks differs by 1.4e-6 A^2 / 3e-6 A (200 it) and
7.7e-6 A^2 / 6.5e-4 A (3000 it), against 3.1e-5 A^2 / 2.6e-3 A for the modified code at 3000 iterations.

## Re-baseline on QE develop (fdfd371, 2026-12)

QE develop already contains MR !2966 (tabulated guiding-function radial integrals, same idea as
qe-patches/01, which is therefore obsolete) and MR !2977 (k+b wavefunctions exchanged between pools).
compute_u_kb still applies the G shift with two FFTs per band, so qe-patches/02 still helps; it applies
unchanged to develop (02-mmn-gshift-reindex-develop.patch). 4 MPI, Mmn identical to 1e-12.

| system | develop (no -nk / -nk 4) | develop + 02 (-nk 4) | W90 original | W90 cycles 3-9 | total develop+W90 orig -> develop+02+W90 new |
|---|---|---|---|---|---|
| Si8 32WF | 19.2 s / 4.6 s | 3.5 s (u_kb 1.98 -> 0.78 s) | 10.1 s | 6.6 s | 14.7 s -> 10.1 s |
| Bi2Te3 SOC 30WF | 104.4 s / 78.1 s | 12.7 s (u_kb 73.6 -> 9.0 s) | 10.2 s | 6.8 s | 88.3 s -> 19.5 s |

Amn from develop differs from QE 7.6 by up to 6e-4: develop integrates the hydrogenic radial functions
on a uniform mesh out to 30 r/alpha, whereas 7.6 used a log mesh cut at 10/alpha. For r=1, l=0 against
the analytic transform the relative error is ~1e-3 in 7.6 and ~1e-8 in develop, so develop is the more
accurate one. The effect on the final spread is small (Si8 Omega 79.215071059 vs 79.215071160 A^2).
