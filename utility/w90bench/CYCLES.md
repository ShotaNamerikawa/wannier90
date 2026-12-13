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
