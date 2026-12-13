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
