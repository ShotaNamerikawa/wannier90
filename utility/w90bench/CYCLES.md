# Speed-up cycles (measure -> fix the largest cost -> verify against the original)

Machine: cloud container, x86_64 4 cores, gfortran/OpenMPI/OpenBLAS, 4 MPI ranks, OMP/BLAS threads = 1.
Verification: same nscf, original vs modified pw2wannier90 (+ wannier90), compare Amn/Mmn,
final Omega, centres, spreads and Wannier-interpolated bands on 300 random k (see compare_pw2wan.sh).

| Cycle | Change | Where | Benchmark | Before | After | Verification |
|---|---|---|---|---|---|---|
| 1 | Tabulate radial integrals of guiding functions (4-point Lagrange) | QE pw2wannier90 (`qe-patches/`) | Si 4WF 8^3, compute_amn | 10.0 s | 0.29 s | Si/Cu/BaTiO3/Si-8WF: |dA| <= 2e-8, Omega & centres identical, bands <= 0.02 meV |
| 2 | Run pw2wannier90 with k-point pools (`-nk = nprocs`) instead of G-vector distribution only | usage (bench.py) | Si 4WF 8^3, pw2wannier90 wall | 10.5 s | 2.9 s | Amn/Mmn identical to 1e-12 |
