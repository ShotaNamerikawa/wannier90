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
