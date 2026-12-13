# w90viz

Makes a single self-contained HTML page that helps decide whether a Wannier90 run is good.

```
pip install -e utility/w90viz
w90viz <run_dir> <seedname> [--dft-xml <bands_run>/prefix.save/data-file-schema.xml]
open <run_dir>/<seedname>_w90viz.html
```

What it checks (summary cards are OK / check / problem):

| Section | Input files | Check |
|---|---|---|
| Spread convergence | `.wout` | Ω_I (disentanglement), Ω_D, Ω_OD, Ω_total and |ΔΩ| per iteration |
| DFT vs Wannier bands | `_hr.dat` (+ `_wsvec.dat`), `.eig`, `.win`; optional QE `bands` run XML | Interpolated bands vs DFT on an off-mesh k-path, error inside the frozen window; on-mesh consistency |
| Centres and symmetry | `.wout` | Space group with spglib; every WF centre must map onto a centre with the same spread under every operation; orbits and nearest atoms |
| Hopping decay | `_hr.dat`, `.wout` | |H_mn(R)| vs distance, decay length, plateau at large R |
| WF shapes | `_0000N.xsf` | Isosurfaces at ±25% of max |

Recommended `.win` flags: `write_hr = true`, `bands_plot = true` (with `kpoint_path`), `wannier_plot = true`.
For the off-mesh band check, run `pw.x` with `calculation='bands'` on a k-path in a copy of the `.save` directory.

The symmetry check here tests the centres only. For symmetry-adapted WFs and checks on the WFs themselves, use symWannier.
