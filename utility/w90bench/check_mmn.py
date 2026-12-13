#!/usr/bin/env python3
"""Independent recomputation of M_mn(k,b) = <u_mk | u_n,k+b> from the QE wavefunctions.

Norm-conserving, collinear runs only (no augmentation term, no spinors). With
k + b = k2 + G0 (k2 and G0 = nncell from SEED.nnkp), u_{n,k+b}(G) = c_{n,k2}(G + G0), so
    M_mn(k,b) = sum_G conj(c_{m,k}(G)) c_{n,k2}(G + G0),
matched through the Miller indices stored in PREFIX.save/wfcK.dat. Nothing is taken
from pw2wannier90.
Usage: check_mmn.py SAVE_DIR SEED.nnkp SEED.mmn [more .mmn files]
"""
import sys, re
import numpy as np
from scipy.io import FortranFile

def read_wfc(save, ik):
    f = FortranFile("%s/wfc%d.dat" % (save, ik), "r")
    h = f.read_record(np.dtype([("ik", "<i4"), ("xk", "<f8", 3), ("isp", "<i4"), ("gam", "<i4"), ("sc", "<f8")]))
    ngw, igwx, npol, nbnd = f.read_ints("<i4")
    if npol != 1 or h["gam"][0]: sys.exit("collinear, non-gamma-only runs only")
    f.read_reals("<f8")
    mill = f.read_ints("<i4").reshape(igwx, 3)
    c = np.array([f.read_record("<c16")[:igwx] for _ in range(nbnd)])
    return mill, c

def main():
    save, nnkp, mmns = sys.argv[1], sys.argv[2], sys.argv[3:]
    txt = open(nnkp).read()
    nk = int(re.search(r"begin kpoints\s+(\d+)", txt).group(1))
    m = re.search(r"begin nnkpts\s+(\d+)\s+(.*?)end nnkpts", txt, re.S)
    nb = int(m.group(1))
    nn = np.array(m.group(2).split(), int).reshape(nk * nb, 5)
    wf = [read_wfc(save, ik) for ik in range(1, nk + 1)]
    ref = {}
    for k1, k2, g1, g2, g3 in nn:
        mill1, c1 = wf[k1 - 1]; mill2, c2 = wf[k2 - 1]
        idx = {tuple(v): i for i, v in enumerate(mill2)}
        G0 = np.array([g1, g2, g3])
        j = np.array([idx.get(tuple(v + G0), -1) for v in mill1])
        ok = j >= 0
        ref[(k1, k2, g1, g2, g3)] = np.conj(c1[:, ok]) @ c2[:, j[ok]].T      # (m, n)
    nbnd = wf[0][1].shape[0]
    print("independent M_mn: %d bands, %d k, %d b-vectors" % (nbnd, nk, nb))
    for fn in mmns:
        L = open(fn).read().split("\n")[2:]
        worst = 0.0; i = 0
        while i < len(L) and L[i].strip():
            key = tuple(map(int, L[i].split())); i += 1
            v = np.array([list(map(float, L[i + t].split())) for t in range(nbnd * nbnd)])
            i += nbnd * nbnd
            M = (v[:, 0] + 1j * v[:, 1]).reshape(nbnd, nbnd).T   # file: m fastest
            worst = max(worst, abs(M - ref[key]).max())
        print("%-30s max|dM| = %.1e" % (fn, worst))

if __name__ == "__main__":
    main()
