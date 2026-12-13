#!/usr/bin/env python3
"""Independent recomputation of A_mn(k) = <psi_mk | g_n> from the QE wavefunctions.

Only for norm-conserving, collinear, non-gamma-only runs (no S operator, no spinors).
Nothing is taken from pw2wannier90: the plane-wave coefficients are read from
PREFIX.save/wfcK.dat, the guiding functions are built from the projection block
of SEED.nnkp with
    g_n(q) = 4 pi / sqrt(Omega) (-i)^l F_l(|q|) Y_{l,mr}(q in the local frame) e^{-i q.tau},
    q = k + G,  F_l(q) = int_0^inf j_l(q r) R_r(r) r^2 dr  (closed form, see check_radial.py),
and the real harmonics written out from the Wannier90 user guide (Table 3.1), with
y = z x x. zona is taken in bohr^-1, as pw2wannier90 does.
Usage: check_amn.py SAVE_DIR SEED.nnkp SEED.amn [more .amn files to compare]
"""
import sys, re
import numpy as np
import xml.etree.ElementTree as ET
from scipy.io import FortranFile
sys.path.insert(0, __import__("os").path.dirname(__file__))
from check_radial import closed
import mpmath as mp

def harmonic(l, mr, x, y, z):
    r = np.sqrt(x*x + y*y + z*z); r = np.where(r == 0, 1, r)
    x, y, z = x/r, y/r, z/r
    pi = np.pi
    if l == 0: return np.full_like(x, 1/np.sqrt(4*pi))
    if l == 1: return np.sqrt(3/(4*pi)) * [z, x, y][mr-1]
    if l == 2:
        return [np.sqrt(5/(16*pi))*(3*z*z - 1), np.sqrt(15/(4*pi))*x*z, np.sqrt(15/(4*pi))*y*z,
                np.sqrt(15/(16*pi))*(x*x - y*y), np.sqrt(15/(4*pi))*x*y][mr-1]
    raise ValueError("l=%d not implemented" % l)

def Fl(l, rr, alpha, q):
    """F_l(q; alpha) = alpha^-3/2 F_l(q/alpha; 1), closed form."""
    f = np.vectorize(lambda t: float(closed(rr, l, mp.mpf(t))))
    return alpha**-1.5 * f(q/alpha)

def main():
    save, nnkp, amns = sys.argv[1], sys.argv[2], sys.argv[3:]
    root = ET.parse(save + "/data-file-schema.xml").getroot()
    cell = root.find(".//output/atomic_structure/cell")
    A = np.array([[float(v) for v in cell.find(t).text.split()] for t in ("a1", "a2", "a3")])
    omega = abs(np.linalg.det(A))
    txt = open(nnkp).read()
    blk = re.search(r"begin projections\s+(\d+)\s+(.*?)end projections", txt, re.S)
    nproj = int(blk.group(1)); lines = blk.group(2).split("\n")
    proj = []
    for i in range(nproj):
        a = lines[2*i].split(); b = lines[2*i+1].split()
        c = np.array(list(map(float, a[:3]))) @ A
        zax = np.array(list(map(float, b[0:3]))); xax = np.array(list(map(float, b[3:6])))
        zax /= np.linalg.norm(zax); xax /= np.linalg.norm(xax)
        proj.append(dict(c=c, l=int(a[3]), mr=int(a[4]), r=int(a[5]), z=zax, x=xax, y=np.cross(zax, xax), zona=float(b[6])))
    nk = int(re.search(r"begin kpoints\s+(\d+)", txt).group(1))
    ref = None
    for ik in range(1, nk + 1):
        f = FortranFile("%s/wfc%d.dat" % (save, ik), "r")
        h = f.read_record(np.dtype([("ik", "<i4"), ("xk", "<f8", 3), ("isp", "<i4"), ("gam", "<i4"), ("sc", "<f8")]))
        ngw, igwx, npol, nbnd = f.read_ints("<i4")
        if npol != 1 or h["gam"][0]: sys.exit("collinear, non-gamma-only runs only")
        B = f.read_reals("<f8").reshape(3, 3)
        mill = f.read_ints("<i4").reshape(igwx, 3)
        c = np.array([f.read_record("<c16")[:igwx] for _ in range(nbnd)])
        q = h["xk"][0] + mill @ B
        qn = np.linalg.norm(q, axis=1)
        if ref is None: ref = np.zeros((nbnd, nproj, nk), complex)
        for n, p in enumerate(proj):
            ql = np.stack([q @ p["x"], q @ p["y"], q @ p["z"]])
            g = 4*np.pi/np.sqrt(omega) * (-1j)**p["l"] * Fl(p["l"], p["r"], p["zona"], qn) \
                * harmonic(p["l"], p["mr"], *ql) * np.exp(-1j * (q @ p["c"]))
            ref[:, n, ik-1] = np.conj(c) @ g
    print("independent A_mn: %d bands x %d projections x %d k, max|A| = %.3f" % (nbnd, nproj, nk, abs(ref).max()))
    for fn in amns:
        d = np.loadtxt(fn, skiprows=2)
        A_ = np.zeros_like(ref)
        A_[d[:, 0].astype(int)-1, d[:, 1].astype(int)-1, d[:, 2].astype(int)-1] = d[:, 3] + 1j*d[:, 4]
        diff = abs(A_ - ref)
        per = diff.max(axis=(0, 2))
        print("%-30s max|dA| = %.1e   per projection: %s" % (fn, diff.max(), " ".join("%.0e" % v for v in per)))

if __name__ == "__main__":
    main()
