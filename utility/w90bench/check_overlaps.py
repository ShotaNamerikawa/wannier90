#!/usr/bin/env python3
"""Independent recomputation of A_mn(k) and M_mn(k,b) from the QE wavefunctions.

Nothing is taken from pw2wannier90. Inputs are the plane-wave coefficients in
PREFIX.save/wfcK.dat, the cell and atoms in PREFIX.save/data-file-schema.xml, the
pseudopotential files (UPF v1 or v2) in PREFIX.save, and SEED.nnkp.

Definitions (q = k + G, Omega = cell volume, Y = any orthonormal set of real
spherical harmonics, here built from scipy's complex ones):

  <beta_{I,i,m}|psi> = 4 pi/sqrt(Omega) sum_G c(G) i^l Y_lm(q) e^{i q.tau_I} int (r beta_i) j_l(q r) r dr
  S = 1 + sum_I sum_ij |beta_I,i> q_ij <beta_I,j|,     q_ij = delta_{lm,l'm'} int (r^2 Q^0_ij) dr
  A_mn(k) = <psi_mk| S |g_n>,  g_n as in check_amn.py (Wannier90 user guide definitions)
  M_mn(k,b) = sum_G c*_mk(G) c_n,k2(G+G0)
              + sum_I sum_ij <psi_mk|beta_I,i> e^{-i b.tau_I} Qt_ij(b) <beta_I,j|psi_n,k2>
  Qt_ij(b) = sum_LM 4 pi (-i)^L Y_LM(b) Gaunt(l_i m_i, l_j m_j, L M) int (r^2 Q^L_ij) j_L(|b| r) dr

UPF v1 Q functions inside r_inner are rebuilt from PP_QFCOEF:
r^2 Q^L(r) = sum_n qfcoef(n, L) r^(2(n-1)) r^(L+2).
Spinors (npol = 2) are supported for norm-conserving pseudopotentials with the spin
quantisation axis along +-z (the only case where the spinor guiding function has no
convention-dependent phase). Ultrasoft/PAW together with spinors is not supported.

Usage: check_overlaps.py SAVE_DIR SEED.nnkp [--amn F ...] [--mmn F ...]
"""
import argparse, re, sys, os
import numpy as np
import xml.etree.ElementTree as ET
from scipy.io import FortranFile
from scipy.special import spherical_jn, sph_harm_y
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_radial import reference
import mpmath as mp

# ---------------------------------------------------------------- harmonics
def real_ylm(l, xyz):
    """All 2l+1 real spherical harmonics (orthonormal) at unit vectors xyz (n,3)."""
    x, y, z = xyz.T
    th = np.arccos(np.clip(z, -1, 1)); ph = np.arctan2(y, x)
    out = []
    for m in range(-l, l + 1):
        Y = sph_harm_y(l, abs(m), th, ph)
        if m == 0: out.append(Y.real)
        elif m > 0: out.append(np.sqrt(2) * (-1) ** m * Y.real)
        else: out.append(np.sqrt(2) * (-1) ** m * Y.imag)
    return np.array(out)                                     # (2l+1, n)

def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    u = v / np.where(n == 0, 1, n)
    u[n[..., 0] == 0] = [0, 0, 1]
    return u

_gaunt = {}
def gaunt(l1, l2, L):
    """G[m1, m2, M] = int Y_l1m1 Y_l2m2 Y_LM dOmega, by product quadrature (exact for these degrees)."""
    key = (l1, l2, L)
    if key not in _gaunt:
        xg, wg = np.polynomial.legendre.leggauss(24)
        nph = 48; ph = 2 * np.pi * np.arange(nph) / nph
        ct = np.repeat(xg, nph); w = np.repeat(wg, nph) * 2 * np.pi / nph
        st = np.sqrt(1 - ct ** 2); P = np.tile(ph, len(xg))
        xyz = np.stack([st * np.cos(P), st * np.sin(P), ct], 1)
        a, b, c = real_ylm(l1, xyz), real_ylm(l2, xyz), real_ylm(L, xyz)
        _gaunt[key] = np.einsum("in,jn,kn,n->ijk", a, b, c, w)
    return _gaunt[key]

def w90_harmonic(l, mr, x, y, z):
    """Wannier90 user guide, Table 3.1 (local frame)."""
    r = np.sqrt(x * x + y * y + z * z); r = np.where(r == 0, 1, r)
    x, y, z = x / r, y / r, z / r
    pi = np.pi
    if l == 0: return np.full_like(x, 1 / np.sqrt(4 * pi))
    if l == 1: return np.sqrt(3 / (4 * pi)) * [z, x, y][mr - 1]
    if l == 2:
        return [np.sqrt(5 / (16 * pi)) * (3 * z * z - 1), np.sqrt(15 / (4 * pi)) * x * z, np.sqrt(15 / (4 * pi)) * y * z,
                np.sqrt(15 / (16 * pi)) * (x * x - y * y), np.sqrt(15 / (4 * pi)) * x * y][mr - 1]
    if l == 3:
        c = [np.sqrt(7 / (16 * pi)) * z * (5 * z * z - 3), np.sqrt(21 / (32 * pi)) * x * (5 * z * z - 1),
             np.sqrt(21 / (32 * pi)) * y * (5 * z * z - 1), np.sqrt(105 / (16 * pi)) * z * (x * x - y * y),
             np.sqrt(105 / (4 * pi)) * x * y * z, np.sqrt(35 / (32 * pi)) * x * (x * x - 3 * y * y),
             np.sqrt(35 / (32 * pi)) * y * (3 * x * x - y * y)]
        return c[mr - 1]
    raise ValueError("l = %d guiding functions (hybrids) not implemented" % l)

HYBRIDS = {  # Wannier90 user guide, Table 3.2: list of (l, mr, coefficient)
    -1: [[(0, 1, 1/np.sqrt(2)), (1, 2, 1/np.sqrt(2))], [(0, 1, 1/np.sqrt(2)), (1, 2, -1/np.sqrt(2))]],
    -2: [[(0, 1, 1/np.sqrt(3)), (1, 2, -1/np.sqrt(6)), (1, 3, 1/np.sqrt(2))],
         [(0, 1, 1/np.sqrt(3)), (1, 2, -1/np.sqrt(6)), (1, 3, -1/np.sqrt(2))],
         [(0, 1, 1/np.sqrt(3)), (1, 2, 2/np.sqrt(6))]],
    -3: [[(0, 1, .5), (1, 2, .5), (1, 3, .5), (1, 1, .5)], [(0, 1, .5), (1, 2, .5), (1, 3, -.5), (1, 1, -.5)],
         [(0, 1, .5), (1, 2, -.5), (1, 3, .5), (1, 1, -.5)], [(0, 1, .5), (1, 2, -.5), (1, 3, -.5), (1, 1, .5)]],
}

def components(l, mr):
    """Guiding function angular part as a list of (l, mr, coefficient)."""
    if l >= 0: return [(l, mr, 1.0)]
    if l not in HYBRIDS: raise ValueError("hybrid l = %d not implemented" % l)
    return HYBRIDS[l][mr - 1]

# ---------------------------------------------------------------- radial
def simpson(f, rab):
    """Simpson rule on a mesh given by rab = dr/di (odd number of points used)."""
    N = f.shape[-1]
    n = N if N % 2 == 1 else N - 1
    w = np.zeros(n); w[0:n - 1:2] += 1; w[1:n - 1:2] += 4; w[2:n:2] += 1
    return np.sum(w * f[..., :n] * rab[..., :n], axis=-1) / 3.0

def hankel(f_r, l, r, rab, qs, power):
    """int f(r) j_l(q r) r^power dr for all q (f given on the mesh)."""
    qs = np.asarray(qs)
    out = np.empty(len(qs))
    for s in range(0, len(qs), 2000):
        q = qs[s:s + 2000, None]
        out[s:s + 2000] = simpson(f_r[None, :] * spherical_jn(l, q * r[None, :]) * r[None, :] ** power, rab[None, :])
    return out

def radial_cached(f_r, l, r, rab, qn, power):
    """Same as hankel, evaluated once per distinct |q| (rounded to 1e-10)."""
    key = np.round(qn, 10)
    uq, inv = np.unique(key, return_inverse=True)
    return hankel(f_r, l, r, rab, uq, power)[inv]

# ---------------------------------------------------------------- UPF
def floats(s):
    return np.array(s.replace("D", "E").replace("d", "e").split(), float)

def read_upf(path):
    t = open(path, errors="replace").read()
    p = {}
    if "<UPF version" in t:
        p["r"] = floats(re.search(r"<PP_R[^>]*>(.*?)</PP_R>", t, re.S).group(1))
        p["rab"] = floats(re.search(r"<PP_RAB[^>]*>(.*?)</PP_RAB>", t, re.S).group(1))
        n = len(p["r"])
        betas = []
        for m in re.finditer(r"<PP_BETA\.(\d+)([^>]*)>(.*?)</PP_BETA\.\1>", t, re.S):
            l = int(re.search(r'angular_momentum="\s*(\d+)', m.group(2)).group(1))
            v = floats(m.group(3)); b = np.zeros(n); b[:len(v)] = v
            betas.append((l, b))
        p["betas"] = betas
        aug = re.search(r"<PP_AUGMENTATION([^>]*)>", t)
        p["us"] = aug is not None
        if p["us"]:
            nb = len(betas)
            p["q"] = floats(re.search(r"<PP_Q[ >][^>]*>?(.*?)</PP_Q>", t, re.S).group(1)).reshape(nb, nb)
            ql = {}
            for m in re.finditer(r"<PP_QIJL\.(\d+)\.(\d+)\.(\d+)[^>]*>(.*?)</PP_QIJL\.\1\.\2\.\3>", t, re.S):
                i, j, L = map(int, m.groups()[:3]); v = floats(m.group(4)); f = np.zeros(n); f[:len(v)] = v
                ql[(i - 1, j - 1, L)] = f; ql[(j - 1, i - 1, L)] = f
            if not ql:
                for m in re.finditer(r"<PP_QIJ\.(\d+)\.(\d+)[^>]*>(.*?)</PP_QIJ\.\1\.\2>", t, re.S):
                    i, j = int(m.group(1)) - 1, int(m.group(2)) - 1; v = floats(m.group(3)); f = np.zeros(n); f[:len(v)] = v
                    for L in range(0, 2 * max(b[0] for b in betas) + 1):
                        ql[(i, j, L)] = f; ql[(j, i, L)] = f
            p["qfuncl"] = ql
        # Radial integrals stop at kkbeta, the largest projector cutoff index (and, for PAW,
        # the augmentation cutoff index), as the UPF definition used by pw.x does; the
        # tabulated values beyond it are not part of the projectors.
        kb = [int(x) for x in re.findall(r'<PP_BETA\.\d+[^>]*?cutoff_radius_index="\s*(\d+)', t, re.S)]
        kk = max(kb) if kb else n
        if 'is_paw="T"' in t or "is_paw='T'" in t:
            m = re.search(r'<PP_AUGMENTATION[^>]*?cutoff_r_index="\s*(\d+)', t, re.S)
            if m: kk = max(kk, int(m.group(1)))
        for (l, b) in betas: b[kk:] = 0
        for f in p.get("qfuncl", {}).values(): f[kk:] = 0
        p["kkbeta"] = kk
        return p
    # UPF v1
    p["r"] = floats(re.search(r"<PP_R>(.*?)</PP_R>", t, re.S).group(1))
    p["rab"] = floats(re.search(r"<PP_RAB>(.*?)</PP_RAB>", t, re.S).group(1))
    n = len(p["r"])
    betas = []
    for m in re.finditer(r"<PP_BETA>(.*?)</PP_BETA>", t, re.S):
        lines = m.group(1).strip().split("\n")
        l = int(lines[0].split()[1]); kk = int(lines[1].split()[0])
        v = floats(" ".join(lines[2:]))[:kk]; b = np.zeros(n); b[:kk] = v
        betas.append((l, b))
    p["betas"] = betas
    qij = re.search(r"<PP_QIJ>(.*?)</PP_QIJ>", t, re.S)
    p["us"] = qij is not None
    if p["us"]:
        body = qij.group(1)
        nqf = int(body.strip().split()[0])
        rin = np.array([float(x.split()[1]) for x in
                        re.search(r"<PP_RINNER>(.*?)</PP_RINNER>", body, re.S).group(1).strip().split("\n")]) if nqf else []
        nqlc = len(rin)
        nb = len(betas); q = np.zeros((nb, nb)); ql = {}
        blocks = re.split(r"\n\s*(\d+)\s+(\d+)\s+(\d+)\s+i\s+j\s+\(l\(j\)\)\s*\n", body)
        for s in range(1, len(blocks), 4):
            i, j = int(blocks[s]) - 1, int(blocks[s + 1]) - 1
            rest = blocks[s + 3]
            qint = float(rest.split()[0]); q[i, j] = q[j, i] = qint
            qf_txt = rest.split("Q_int", 1)[1]
            coef = None
            if "<PP_QFCOEF>" in qf_txt:
                qf_txt, ctxt = qf_txt.split("<PP_QFCOEF>")
                coef = floats(ctxt.split("</PP_QFCOEF>")[0]).reshape(nqlc, nqf)   # (L, n): n fastest
            qfunc = floats(qf_txt)[:n]
            r = p["r"]
            for L in range(nqlc):
                f = qfunc.copy()
                if coef is not None:
                    inside = r < rin[L]
                    f[inside] = np.polyval(coef[L][::-1], r[inside] ** 2) * r[inside] ** (L + 2)
                ql[(i, j, L)] = f; ql[(j, i, L)] = f
        p["q"] = q; p["qfuncl"] = ql
    return p

# ---------------------------------------------------------------- QE files
def read_wfc(save, ik):
    f = FortranFile("%s/wfc%d.dat" % (save, ik), "r")
    h = f.read_record(np.dtype([("ik", "<i4"), ("xk", "<f8", 3), ("isp", "<i4"), ("gam", "<i4"), ("sc", "<f8")]))
    ngw, igwx, npol, nbnd = f.read_ints("<i4")
    if h["gam"][0]: sys.exit("gamma_only runs are not supported")
    B = f.read_reals("<f8").reshape(3, 3)
    mill = f.read_ints("<i4").reshape(igwx, 3)
    c = np.array([f.read_record("<c16")[:npol * igwx] for _ in range(nbnd)]).reshape(nbnd, npol, igwx)
    return h["xk"][0], B, mill, c

def read_system(save):
    root = ET.parse(save + "/data-file-schema.xml").getroot()
    st = root.find(".//output/atomic_structure")
    A = np.array([[float(v) for v in st.find("cell/" + t).text.split()] for t in ("a1", "a2", "a3")])
    atoms = [(a.get("name"), np.array(a.text.split(), float)) for a in st.findall("atomic_positions/atom")]
    species = {s.get("name"): s.find("pseudo_file").text.strip() for s in root.findall(".//output/atomic_species/species")}
    return A, atoms, species

def read_nnkp(path):
    t = open(path).read()
    nk = int(re.search(r"begin kpoints\s+(\d+)", t).group(1))
    spinors = re.search(r"begin spinor_projections", t) is not None
    blk = re.search(r"begin (spinor_)?projections\s+(\d+)\s+(.*?)end (spinor_)?projections", t, re.S)
    np_ = int(blk.group(2)); lines = [x for x in blk.group(3).split("\n") if x.strip()]
    per = 3 if spinors else 2
    proj = []
    for i in range(np_):
        a = lines[per * i].split(); b = lines[per * i + 1].split()
        d = dict(f=np.array(a[:3], float), l=int(a[3]), mr=int(a[4]), r=int(a[5]),
                 z=unit(np.array(b[0:3], float)), x=unit(np.array(b[3:6], float)), zona=float(b[6]))
        d["y"] = np.cross(d["z"], d["x"])
        if spinors:
            s = lines[per * i + 2].split(); d["spin"] = int(s[0]); d["sq"] = unit(np.array(s[1:4], float))
        proj.append(d)
    m = re.search(r"begin nnkpts\s+(\d+)\s+(.*?)end nnkpts", t, re.S)
    nb = int(m.group(1)); nn = np.array(m.group(2).split(), int).reshape(nk * nb, 5)
    ex = re.search(r"begin exclude_bands\s+(\d+)\s+(.*?)end exclude_bands", t, re.S)
    excl = [int(x) - 1 for x in ex.group(2).split()] if ex and int(ex.group(1)) else []
    return nk, proj, nn, excl

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save"); ap.add_argument("nnkp")
    ap.add_argument("--amn", nargs="*", default=[]); ap.add_argument("--mmn", nargs="*", default=[])
    ap.add_argument("--no-aug", action="store_true",
                    help="drop the S / augmentation terms (sensitivity test: the comparison must then fail)")
    a = ap.parse_args()
    A, atoms, species = read_system(a.save)
    omega = abs(np.linalg.det(A)); pref = 4 * np.pi / np.sqrt(omega)
    pps = {s: read_upf(os.path.join(a.save, f)) for s, f in species.items()}
    us = any(p["us"] for p in pps.values()) and not a.no_aug
    nk, proj, nn, excl = read_nnkp(a.nnkp)
    wf = [read_wfc(a.save, ik) for ik in range(1, nk + 1)]
    npol = wf[0][3].shape[1]
    if us and npol == 2: sys.exit("ultrasoft/PAW with spinors is not supported")
    keep = [n for n in range(wf[0][3].shape[0]) if n not in excl]

    def becp(ik):
        """<beta_{I,i,m}|psi_nk> for all atoms/projectors: list per atom of (nproj_lm, nbnd)."""
        xk, B, mill, c = wf[ik]
        q = xk + mill @ B; qn = np.linalg.norm(q, axis=1); qh = unit(q)
        out = []
        for name, tau in atoms:
            p = pps[name]
            if not p["us"]: out.append(None); continue
            rows = []
            for (l, rb) in p["betas"]:
                rad = radial_cached(rb, l, p["r"], p["rab"], qn, 1)
                Y = real_ylm(l, qh)
                bq = pref * (1j) ** l * Y * rad * np.exp(1j * (q @ tau))        # (2l+1, npw): conj(beta(q))
                rows.append(bq @ c[:, 0, :].T)                                  # (2l+1, nbnd)
            out.append(np.vstack(rows))
        return out

    def lm_list(p):
        return [(ib, l, m) for ib, (l, _) in enumerate(p["betas"]) for m in range(2 * l + 1)]

    bp = [becp(ik) for ik in range(nk)] if us else None

    if a.amn:
        nbk = len(keep); ref = np.zeros((nbk, len(proj), nk), complex)
        rad_cache = {}
        for ik in range(nk):
            xk, B, mill, c = wf[ik]
            q = xk + mill @ B; qn = np.linalg.norm(q, axis=1)
            G = np.zeros((len(proj), npol, len(qn)), complex)
            for n, p in enumerate(proj):
                c_cart = p["f"] @ A
                ql = np.stack([q @ p["x"], q @ p["y"], q @ p["z"]])
                key = (p["l"], p["r"], p["zona"])
                g = np.zeros(len(qn), complex)
                for (lc, mrc, cf) in components(p["l"], p["mr"]):
                    key = (lc, p["r"], p["zona"])
                    if key not in rad_cache:
                        rad_cache[key] = {}
                    rc = rad_cache[key]
                    uq, inv = np.unique(np.round(qn, 12), return_inverse=True)
                    vals = np.array([rc.setdefault(u, float(reference(p["r"], lc, mp.mpf(u) / p["zona"]))) for u in uq])[inv]
                    g += cf * (-1j) ** lc * p["zona"] ** -1.5 * vals * w90_harmonic(lc, mrc, *ql)
                g *= pref * np.exp(-1j * (q @ c_cart))
                if npol == 1:
                    G[n, 0] = g
                else:
                    if abs(abs(p["sq"][2]) - 1) > 1e-6: sys.exit("spin axis must be +-z")
                    up = (p["spin"] == 1) == (p["sq"][2] > 0)
                    G[n, 0 if up else 1] = g
            amn = np.einsum("bpg,npg->bn", np.conj(c), G)                    # <psi|g>
            if us:
                # <psi|beta_i> q_ij <beta_j|g>
                xk, B, mill, _ = wf[ik]; qh = unit(q)
                for ia, (name, tau) in enumerate(atoms):
                    pp = pps[name]
                    if not pp["us"]: continue
                    bg = []
                    for (l, rb) in pp["betas"]:
                        rad = radial_cached(rb, l, pp["r"], pp["rab"], qn, 1)
                        bq = pref * (1j) ** l * real_ylm(l, qh) * rad * np.exp(1j * (q @ tau))
                        bg.append(bq @ G[:, 0, :].T)
                    bg = np.vstack(bg)                                               # <beta|g>
                    L = lm_list(pp)
                    Q = np.array([[pp["q"][i1, i2] if (l1, m1) == (l2, m2) else 0.0 for (i2, l2, m2) in L]
                                  for (i1, l1, m1) in L])
                    amn += np.conj(bp[ik][ia]).T @ Q @ bg
            ref[:, :, ik] = amn[keep]
        print("independent A_mn: %d bands x %d projections x %d k (npol=%d, ultrasoft/PAW=%s), max|A| = %.3f"
              % (len(keep), len(proj), nk, npol, us, abs(ref).max()))
        for fn in a.amn:
            d = np.loadtxt(fn, skiprows=2)
            A_ = np.zeros_like(ref)
            A_[d[:, 0].astype(int) - 1, d[:, 1].astype(int) - 1, d[:, 2].astype(int) - 1] = d[:, 3] + 1j * d[:, 4]
            dA = abs(A_ - ref)
            print("  %-40s max|dA| = %.1e   per projection: %s" % (fn, dA.max(), " ".join("%.0e" % v for v in dA.max(axis=(0, 2)))))
            print("  %-40s relative to |A| of that projection: max %.1e" % ("", (dA.max(axis=(0, 2)) / abs(ref).max(axis=(0, 2))).max()))

    if a.mmn:
        ref = {}
        for k1, k2, g1, g2, g3 in nn:
            xk1, B, mill1, c1 = wf[k1 - 1]; _, _, mill2, c2 = wf[k2 - 1]
            idx = {tuple(v): i for i, v in enumerate(mill2)}
            G0 = np.array([g1, g2, g3])
            j = np.array([idx.get(tuple(v + G0), -1) for v in mill1]); ok = j >= 0
            M = np.einsum("mpg,npg->mn", np.conj(c1[:, :, ok]), c2[:, :, j[ok]])
            if us:
                xk2 = wf[k2 - 1][0]
                b = xk2 + G0 @ B - xk1; bn = np.linalg.norm(b); bh = unit(b[None, :])
                for ia, (name, tau) in enumerate(atoms):
                    pp = pps[name]
                    if not pp["us"]: continue
                    L = lm_list(pp); nlm = len(L)
                    Qt = np.zeros((nlm, nlm), complex)
                    for a1, (i1, l1, m1) in enumerate(L):
                        for a2, (i2, l2, m2) in enumerate(L):
                            s = 0
                            for LL in range(abs(l1 - l2), l1 + l2 + 1, 2):
                                if (i1, i2, LL) not in pp["qfuncl"]: continue
                                gnt = gaunt(l1, l2, LL)[m1, m2]
                                if not np.any(abs(gnt) > 1e-12): continue
                                rad = hankel(pp["qfuncl"][(i1, i2, LL)], LL, pp["r"], pp["rab"], [bn], 0)[0]
                                s += 4 * np.pi * (-1j) ** LL * np.dot(gnt, real_ylm(LL, bh)[:, 0]) * rad
                            Qt[a1, a2] = s
                    M += np.exp(-1j * (b @ tau)) * (np.conj(bp[k1 - 1][ia]).T @ Qt @ bp[k2 - 1][ia])
            ref[(k1, k2, g1, g2, g3)] = M[np.ix_(keep, keep)]
        nbk = len(keep)
        print("independent M_mn: %d bands, %d k, %d b-vectors (npol=%d, ultrasoft/PAW=%s)" % (nbk, nk, len(nn) // nk, npol, us))
        for fn in a.mmn:
            L_ = open(fn).read().split("\n")[2:]; worst = 0.0; i = 0
            while i < len(L_) and L_[i].strip():
                key = tuple(map(int, L_[i].split())); i += 1
                v = np.array([list(map(float, L_[i + t].split())) for t in range(nbk * nbk)]); i += nbk * nbk
                Mf = (v[:, 0] + 1j * v[:, 1]).reshape(nbk, nbk).T
                worst = max(worst, abs(Mf - ref[key]).max())
            print("  %-40s max|dM| = %.1e" % (fn, worst))

if __name__ == "__main__":
    main()
