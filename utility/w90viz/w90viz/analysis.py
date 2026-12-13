"""Physics checks: Wannier interpolation, band error, symmetry of centres, hopping decay."""
from __future__ import annotations
import numpy as np


class TB:
    """Tight-binding model from seedname_hr.dat (+ optional wsvec)."""

    def __init__(self, hr, wsvec=None):
        self.hr = hr
        nw = hr.num_wann
        # expand into list of (R_eff, m, n, value/(deg*nT))
        terms_R, terms_mn, terms_v = [], [], []
        for iR, R in enumerate(hr.R):
            Hd = hr.H[iR] / hr.degen[iR]
            if wsvec is None:
                terms_R.append(np.repeat(R[None], nw * nw, 0))
                mm, nn = np.meshgrid(range(nw), range(nw), indexing="ij")
                terms_mn.append(np.stack([mm.ravel(), nn.ravel()], 1))
                terms_v.append(Hd.ravel())
            else:
                for m in range(nw):
                    for n in range(nw):
                        Ts = wsvec.get((R[0], R[1], R[2], m, n), [(0, 0, 0)])
                        for T in Ts:
                            terms_R.append((R + np.array(T))[None])
                            terms_mn.append(np.array([[m, n]]))
                            terms_v.append(np.array([Hd[m, n] / len(Ts)]))
        self.R = np.concatenate(terms_R)
        self.mn = np.concatenate(terms_mn)
        self.v = np.concatenate(terms_v)
        self.nw = nw

    def hk(self, kfrac):
        kfrac = np.atleast_2d(kfrac)
        ph = np.exp(2j * np.pi * (kfrac @ self.R.T))  # (nk, nterms)
        H = np.zeros((len(kfrac), self.nw, self.nw), complex)
        idx = self.mn[:, 0] * self.nw + self.mn[:, 1]
        for ik in range(len(kfrac)):
            H[ik].ravel()[:] = np.bincount(idx, weights=(ph[ik] * self.v).real, minlength=self.nw ** 2) \
                + 1j * np.bincount(idx, weights=(ph[ik] * self.v).imag, minlength=self.nw ** 2)
        return 0.5 * (H + H.conj().transpose(0, 2, 1))

    def bands(self, kfrac):
        return np.linalg.eigvalsh(self.hk(kfrac))


def band_error(e_dft, e_w, emin=None, emax=None):
    """For each DFT state inside [emin, emax] find closest Wannier eigenvalue; return per-k max error (eV)."""
    err = np.full(len(e_dft), np.nan)
    for ik in range(len(e_dft)):
        sel = e_dft[ik]
        if emin is not None: sel = sel[sel >= emin]
        if emax is not None: sel = sel[sel <= emax]
        if len(sel) == 0:
            continue
        d = np.abs(sel[:, None] - e_w[ik][None, :]).min(1)
        err[ik] = d.max()
    return err


def symmetry_check(wout, symprec=1e-3, tol=0.02, spread_tol=0.02):
    """Check that the set of WF centres (and spreads) is invariant under the crystal space group."""
    import spglib
    lat = wout.lattice
    frac_at = wout.cart @ np.linalg.inv(lat)
    _, numbers = np.unique(wout.species, return_inverse=True)
    ds = spglib.get_symmetry_dataset((lat, frac_at, numbers), symprec=symprec)
    rots, trans = ds.rotations, ds.translations
    fc = wout.frac_centres
    sp = wout.spreads
    nw = len(fc)
    nop = len(rots)
    perm = -np.ones((nop, nw), int)
    dist = np.zeros((nop, nw))
    for io, (Rm, t) in enumerate(zip(rots, trans)):
        new = fc @ Rm.T + t
        for i in range(nw):
            d = new[i][None, :] - fc
            d -= np.round(d)
            dc = np.linalg.norm(d @ lat, axis=1)
            j = int(np.argmin(dc))
            perm[io, i] = j
            dist[io, i] = dc[j]
    ok_pos = dist <= tol
    ok_spread = np.abs(sp[perm] - sp[None, :]) <= spread_tol
    # orbits
    orbit = -np.ones(nw, int); norb = 0
    for i in range(nw):
        if orbit[i] >= 0: continue
        members = set(perm[:, i][ok_pos[:, i]]) | {i}
        for j in members: orbit[j] = norb
        norb += 1
    # nearest atom per centre
    near = []
    for i in range(nw):
        d = fc[i][None] - frac_at
        d -= np.round(d)
        dc = np.linalg.norm(d @ lat, axis=1)
        j = int(np.argmin(dc))
        near.append((wout.species[j] + str(j + 1), float(dc[j])))
    return dict(spacegroup=f"{ds.international} (#{ds.number})", nop=nop, max_dev=float(dist.max()),
                n_bad_pos=int((~ok_pos).sum()), n_bad_spread=int((ok_pos & ~ok_spread).sum()),
                frac_ok=float((ok_pos & ok_spread).mean()), dist=dist, perm=perm, orbit=orbit, nearest=near,
                rotations=rots, translations=trans)


def hopping_decay(hr, lattice, centres=None):
    """Return |R| (Angstrom), max |H_mn(R)| (eV) per R, and per-element distance/magnitude."""
    Rc = hr.R @ lattice
    nr = np.linalg.norm(Rc, axis=1)
    Habs = np.abs(hr.H)
    maxH = Habs.max(axis=(1, 2))
    out = dict(Rnorm=nr, maxH=maxH)
    if centres is not None:
        d = Rc[:, None, None, :] + centres[None, None, :, :] - centres[None, :, None, :]
        out["dist"] = np.linalg.norm(d, axis=-1).ravel()
        out["absH"] = Habs.ravel()
    # exponential fit to envelope (exclude R=0)
    m = (nr > 1e-6) & (maxH > 1e-8)
    if m.sum() >= 3:
        slope, icpt = np.polyfit(nr[m], np.log(maxH[m]), 1)
        out["decay_length"] = -1.0 / slope if slope < 0 else np.inf
    far = nr >= 0.8 * nr.max()
    out["ratio_far"] = float(maxH[far].max() / maxH.max())
    return out


def kpath_frac(segs, npts=200, recip=None):
    """Build a k path in fractional coords from win kpoint_path segments; returns kfrac, x, ticks."""
    lens = []
    for a, ka, b, kb in segs:
        d = (kb - ka) @ recip if recip is not None else (kb - ka)
        lens.append(np.linalg.norm(d))
    total = sum(lens)
    ks, xs, ticks = [], [], []
    x0 = 0.0
    for (a, ka, b, kb), L in zip(segs, lens):
        n = max(2, int(round(npts * L / total)))
        t = np.linspace(0, 1, n)
        ks.append(ka[None] + t[:, None] * (kb - ka)[None])
        xs.append(x0 + t * L)
        ticks.append((x0, a))
        x0 += L
    ticks.append((x0, segs[-1][2]))
    return np.concatenate(ks), np.concatenate(xs), ticks


def kdist(kfrac, recip):
    kc = kfrac @ recip
    d = np.linalg.norm(np.diff(kc, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(d)])


def resample_cartesian(xsf, n=40):
    """Resample a (possibly non-orthogonal) XSF grid onto an axis-aligned Cartesian grid (trilinear, periodic-free).
    Points outside the data parallelepiped get 0. Returns X, Y, Z, V arrays of shape (n,n,n)."""
    data = xsf.data
    n1, n2, n3 = data.shape
    span = xsf.span
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ span + xsf.origin
    lo, hi = corners.min(0), corners.max(0)
    ax = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3) - xsf.origin
    f = pts @ np.linalg.inv(span)  # fractional within data box
    u = f * (np.array([n1, n2, n3]) - 1)
    inside = np.all((u >= 0) & (u <= np.array([n1, n2, n3]) - 1), axis=1)
    u = np.clip(u, 0, np.array([n1, n2, n3]) - 1 - 1e-9)
    i0 = np.floor(u).astype(int)
    t = u - i0
    i1 = np.minimum(i0 + 1, np.array([n1, n2, n3]) - 1)
    V = np.zeros(len(u))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                ia = i1[:, 0] if a else i0[:, 0]
                ib = i1[:, 1] if b else i0[:, 1]
                ic = i1[:, 2] if c else i0[:, 2]
                w = (t[:, 0] if a else 1 - t[:, 0]) * (t[:, 1] if b else 1 - t[:, 1]) * (t[:, 2] if c else 1 - t[:, 2])
                V += w * data[ia, ib, ic]
    V[~inside] = 0.0
    return X, Y, Z, V.reshape(n, n, n)
