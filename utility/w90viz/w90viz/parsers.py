"""Parsers for Wannier90 / Quantum ESPRESSO output files used by w90viz."""
from __future__ import annotations
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

BOHR = 0.529177210903  # Angstrom
HARTREE = 27.211386245988  # eV


@dataclass
class Wout:
    lattice: np.ndarray  # (3,3) rows = a1,a2,a3 in Angstrom
    species: list
    cart: np.ndarray  # (nat,3) Angstrom
    num_wann: int = 0
    num_bands: int = 0
    mp_grid: tuple = ()
    dis_iters: list = field(default_factory=list)  # (iter, OmegaI)
    wann_iters: list = field(default_factory=list)  # dict per iter
    centres: np.ndarray | None = None  # final (nw,3) Angstrom
    spreads: np.ndarray | None = None  # final (nw,)
    centres_history: list = field(default_factory=list)
    final_omega: dict = field(default_factory=dict)
    conv_tol: float | None = None
    froz_max: float | None = None
    froz_min: float | None = None
    win_max: float | None = None
    win_min: float | None = None
    im_re_ratio: list = field(default_factory=list)
    timing: dict = field(default_factory=dict)

    @property
    def frac_centres(self):
        return self.centres @ np.linalg.inv(self.lattice)


def _f(s):
    return float(s.replace("D", "E"))


def parse_wout(path) -> Wout:
    txt = Path(path).read_text(errors="replace")
    lines = txt.splitlines()
    lat = []
    unit = BOHR if re.search(r"Lattice Vectors \(Bohr\)", txt) else 1.0
    for i, l in enumerate(lines):
        if "Lattice Vectors (" in l:
            for j in range(1, 4):
                lat.append([_f(x) for x in lines[i + j].split()[1:4]])
            break
    lattice = np.array(lat) * unit
    species, cart = [], []
    for i, l in enumerate(lines):
        if "Site" in l and "Fractional Coordinate" in l:
            j = i + 2
            while not lines[j].strip().startswith("*-"):
                p = lines[j].replace("|", " ").split()
                if len(p) >= 8:
                    species.append(p[0])
                    cart.append([_f(x) for x in p[5:8]])
                j += 1
            break
    w = Wout(lattice=lattice, species=species, cart=np.array(cart).reshape(-1, 3) * unit)
    m = re.search(r"Number of Wannier Functions\s*:\s*(\d+)", txt)
    if m: w.num_wann = int(m.group(1))
    m = re.search(r"Number of input Bloch states\s*:\s*(\d+)", txt) or re.search(r"Number of bands\s*:\s*(\d+)", txt)
    if m: w.num_bands = int(m.group(1))
    m = re.search(r"Grid size\s*=\s*(\d+)\s*x\s*(\d+)\s*x\s*(\d+)", txt)
    if m: w.mp_grid = tuple(int(x) for x in m.groups())
    ms = re.findall(r"Convergence toler[ae]nce\s*:\s*([-\dEe.+]+)", txt)
    if ms: w.conv_tol = _f(ms[-1])
    for key, attr in (("Outer: Minimum", None),):
        pass
    m = re.search(r"Outer:\s*([-\d.]+)\s+(?:to\s+)?([-\d.]+)\s*\(eV\)", txt)
    if m: w.win_min, w.win_max = _f(m.group(1)), _f(m.group(2))
    m = re.search(r"Inner:\s*([-\d.]+)\s+(?:to\s+)?([-\d.]+)\s*\(eV\)", txt)
    if m: w.froz_min, w.froz_max = _f(m.group(1)), _f(m.group(2))
    # disentanglement iterations
    for m in re.finditer(r"^\s*(\d+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+<-- DIS", txt, re.M):
        w.dis_iters.append((int(m.group(1)), _f(m.group(3)) * unit ** 2))
    # wannierise iterations
    conv = {int(m.group(1)): (_f(m.group(2)) * unit ** 2, _f(m.group(4)) * unit ** 2, _f(m.group(3)))
            for m in re.finditer(r"^\s*(\d+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+[-\d.Ee+]+\s+<-- CONV", txt, re.M)}
    sprd = [(_f(a) * unit ** 2, _f(b) * unit ** 2, _f(c) * unit ** 2) for a, b, c in re.findall(r"O_D=\s*([-\d.Ee+]+)\s*O_OD=\s*([-\d.Ee+]+)\s*O_TOT=\s*([-\d.Ee+]+)\s*<-- SPRD", txt)]
    its = sorted(conv)
    for n, it in enumerate(its):
        d = {"iter": it, "delta": conv[it][0], "omega": conv[it][1], "rms_grad": conv[it][2]}
        if n < len(sprd):
            d.update(O_D=sprd[n][0], O_OD=sprd[n][1], O_TOT=sprd[n][2])
        w.wann_iters.append(d)
    # centre blocks
    cre = re.compile(r"WF centre and spread\s+(\d+)\s+\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s+([-\d.]+)")
    blocks, cur = [], []
    for l in lines:
        m = cre.search(l)
        if m:
            cur.append([_f(m.group(k)) for k in (2, 3, 4, 5)])
        elif cur:
            blocks.append(np.array(cur)); cur = []
    if cur: blocks.append(np.array(cur))
    blocks = [b for b in blocks if len(b) == w.num_wann] or blocks
    if blocks:
        w.centres_history = [b[:, :3] for b in blocks]
        w.centres_history = [b * unit for b in w.centres_history]
        w.centres, w.spreads = blocks[-1][:, :3] * unit, blocks[-1][:, 3] * unit ** 2
    fs = txt.rfind("Final State")
    if fs >= 0:
        for k, pat in (("Omega_I", r"Omega I\s*=\s*([-\d.]+)"), ("Omega_D", r"Omega D\s*=\s*([-\d.]+)"),
                       ("Omega_OD", r"Omega OD\s*=\s*([-\d.]+)"), ("Omega_total", r"Omega Total\s*=\s*([-\d.]+)")):
            m = re.search(pat, txt[fs:])
            if m: w.final_omega[k] = _f(m.group(1)) * unit ** 2
    w.im_re_ratio = [(int(a), _f(b)) for a, b in re.findall(r"Wannier Function(?: Num)?:?\s+(\d+)\s*:?\s*Maximum Im/Re Ratio\s*=\s*([-\d.]+)", txt)]
    for m in re.finditer(r"\|\s*([A-Za-z0-9_: \-]+?)\s*:\s*(\d+)\s+([\d.]+)\s*\|", txt):
        w.timing[m.group(1).strip()] = _f(m.group(3))
    return w


@dataclass
class HR:
    num_wann: int
    R: np.ndarray  # (nR,3) int
    degen: np.ndarray  # (nR,)
    H: np.ndarray  # (nR, nw, nw) complex, H[iR, m, n] = <m0|H|nR>


def parse_hr(path) -> HR:
    with open(path) as f:
        f.readline()
        nw = int(f.readline()); nR = int(f.readline())
        deg = []
        while len(deg) < nR:
            deg += [int(x) for x in f.readline().split()]
        data = np.loadtxt(f)
    data = data.reshape(nR, nw * nw, 7)
    R = data[:, 0, :3].astype(int)
    H = np.zeros((nR, nw, nw), complex)
    m = data[:, :, 3].astype(int) - 1
    n = data[:, :, 4].astype(int) - 1
    for iR in range(nR):
        H[iR, m[iR], n[iR]] = data[iR, :, 5] + 1j * data[iR, :, 6]
    return HR(nw, R, np.array(deg), H)


def parse_wsvec(path, nw):
    """Return dict (R tuple, m, n) -> list of T shifts (int arrays)."""
    out = {}
    with open(path) as f:
        f.readline()
        while True:
            l = f.readline()
            if not l.strip():
                break
            p = l.split()
            key = (int(p[0]), int(p[1]), int(p[2]), int(p[3]) - 1, int(p[4]) - 1)
            nT = int(f.readline())
            out[key] = [tuple(int(x) for x in f.readline().split()) for _ in range(nT)]
    return out


def parse_eig(path):
    d = np.loadtxt(path)
    nb, nk = int(d[:, 0].max()), int(d[:, 1].max())
    e = np.zeros((nk, nb))
    e[d[:, 1].astype(int) - 1, d[:, 0].astype(int) - 1] = d[:, 2]
    return e


def parse_win_kpoints(path):
    txt = Path(path).read_text()
    m = re.search(r"(?is)begin\s+kpoints(.*?)end\s+kpoints", txt)
    if not m:
        return None
    return np.array([[float(x) for x in l.split()[:3]] for l in m.group(1).strip().splitlines() if l.strip()])


def parse_win_kpath(path):
    txt = Path(path).read_text()
    m = re.search(r"(?is)begin\s+kpoint_path(.*?)end\s+kpoint_path", txt)
    if not m:
        return None
    segs = []
    for l in m.group(1).strip().splitlines():
        p = l.split()
        if len(p) >= 8:
            segs.append((p[0], np.array([float(x) for x in p[1:4]]), p[4], np.array([float(x) for x in p[5:8]])))
    return segs


def parse_win_value(path, key):
    m = re.search(r"(?im)^\s*%s\s*[=:]\s*(\S+)" % key, Path(path).read_text())
    return m.group(1) if m else None


@dataclass
class XSF:
    origin: np.ndarray
    span: np.ndarray  # (3,3) rows Angstrom
    data: np.ndarray  # (n1,n2,n3)
    species: list
    cart: np.ndarray


def parse_xsf(path) -> XSF:
    lines = Path(path).read_text().splitlines()
    species, cart = [], []
    for i, l in enumerate(lines):
        if l.strip().startswith("PRIMCOORD"):
            nat = int(lines[i + 1].split()[0])
            for j in range(nat):
                p = lines[i + 2 + j].split()
                species.append(p[0]); cart.append([float(x) for x in p[1:4]])
            break
    for i, l in enumerate(lines):
        if l.strip().startswith("BEGIN_DATAGRID_3D") or l.strip().startswith("DATAGRID_3D_"):
            n = [int(x) for x in lines[i + 1].split()]
            org = np.array([float(x) for x in lines[i + 2].split()])
            span = np.array([[float(x) for x in lines[i + 3 + k].split()] for k in range(3)])
            vals = []
            j = i + 6
            need = n[0] * n[1] * n[2]
            while len(vals) < need:
                vals += lines[j].split(); j += 1
            data = np.array(vals[:need], float).reshape(n[2], n[1], n[0]).transpose(2, 1, 0)
            return XSF(org, span, data, species, np.array(cart).reshape(-1, 3))
    raise ValueError("no DATAGRID_3D in %s" % path)


@dataclass
class DFTBands:
    kfrac: np.ndarray  # (nk,3) crystal coords
    eig: np.ndarray  # (nk, nb) eV
    fermi: float | None


def parse_qe_xml_bands(path) -> DFTBands:
    root = ET.parse(path).getroot()
    out = root.find("output")
    bs = out.find("band_structure")
    b = np.array([[float(x) for x in root.find(f"output/basis_set/reciprocal_lattice/{t}").text.split()] for t in ("b1", "b2", "b3")])
    ks, es = [], []
    for kse in bs.findall("ks_energies"):
        ks.append([float(x) for x in kse.find("k_point").text.split()])
        es.append([float(x) * HARTREE for x in kse.find("eigenvalues").text.split()])
    kcart = np.array(ks)  # units 2pi/alat
    kfrac = kcart @ np.linalg.inv(b)
    fe = bs.find("fermi_energy")
    hl = bs.find("highestOccupiedLevel")
    fermi = float(fe.text) * HARTREE if fe is not None else (float(hl.text) * HARTREE if hl is not None else None)
    return DFTBands(kfrac, np.array(es), fermi)
