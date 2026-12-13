#!/usr/bin/env python3
"""Check pw2wannier90's guiding-function radial integrals against analytic results.

The routines that pw2wannier90 really uses (radialpart and, if present,
interp_radial_tab) are cut out of QE_SRC/PP/src/pw2wannier90.f90, compiled with
QE's own sph_bes/simpson (upflib) and evaluated for the hydrogenic radial
functions r = 1, 2, 3 (Wannier90 convention), l = 0..3 and several alpha.
Reference: the radial transform
    F_l(q) = 4 pi / sqrt(Omega) * int_0^inf j_l(q r) R_r(r) r^2 dr,
in closed form for l <= 2 (derived with sympy) and by adaptive quadrature (error < 1e-12) for l = 3.
Values are scaled with alpha: F(q; alpha) = alpha^(-3/2) F(q/alpha; 1).

Usage: check_radial.py QE_SRC QE_BUILD [--tol 1e-6]
Exit status 1 if the largest error, relative to max_q |F| of that (alpha, r, l), exceeds tol.
"""
import argparse, re, warnings, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import mpmath as mp

mp.mp.dps = 30
warnings.filterwarnings("ignore")
S2, S3 = mp.sqrt(2), mp.sqrt(3)

def closed(n, l, q):
    q = mp.mpf(q)
    if q == 0:
        q = mp.mpf("1e-30") if l else q
    at = mp.atan
    if (n, l) == (1, 0): return 4 / (q**2 + 1)**2
    if (n, l) == (1, 1): return 4 * q / (q**2 + 1)**2
    if (n, l) == (1, 2): return (6*q**4*at(q) - 10*q**3 + 12*q**2*at(q) - 6*q + 6*at(q)) / (q**7 + 2*q**5 + q**3)
    if (n, l) == (2, 0): return S2 * (64*q**2 - 16) / (4*q**2 + 1)**3
    if (n, l) == (2, 1): return 16*S2*q*(4*q**2 - 3) / (64*q**6 + 48*q**4 + 12*q**2 + 1)
    if (n, l) == (2, 2):
        return S2*(192*q**6*at(2*q) - 416*q**5 + 144*q**4*at(2*q) - 64*q**3 + 36*q**2*at(2*q) - 6*q + 3*at(2*q)) \
            / (2*q**3*(64*q**6 + 48*q**4 + 12*q**2 + 1))
    D3 = 6561*q**8 + 2916*q**6 + 486*q**4 + 36*q**2 + 1
    if (n, l) == (3, 0): return S3 * (2916*q**4 - 1080*q**2 + 36) / D3
    if (n, l) == (3, 1): return 12*S3*q*(243*q**4 - 234*q**2 + 19) / D3
    if (n, l) == (3, 2):
        return 2*S3*(6561*q**8*at(3*q) - 15309*q**7 + 2916*q**6*at(3*q) + 243*q**5 + 486*q**4*at(3*q)
                     - 99*q**3 + 36*q**2*at(3*q) - 3*q + at(3*q)) / (3*q**3*D3)
    return None

def radial_fn(n, r):
    if n == 1: return 2 * mp.exp(-r)
    if n == 2: return (2 - r) * mp.exp(-r / 2) / mp.sqrt(8)
    return mp.sqrt(mp.mpf(4) / 27) * (1 - mp.mpf(2) / 3 * r + 2 * r**2 / 27) * mp.exp(-r / 3)

_cache = {}
def reference(n, l, q):
    """int_0^inf j_l(q r) R_n(r) r^2 dr for alpha = 1 (closed form for l <= 2, quadrature for l = 3)."""
    key = (n, l, float(q))
    if key in _cache:
        return _cache[key]
    c = closed(n, l, q)
    if c is None:
        from scipy.integrate import quad
        from scipy.special import spherical_jn
        qf = float(q)
        Rn = {1: lambda r: 2*np.exp(-r), 2: lambda r: (2 - r)*np.exp(-r/2)/np.sqrt(8),
              3: lambda r: np.sqrt(4/27)*(1 - 2*r/3 + 2*r*r/27)*np.exp(-r/3)}[n]
        c = 0.0
        if qf > 0:
            edges = np.linspace(0, 80*n, 161)
            c = sum(quad(lambda r: spherical_jn(l, qf*r)*Rn(r)*r*r, a0, b0, epsabs=1e-15, epsrel=1e-13, limit=200)[0]
                    for a0, b0 in zip(edges[:-1], edges[1:]))
        c = mp.mpf(c)
    _cache[key] = c
    return c

DRIVER = r"""
module kinds
  integer, parameter :: DP = selected_real_kind(14, 200)
end module kinds
module constants
  use kinds
  real(DP), parameter :: pi = 3.14159265358979323846_DP, fpi = 4.0_DP * pi, tpi = 2.0_DP * pi
end module constants
module cell_base
  use kinds
  real(DP) :: omega = 1.0_DP
end module cell_base
subroutine errore(a, b, i)
  character(len=*) :: a, b
  integer :: i
  if (i /= 0) stop 'errore'
end subroutine errore
subroutine mpi_abort(c, e, i)
  integer :: c, e, i
  stop 'mpi_abort'
end subroutine mpi_abort
program check
  use kinds
  implicit none
  integer :: n, l, ia, nq, iq, nqt
  real(DP) :: alpha(3) = (/ 0.5_DP, 1.0_DP, 2.0_DP /), dq
  real(DP), allocatable :: q(:), rad(:,:), tab(:,:), qt(:), f(:)
  nq = 121
  allocate (q(nq), rad(nq, 0:3))
  do ia = 1, 3
    do n = 1, 3
      do iq = 1, nq
        q(iq) = 12.0_DP * (iq - 1) / (nq - 1) + 0.0137_DP * mod(iq, 7)
      end do
      call radialpart(nq, q, alpha(ia), n, 3, rad)
      do l = 0, 3
        do iq = 1, nq
          write (*, '(a,3i3,2es26.16)') 'D', ia, n, l, q(iq), rad(iq, l)
        end do
      end do
@INTERP@
    end do
  end do
end program check
"""

INTERP = r"""
      ! table on the q grid used by pw2wannier90 (dq = 0.01 alpha / r), read off-grid
      dq = 0.01_DP * alpha(ia) / n
      nqt = int(12.5_DP / dq) + 5
      allocate (qt(nqt), tab(nqt, 0:3), f(nq))
      do iq = 1, nqt
        qt(iq) = dq * (iq - 1)
      end do
      call radialpart(nqt, qt, alpha(ia), n, 3, tab)
      do l = 0, 3
        call interp_radial_tab(nqt, tab(:, l), dq, nq, q, f)
        do iq = 1, nq
          write (*, '(a,3i3,2es26.16)') 'I', ia, n, l, q(iq), f(iq)
        end do
      end do
      deallocate (qt, tab, f)
"""

def extract(src, name):
    m = re.search(r"(?ims)^\s*SUBROUTINE\s+%s\b.*?^\s*END\s+SUBROUTINE\s+%s\b" % (name, name), src)
    return m.group(0) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qe_src"); ap.add_argument("qe_build"); ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    src = (Path(a.qe_src) / "PP/src/pw2wannier90.f90").read_text()
    rp, it = extract(src, "radialpart"), extract(src, "interp_radial_tab")
    if rp is None:
        sys.exit("radialpart not found")
    drv = DRIVER.replace("@INTERP@", INTERP if it else "")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "check.f90").write_text(drv.split("program check")[0] + "\n" + rp + "\n" + (it or "") + "\nprogram check" + drv.split("program check", 1)[1])
        upf = Path(a.qe_src) / "upflib"
        moddir = next(Path(a.qe_build).rglob("upf_kinds.mod")).parent
        cmd = ["gfortran", "-O2", "-ffree-line-length-none", "-I", str(moddir), str(td / "check.f90"),
               "-o", str(td / "check"),
               str(next(Path(a.qe_build).rglob("libqe_upflib.a")))]
        r = subprocess.run(cmd, cwd=td, capture_output=True, text=True)
        if r.returncode:
            sys.exit("compile failed:\n" + r.stderr[-3000:])
        out = subprocess.run([str(td / "check")], check=True, capture_output=True, text=True).stdout
    alpha = [0.5, 1.0, 2.0]
    rows = []
    for line in out.splitlines():
        kind, ia, n, l, q, v = line[0], *map(int, line[1:10].split()), *map(float, line[10:].split())
        al = alpha[ia - 1]
        ref = float(4 * mp.pi * mp.mpf(al) ** -1.5 * reference(n, l, mp.mpf(q) / al))
        rows.append((kind, ia, n, l, v, ref))
    peak = {}
    for kind, ia, n, l, v, ref in rows:
        peak[(ia, n, l)] = max(peak.get((ia, n, l), 0.0), abs(ref))
    err = {}
    for kind, ia, n, l, v, ref in rows:
        e = abs(v - ref) / peak[(ia, n, l)]
        err[(kind, n, l)] = max(err.get((kind, n, l), 0.0), e)
    worst = 0.0
    print("largest |F_code - F_exact| / max_q |F_exact|, over alpha = 0.5, 1, 2 bohr^-1 and 0 <= q <= 12 bohr^-1")
    print("kind    r  l    error")
    for (kind, n, l), e in sorted(err.items()):
        print(" %s  %d  %d  %9.1e" % ({"D": "direct", "I": "interp"}[kind], n, l, e))
        worst = max(worst, e)
    print("worst %.1e  tol %.0e  %s" % (worst, a.tol, "PASS" if worst <= a.tol else "FAIL"))
    sys.exit(0 if worst <= a.tol else 1)

if __name__ == "__main__":
    main()
