import argparse
from .report import build


def main(argv=None):
    ap = argparse.ArgumentParser(prog="w90viz", description="Wannier90 quality report (HTML)")
    ap.add_argument("dir", help="directory with seedname.wout and other outputs")
    ap.add_argument("seed")
    ap.add_argument("--dft-xml", help="QE data-file-schema.xml of a 'bands' run along a k-path, for off-mesh band comparison")
    ap.add_argument("-o", "--out")
    ap.add_argument("--band-tol", type=float, default=0.01, help="eV, pass threshold for band error")
    ap.add_argument("--cdn", action="store_true", help="load plotly.js from CDN instead of inlining it")
    a = ap.parse_args(argv)
    out, cards = build(a.dir, a.seed, a.dft_xml, a.out, a.band_tol, inline_js=not a.cdn)
    for t, s, m in cards:
        print(f"[{s:4}] {t}: {m}")
    print("report:", out)


if __name__ == "__main__":
    main()
