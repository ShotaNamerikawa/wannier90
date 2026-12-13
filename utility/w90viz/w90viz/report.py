"""Build a self-contained HTML report that helps judge Wannier function quality."""
from __future__ import annotations
import html
import json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

from . import parsers as P
from . import analysis as A

PASS, WARN, FAIL, NA = "pass", "warn", "fail", "na"


def _fig_html(fig, first=[True]):
    inc = "cdn" if not _fig_html.inline else (True if first[0] else False)
    first[0] = False
    return pio.to_html(fig, include_plotlyjs=inc, full_html=False, config={"displaylogo": False})


_fig_html.inline = True


def find(d: Path, seed, suffix):
    p = d / f"{seed}{suffix}"
    return p if p.exists() else None


def build(d, seed, dft_xml=None, out=None, band_tol=0.01, inline_js=True, max_xsf=12, iso=0.25):
    d = Path(d)
    _fig_html.inline = inline_js
    wout = P.parse_wout(d / f"{seed}.wout")
    win = find(d, seed, ".win")
    lat = wout.lattice
    recip = 2 * np.pi * np.linalg.inv(lat).T  # rows b_i, 1/Angstrom
    cards, sections = [], []

    # ---------------- spread convergence ----------------
    it = wout.wann_iters
    if it:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Spread Ω (Å²)", "|ΔΩ| per iteration (log)"))
        x = [r["iter"] for r in it]
        for key, name in (("O_TOT", "Ω total"), ("O_D", "Ω_D"), ("O_OD", "Ω_OD")):
            if key in it[0]:
                fig.add_scatter(x=x, y=[r[key] for r in it], name=name, row=1, col=1)
        if "O_TOT" not in it[0]:
            fig.add_scatter(x=x, y=[r["omega"] for r in it], name="Ω total", row=1, col=1)
        fig.add_scatter(x=x[1:], y=[abs(r["delta"]) + 1e-16 for r in it[1:]], name="|ΔΩ|", row=1, col=2)
        fig.update_yaxes(type="log", row=1, col=2)
        if wout.dis_iters:
            fig.add_scatter(x=[a for a, b in wout.dis_iters], y=[b for a, b in wout.dis_iters], name="Ω_I (disentangle)",
                            row=1, col=1, line=dict(dash="dot"))
        fig.update_layout(height=380, margin=dict(t=40, b=30))
        last = abs(it[-1]["delta"]) if len(it) > 1 else np.nan
        tol = wout.conv_tol or 1e-10
        st = PASS if last <= max(tol, 1e-6) else (WARN if last < 1e-3 else FAIL)
        cards.append(("Spread convergence", st, f"Ω = {wout.final_omega.get('Omega_total', it[-1]['omega']):.4f} Å², last |ΔΩ| = {last:.1e}"))
        sections.append(("spread", "Spread convergence", _fig_html(fig),
                         "Ω_I (gauge-invariant) comes from disentanglement, Ω_D+Ω_OD is minimised by wannierisation. "
                         "A flat Ω_total with |ΔΩ| far below the tolerance means the minimisation converged."))

    # ---------------- bands ----------------
    hrp = find(d, seed, "_hr.dat")
    tb = None
    if hrp:
        hr = P.parse_hr(hrp)
        wsp = find(d, seed, "_wsvec.dat")
        ws = P.parse_wsvec(wsp, hr.num_wann) if wsp else None
        tb = A.TB(hr, ws)
    emin = wout.froz_min if wout.froz_min is not None else None
    emax = wout.froz_max
    band_html, band_note = "", ""
    if tb is not None and dft_xml:
        dft = P.parse_qe_xml_bands(dft_xml)
        ew = tb.bands(dft.kfrac)
        x = A.kdist(dft.kfrac, recip)
        err = A.band_error(dft.eig, ew, emin, emax)
        fig = make_subplots(rows=2, cols=1, row_heights=[0.75, 0.25], shared_xaxes=True, vertical_spacing=0.04)
        for ib in range(dft.eig.shape[1]):
            fig.add_scatter(x=x, y=dft.eig[:, ib], mode="lines", line=dict(color="#888", width=1.5),
                            name="DFT", legendgroup="dft", showlegend=ib == 0, row=1, col=1)
        for ib in range(ew.shape[1]):
            fig.add_scatter(x=x, y=ew[:, ib], mode="lines", line=dict(color="#d62728", width=1.5, dash="dash"),
                            name="Wannier", legendgroup="w", showlegend=ib == 0, row=1, col=1)
        if emax is not None:
            fig.add_hrect(y0=emin if emin is not None else float(np.nanmin(dft.eig)), y1=emax, fillcolor="#1f77b4", opacity=0.08,
                          line_width=0, row=1, col=1)
        fig.add_scatter(x=x, y=err * 1000, mode="lines", name="max error in frozen window (meV)", row=2, col=1)
        lo, hi = float(ew.min()) - 1, float(ew.max()) + 1
        fig.update_yaxes(range=[lo, hi], title="E (eV)", row=1, col=1)
        fig.update_yaxes(title="meV", row=2, col=1)
        fig.update_layout(height=600, margin=dict(t=30))
        emaxerr = float(np.nanmax(err)) if np.isfinite(err).any() else np.nan
        st = PASS if emaxerr <= band_tol else (WARN if emaxerr <= 10 * band_tol else FAIL)
        cards.append(("Band agreement (off-mesh)", st, f"max |ΔE| in frozen window = {emaxerr*1000:.1f} meV on {len(x)} DFT k-points"))
        band_html = _fig_html(fig)
        band_note = ("Grey: DFT along the path (not used to build the WFs); red dashed: Wannier interpolation. "
                     "The shaded band is the frozen window; inside it the two should coincide. Error is the distance from each "
                     "DFT state in the window to the nearest Wannier band.")
    elif tb is not None:
        band_note = "No DFT band-path file given (use --dft-xml). Showing interpolation on the win kpoint_path and the on-mesh check only."
        segs = P.parse_win_kpath(win) if win else None
        if segs:
            kf, x, ticks = A.kpath_frac(segs, 300, recip)
            ew = tb.bands(kf)
            fig = go.Figure()
            for ib in range(ew.shape[1]):
                fig.add_scatter(x=x, y=ew[:, ib], mode="lines", line=dict(color="#d62728"), showlegend=False)
            fig.update_xaxes(tickvals=[t for t, _ in ticks], ticktext=[l for _, l in ticks])
            fig.update_layout(height=420, yaxis_title="E (eV)")
            band_html = _fig_html(fig)
    # on-mesh consistency
    eigp = find(d, seed, ".eig")
    kpts = P.parse_win_kpoints(win) if win else None
    if tb is not None and eigp and kpts is not None:
        e = P.parse_eig(eigp)
        if len(e) == len(kpts):
            ew = tb.bands(kpts)
            err = A.band_error(e, ew, emin, emax)
            m = float(np.nanmax(err)) if np.isfinite(err).any() else np.nan
            cards.append(("Band agreement (mesh)", PASS if m < 1e-3 else WARN, f"max |ΔE| = {m*1000:.2f} meV on {len(kpts)} mesh k-points (should be ~0)"))
    if band_html or band_note:
        sections.append(("bands", "DFT vs Wannier bands", band_html, band_note))

    # ---------------- centres & symmetry ----------------
    if wout.centres is not None:
        try:
            sym = A.symmetry_check(wout)
        except Exception as ex:  # noqa
            sym = None
            cards.append(("Symmetry of centres", NA, f"spglib failed: {ex}"))
        fig = go.Figure()
        # cell edges
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ lat
        for a in range(8):
            for b in range(a + 1, 8):
                if np.sum(np.abs(np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])[a] -
                                 np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])[b])) == 1:
                    fig.add_scatter3d(x=corners[[a, b], 0], y=corners[[a, b], 1], z=corners[[a, b], 2], mode="lines",
                                      line=dict(color="#aaa"), showlegend=False, hoverinfo="skip")
        for sp in sorted(set(wout.species)):
            idx = [i for i, s in enumerate(wout.species) if s == sp]
            c = wout.cart[idx]
            fig.add_scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="markers+text", text=[f"{sp}{i+1}" for i in idx],
                              marker=dict(size=10, opacity=0.5, color="#555"), name=f"atoms {sp}")
        orb = sym["orbit"] if sym else np.zeros(len(wout.centres), int)
        cc = wout.centres
        fig.add_scatter3d(x=cc[:, 0], y=cc[:, 1], z=cc[:, 2], mode="markers+text",
                          text=[f"WF{i+1}" for i in range(len(cc))],
                          marker=dict(size=4 + 6 * wout.spreads / wout.spreads.max(), color=orb, colorscale="Turbo", symbol="diamond"),
                          name="WF centres", hovertext=[f"WF{i+1} spread {s:.3f} Å² orbit {o}" for i, (s, o) in enumerate(zip(wout.spreads, orb))])
        fig.update_layout(height=520, scene=dict(aspectmode="data"), margin=dict(t=10, b=10))
        rows = []
        for i in range(len(cc)):
            f = wout.frac_centres[i]
            ok = "" if sym is None else ("✔" if (sym["dist"][:, i] <= 0.02).all() else "✘ %.3f Å" % sym["dist"][:, i].max())
            na, nd = sym["nearest"][i] if sym else ("", 0)
            rows.append(f"<tr><td>{i+1}</td><td>{cc[i,0]:.4f} {cc[i,1]:.4f} {cc[i,2]:.4f}</td><td>{f[0]:.4f} {f[1]:.4f} {f[2]:.4f}</td>"
                        f"<td>{wout.spreads[i]:.4f}</td><td>{na} ({nd:.3f} Å)</td><td>{orb[i]}</td><td>{ok}</td></tr>")
        table = ("<table><tr><th>WF</th><th>centre (Å)</th><th>centre (frac)</th><th>spread (Å²)</th><th>nearest atom</th>"
                 "<th>orbit</th><th>maps onto a centre under all ops</th></tr>" + "".join(rows) + "</table>")
        if sym:
            st = PASS if sym["n_bad_pos"] == 0 and sym["n_bad_spread"] == 0 else (WARN if sym["max_dev"] < 0.1 else FAIL)
            cards.append(("Symmetry of centres", st,
                          f"{sym['spacegroup']}, {sym['nop']} ops; max deviation {sym['max_dev']:.3f} Å; "
                          f"{sym['n_bad_spread']} spread mismatches"))
            note = (f"Space group from the structure in the .wout: {sym['spacegroup']}. For each operation {{R|t}}, every WF centre is mapped "
                    "and the nearest centre is found; a symmetric set of WFs maps onto itself with equal spreads. Colours = symmetry orbits. "
                    "For a full check of the WFs themselves (not only centres), use symWannier's symmetry-adapted construction.")
        else:
            note = ""
        sections.append(("centres", "Wannier centres and symmetry", _fig_html(fig) + table, note))

    # ---------------- hopping decay ----------------
    if tb is not None:
        hd = A.hopping_decay(tb.hr, lat, wout.centres)
        fig = go.Figure()
        if "dist" in hd:
            m = hd["absH"] > 1e-10
            fig.add_scattergl(x=hd["dist"][m], y=hd["absH"][m], mode="markers", marker=dict(size=3, opacity=0.4),
                              name="|H_mn(R)| vs |R+τn−τm|")
        fig.add_scatter(x=hd["Rnorm"], y=hd["maxH"], mode="markers", marker=dict(size=7, symbol="x"), name="max_mn |H(R)| vs |R|")
        fig.update_yaxes(type="log", title="|H| (eV)"); fig.update_xaxes(title="distance (Å)")
        fig.update_layout(height=420)
        r = hd["ratio_far"]
        st = PASS if r < 1e-3 else (WARN if r < 1e-2 else FAIL)
        dl = hd.get("decay_length", np.nan)
        cards.append(("Hopping decay", st, f"decay length ≈ {dl:.2f} Å; |H| at outer 20% of R / max = {r:.1e}"))
        sections.append(("hopping", "Hopping decay", _fig_html(fig),
                         "Well-localised WFs give exponentially decaying hoppings. A plateau at large distance points to too coarse a k-mesh, "
                         "poorly localised WFs, or entangled bands outside the frozen window."))

    # ---------------- WF shapes ----------------
    xsfs = sorted(d.glob(f"{seed}_*.xsf"))[:max_xsf]
    if xsfs:
        figs = []
        for p in xsfs:
            x = P.parse_xsf(p)
            X, Y, Z, data = A.resample_cartesian(x, 44)
            vmax = np.abs(data).max()
            fig = go.Figure()
            fig.add_isosurface(x=np.round(X.ravel(), 3), y=np.round(Y.ravel(), 3), z=np.round(Z.ravel(), 3), value=np.round(data.ravel() / vmax, 3),
                               isomin=-iso, isomax=iso, surface_count=2, colorscale=[[0, "#1f77b4"], [1, "#d62728"]],
                               caps=dict(x_show=False, y_show=False, z_show=False), opacity=0.6, showscale=False)
            # atoms inside the box
            fig.add_scatter3d(x=x.cart[:, 0], y=x.cart[:, 1], z=x.cart[:, 2], mode="markers", marker=dict(size=6, color="#444"),
                              text=x.species, showlegend=False)
            fig.update_layout(height=420, scene=dict(aspectmode="data"), title=p.name, margin=dict(t=30, b=0, l=0, r=0))
            figs.append(_fig_html(fig))
        if wout.im_re_ratio:
            mr = max(r for _, r in wout.im_re_ratio)
            cards.append(("Real-valuedness", PASS if mr < 0.01 else (WARN if mr < 0.1 else FAIL), f"max Im/Re ratio = {mr:.3g}"))
        sections.append(("shapes", "Wannier function shapes", "<div class='grid'>" + "".join(f"<div>{h}</div>" for h in figs) + "</div>",
                         f"Isosurfaces at ±{iso:.0%} of max |w(r)| (red +, blue −). Compare with the intended orbital character."))

    return _render(seed, d, wout, cards, sections, out)


CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#222}
header{background:#1d2b3a;color:#fff;padding:14px 24px} header h1{margin:0;font-size:20px} header p{margin:4px 0 0;opacity:.8;font-size:13px}
main{max-width:1200px;margin:auto;padding:16px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px;margin-bottom:16px}
.card{background:#fff;border-radius:8px;padding:10px 12px;border-left:6px solid #999;box-shadow:0 1px 2px rgba(0,0,0,.08)}
.card.pass{border-color:#2ca02c}.card.warn{border-color:#ff9f1c}.card.fail{border-color:#d62728}
.card b{display:block;font-size:14px}.card span{font-size:12px;color:#555}
section{background:#fff;border-radius:8px;padding:12px 16px;margin-bottom:16px;box-shadow:0 1px 2px rgba(0,0,0,.08)}
section h2{font-size:16px;margin:4px 0 8px} .note{font-size:12.5px;color:#555}
table{border-collapse:collapse;font-size:12px;width:100%} td,th{border-bottom:1px solid #eee;padding:3px 6px;text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:8px}
nav a{color:#cfe3ff;margin-right:12px;font-size:13px}
"""


def _render(seed, d, wout, cards, sections, out):
    badge = {PASS: "OK", WARN: "check", FAIL: "problem", NA: "n/a"}
    ch = "".join(f"<div class='card {s}'><b>{html.escape(t)} — {badge[s]}</b><span>{html.escape(m)}</span></div>" for t, s, m in cards)
    nav = "".join(f"<a href='#{sid}'>{html.escape(t)}</a>" for sid, t, _, _ in sections)
    sh = "".join(f"<section id='{sid}'><h2>{html.escape(t)}</h2><p class='note'>{html.escape(n)}</p>{body}</section>"
                 for sid, t, body, n in sections)
    info = f"{wout.num_wann} WFs from {wout.num_bands} bands, k-mesh {'×'.join(map(str, wout.mp_grid))}"
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>w90viz: {html.escape(seed)}</title><style>{CSS}</style></head>"
           f"<body><header><h1>Wannier90 quality report: {html.escape(seed)}</h1><p>{html.escape(str(d))} — {info}</p><nav>{nav}</nav></header>"
           f"<main><div class='cards'>{ch}</div>{sh}</main></body></html>")
    out = Path(out or (Path(d) / f"{seed}_w90viz.html"))
    out.write_text(doc)
    return out, cards
