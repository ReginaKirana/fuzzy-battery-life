"""
app.py  -  Battery Health Checker (GUI Streamlit, tema "Dark EV Dashboard")
Estimasi Remaining Useful Life (RUL) baterai Li-ion dengan Fuzzy TSK
berbasis Fuzzy C-Means + estimasi parameter LSE & PSO.

Jalankan:  streamlit run app.py
(jalankan dulu `python experiment.py` agar folder model/ dan results/ terisi)
"""
import base64
import itertools
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from fuzzy_core import TSK, fcm_predict_membership  # noqa: E402

st.set_page_config(page_title="Battery Health Checker", page_icon="🔋", layout="wide",
                   initial_sidebar_state="expanded")

# =============================================================== DESIGN TOKENS
BG, PANEL = "#060A12", "#0D1524"
INK, INK2, MUTED = "#E6EDF5", "#C7D2E0", "#8A97AB"
GRID, AXIS = "rgba(148,163,184,0.10)", "rgba(148,163,184,0.28)"
NEON, CYAN, AMBER, RED, VIOLET = "#2CF5A8", "#22D3EE", "#FFB547", "#FF4D6D", "#A78BFA"
PHASE_COLORS = [NEON, AMBER, RED]          # Sehat, Menurun, Kritis
MONO = "JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

_axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=AXIS, tickcolor=AXIS, title_font=dict(color=MUTED),
             automargin=True)
_scene_axis = dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, zerolinecolor=GRID,
                   showbackground=False, color=INK2, title_font=dict(color=MUTED))
pio.templates["ev"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color=INK2, size=12),
    colorway=[CYAN, NEON, AMBER, RED, VIOLET],
    xaxis=_axis, yaxis=_axis,
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK2)),
    hoverlabel=dict(bgcolor=PANEL, bordercolor=CYAN, font=dict(color=INK, family="Inter, sans-serif")),
    scene=dict(xaxis=_scene_axis, yaxis=_scene_axis, zaxis=_scene_axis),
    title=dict(font=dict(family="Space Grotesk, sans-serif", color=INK, size=15)),
    annotationdefaults=dict(font=dict(color=INK2)),
))
pio.templates.default = "ev"
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def chart(fig):
    st.plotly_chart(fig, theme=None, width="stretch", config=PLOT_CFG)


_card_ids = itertools.count()


def card():
    """Container berbingkai dengan class CSS unik (st-key-card_N) -> diberi gaya kartu kaca."""
    return st.container(border=True, key=f"card_{next(_card_ids)}")


def svg_img(svg, style=""):
    """st.html membuang tag <svg>; SVG dikirim sebagai gambar data-URI (animasi CSS di dalamnya tetap jalan)."""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img alt="" src="data:image/svg+xml;base64,{b64}" style="{style}"/>'


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, .stApp, [data-testid="stSidebar"] { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 520px at 8% -8%, rgba(34,211,238,0.13), transparent 60%),
    radial-gradient(900px 480px at 100% -5%, rgba(44,245,168,0.10), transparent 60%),
    radial-gradient(700px 500px at 50% 120%, rgba(167,139,250,0.06), transparent 60%),
    #060A12;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer { display: none !important; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1420px; }
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(13,21,36,0.96), rgba(6,10,18,0.98));
  border-right: 1px solid rgba(34,211,238,0.14);
}
section[data-testid="stSidebar"] label p { font-size: 0.82rem; color: #8A97AB; }

/* ---------- glass cards ---------- */
.glass, div[class*="st-key-card_"] {
  background: linear-gradient(160deg, rgba(255,255,255,0.055), rgba(255,255,255,0.012)) !important;
  border: 1px solid rgba(148,163,184,0.16) !important;
  border-radius: 18px !important;
  box-shadow: 0 12px 32px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.05);
  backdrop-filter: blur(14px);
}
.glass { padding: 16px 18px; height: 100%; box-sizing: border-box; }
.kicker { font-size: 10.5px; letter-spacing: .18em; text-transform: uppercase; color: #8A97AB; font-weight: 600; }
.big { font-family: 'JetBrains Mono', monospace; font-size: 38px; font-weight: 700; color: #E6EDF5; line-height: 1.15; }
.unit { font-family: 'Inter', sans-serif; font-size: 13px; color: #8A97AB; margin-left: 4px; font-weight: 500; }
.sub { font-size: 12.5px; color: #8A97AB; margin-top: 4px; }
.sub b { color: #C7D2E0; font-weight: 600; }
.kgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.chip { display: inline-flex; align-items: center; gap: 7px; padding: 5px 12px; border-radius: 999px; font-size: 12px;
        border: 1px solid rgba(34,211,238,.30); color: #BDEFFA; background: rgba(34,211,238,.07); margin: 0 6px 6px 0; }
.chip.g { border-color: rgba(44,245,168,.35); color: #C6FBE6; background: rgba(44,245,168,.07); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #2CF5A8; box-shadow: 0 0 10px #2CF5A8;
       animation: pulse 1.8s ease-in-out infinite; }
@keyframes pulse { 0%,100% { opacity: 1 } 50% { opacity: .35 } }
.hero h1 { font-size: 2.35rem; margin: 4px 0 6px 0; line-height: 1.1;
           background: linear-gradient(90deg, #E6EDF5 30%, #22D3EE 75%, #2CF5A8); -webkit-background-clip: text;
           background-clip: text; color: transparent; }
.hero p { color: #8A97AB; margin: 0 0 10px 0; font-size: 0.95rem; }
.mrow { display: flex; align-items: center; gap: 8px; font-size: 12px; color: #C7D2E0; margin-top: 7px; }
.mrow span:first-child { width: 64px; }
.mtrack { flex: 1; height: 6px; border-radius: 99px; background: rgba(148,163,184,.14); overflow: hidden; }
.mfill { height: 100%; border-radius: 99px; animation: grow 1.1s ease-out; transform-origin: left; }
@keyframes grow { from { transform: scaleX(0) } }
.mval { width: 38px; text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #8A97AB; }
.decision { display: flex; gap: 14px; align-items: center; }
.decision .lbl { font-family: 'Space Grotesk', sans-serif; font-size: 19px; font-weight: 700; letter-spacing: .02em; white-space: nowrap; }
.note { border-radius: 14px; padding: 12px 16px; border: 1px solid rgba(44,245,168,.35);
        background: rgba(44,245,168,.07); color: #C6FBE6; font-size: 14px; }
.warn { border-radius: 14px; padding: 10px 16px; border: 1px solid rgba(255,181,71,.4);
        background: rgba(255,181,71,.08); color: #FFE2B0; font-size: 13.5px; margin-bottom: 10px; }
.brand { display: flex; align-items: center; gap: 12px; padding: 4px 2px 14px 2px;
         border-bottom: 1px solid rgba(148,163,184,.12); margin-bottom: 8px; }
.brand .t1 { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 17px; color: #E6EDF5; line-height: 1.1; }
.brand .t2 { font-size: 11px; color: #8A97AB; letter-spacing: .08em; }
.meas { display: grid; grid-template-columns: auto 1fr; gap: 6px 12px; font-size: 12.5px; }
.meas div:nth-child(odd) { color: #8A97AB; }
.meas div:nth-child(even) { font-family: 'JetBrains Mono', monospace; color: #E6EDF5; text-align: right; }
.sidehead { font-size: 10.5px; letter-spacing: .18em; text-transform: uppercase; color: #22D3EE;
            font-weight: 700; margin: 14px 0 2px 0; }

/* ---------- tabs as pills ---------- */
[data-testid="stTabs"] [role="tablist"] { gap: 6px; background: rgba(13,21,36,.72); padding: 6px; border-radius: 999px;
  border: 1px solid rgba(148,163,184,.14); width: fit-content; max-width: 100%; overflow-x: auto; box-shadow: none; }
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after { display: none !important; }
[data-testid="stTab"] { height: 38px; border-radius: 999px !important; padding: 0 18px !important; color: #8A97AB;
  background: transparent; border: none !important; box-shadow: none; transition: all .2s ease; white-space: nowrap; }
[data-testid="stTab"]::after, [data-testid="stTab"]::before { display: none !important; }
[data-testid="stTab"]:hover { color: #E6EDF5; background: rgba(148,163,184,.08); }
[data-testid="stTab"][aria-selected="true"] { color: #E6EDF5 !important;
  background: linear-gradient(90deg, rgba(34,211,238,.22), rgba(44,245,168,.22)) !important;
  box-shadow: inset 0 0 0 1px rgba(44,245,168,.5), 0 0 22px rgba(44,245,168,.18) !important; }
[data-testid="stTab"] p { font-weight: 600; font-size: 13.5px; }
[data-testid="stTabPanel"] { padding-top: 14px; }
div[class*="st-key-card_"] h4 { font-size: 1.02rem !important; font-weight: 600; color: #E6EDF5; padding: 2px 0 6px 0 !important; }
[data-testid="stHeaderActionElements"], .stMarkdown a[href^="#"] { display: none !important; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(148,163,184,.14); }
[data-testid="stCaptionContainer"] { color: #8A97AB; }
</style>
"""
st.html(CSS)


# =============================================================== DATA & MODEL
@st.cache_resource
def load():
    with open(os.path.join(BASE, "model", "model.json")) as fh:
        mj = json.load(fh)
    test = pd.read_csv(os.path.join(BASE, "model", "test_samples.csv"))
    scat = pd.read_csv(os.path.join(BASE, "model", "train_scatter.csv"))
    models = {k: TSK(np.array(v["C"]), np.array(v["S"]), v["order"], np.array(v["P"]))
              for k, v in mj["models"].items()}
    pf = None
    for p in (os.path.join(BASE, "model", "cv_per_fold.csv"), os.path.join(BASE, "results", "cv_per_fold.csv")):
        if os.path.exists(p):
            pf = pd.read_csv(p)
            break
    return mj, test, scat, models, pf


mj, test_df, scatter_df, MODELS, per_fold = load()
FEATS, SHORTS, PHASES = mj["features"], mj["short"], mj["phase_names"]
x_lo, x_hi = np.array(mj["x_lo"]), np.array(mj["x_hi"])
y_lo, y_hi = mj["y_lo"], mj["y_hi"]
V = np.array(mj["fcm_V"])
CV = pd.DataFrame(mj["cv_summary"])


def norm_x(x):
    return (np.asarray(x, float) - x_lo) / (x_hi - x_lo)


def denorm_y(v):
    return np.asarray(v) * (y_hi - y_lo) + y_lo


def decision(rul):
    if rul >= 600:
        return "⚡", "LAYAK PAKAI", "Kondisi prima untuk aplikasi utama (kendaraan listrik).", NEON
    if rul >= 200:
        return "♻", "SECOND-LIFE", "Pindahkan ke penyimpanan energi stasioner (mis. baterai PLTS atap).", AMBER
    return "⛔", "DAUR ULANG", "Mendekati akhir umur. Ganti sel dan kirim ke daur ulang.", RED


# =============================================================== SVG WIDGETS
def gauge_svg(value, vmax, color, actual=None):
    """Gauge melingkar 270° ala panel EV, dengan zona keputusan dan animasi sapuan."""
    cx, cy, r = 160, 158, 118
    L = r * 1.5 * math.pi

    def pt(frac, rad=r):
        a = math.radians(135 + 270 * frac)
        return cx + rad * math.cos(a), cy + rad * math.sin(a)

    def arc(f1, f2, rad):
        (x1, y1), (x2, y2) = pt(f1, rad), pt(f2, rad)
        large = 1 if (f2 - f1) * 270 > 180 else 0
        return f"M {x1:.1f} {y1:.1f} A {rad} {rad} 0 {large} 1 {x2:.1f} {y2:.1f}"

    f = float(np.clip(value / vmax, 0, 1))
    ticks = []
    for i in range(41):
        fr = i / 40
        major = i % 5 == 0
        (x1, y1), (x2, y2) = pt(fr, r - 20), pt(fr, r - (30 if major else 25))
        ticks.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                     f'stroke="{"#5B6B82" if major else "#2B3648"}" stroke-width="{2 if major else 1.2}"/>')
    labels = []
    for v in (0, 250, 500, 750, 1000):
        lx, ly = pt(v / vmax, r - 40)
        labels.append(f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle" font-size="10.5" '
                      f'fill="#6B7A90" font-family="{MONO}">{v}</text>')
    zones = "".join(
        f'<path d="{arc(a / vmax, b / vmax, r + 15)}" stroke="{c}" stroke-width="3" fill="none" '
        f'stroke-linecap="round" opacity="0.75"/>'
        for a, b, c in ((2, 196, RED), (204, 596, AMBER), (604, vmax - 2, NEON)))
    act = ""
    if actual is not None:
        ax_, ay_ = pt(float(np.clip(actual / vmax, 0, 1)), r)
        act = (f'<circle cx="{ax_:.1f}" cy="{ay_:.1f}" r="7" fill="{BG}" stroke="#ffffff" stroke-width="2.5"/>'
               f'<circle cx="{ax_:.1f}" cy="{ay_:.1f}" r="2.2" fill="#ffffff"/>')
    hx, hy = pt(f, r)
    act_txt = (f'<text x="{cx}" y="{cy + 112}" text-anchor="middle" font-size="12" fill="#8A97AB" font-family="Inter, system-ui, sans-serif">'
               f'○ aktual {actual:,.0f} · selisih {value - actual:+,.0f}</text>') if actual is not None else ""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 285" width="320" height="285">
  <defs>
    <linearGradient id="gArc" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0" stop-color="{CYAN}"/><stop offset="1" stop-color="{color}"/>
    </linearGradient>
    <filter id="gGlow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="5" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <radialGradient id="gCore" cx="50%" cy="50%" r="50%">
      <stop offset="0" stop-color="{color}" stop-opacity="0.16"/><stop offset="1" stop-color="{color}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <circle cx="{cx}" cy="{cy}" r="{r - 48}" fill="url(#gCore)"/>
  {zones}
  <path d="{arc(0, 1, r)}" stroke="rgba(148,163,184,0.13)" stroke-width="16" fill="none" stroke-linecap="round"/>
  <path class="sweep" d="{arc(0, 1, r)}" stroke="url(#gArc)" stroke-width="16" fill="none" stroke-linecap="round"
        stroke-dasharray="{L:.1f}" stroke-dashoffset="{L * (1 - f):.1f}" filter="url(#gGlow)"/>
  <circle cx="{hx:.1f}" cy="{hy:.1f}" r="5" fill="#fff" filter="url(#gGlow)"/>
  {''.join(ticks)}{''.join(labels)}{act}
  <text x="{cx}" y="{cy + 4}" text-anchor="middle" font-size="46" font-weight="700" fill="{INK}"
        font-family="{MONO}">{value:,.0f}</text>
  <text x="{cx}" y="{cy + 25}" text-anchor="middle" font-size="9.5" letter-spacing="2.2" fill="#8A97AB" font-family="Inter, system-ui, sans-serif">SIKLUS TERSISA</text>
  <text x="{cx}" y="{cy + 43}" text-anchor="middle" font-size="12" fill="{color}" font-weight="600" font-family="Inter, system-ui, sans-serif">≈ {f * 100:.0f}% umur sel</text>
  {act_txt}
<style>.sweep{{animation:sweep 1.5s cubic-bezier(.2,.8,.2,1)}}@keyframes sweep{{from{{stroke-dashoffset:{L:.1f}}}}}</style>
</svg>"""
    return ('<div class="glass" style="display:flex;flex-direction:column;align-items:center;padding:12px 8px 8px 8px">'
            '<div class="kicker" style="align-self:flex-start;padding-left:10px">Sisa umur pakai (RUL)</div>'
            + svg_img(svg, "width:100%;max-width:350px;margin-top:4px") + "</div>")


def battery_svg(frac, color, uid="b"):
    frac = float(np.clip(frac, 0.03, 1.0))
    w = 92 * frac
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 54" width="120" height="54">
  <defs>
    <linearGradient id="{uid}body" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#3A4456"/><stop offset=".22" stop-color="#8592A6"/>
      <stop offset=".5" stop-color="#2A3242"/><stop offset="1" stop-color="#151A24"/>
    </linearGradient>
    <linearGradient id="{uid}fill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{color}" stop-opacity=".55"/><stop offset=".3" stop-color="#fff" stop-opacity=".5"/>
      <stop offset=".55" stop-color="{color}"/><stop offset="1" stop-color="{color}" stop-opacity=".75"/>
    </linearGradient>
    <filter id="{uid}glow"><feGaussianBlur stdDeviation="2.4" result="b"/>
      <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
  </defs>
  <rect x="2" y="6" width="104" height="42" rx="9" fill="url(#{uid}body)"/>
  <rect x="106" y="17" width="10" height="20" rx="3" fill="url(#{uid}body)"/>
  <rect x="8" y="12" width="{w:.1f}" height="30" rx="6" fill="url(#{uid}fill)" filter="url(#{uid}glow)"
        class="bfill"/>
  <rect x="2" y="6" width="104" height="42" rx="9" fill="none" stroke="rgba(255,255,255,.14)"/>
<style>.bfill{{animation:bf 1.2s ease-out;transform-origin:8px 0}}@keyframes bf{{from{{transform:scaleX(0)}}}}</style>
</svg>"""
    return svg_img(svg, "width:104px;flex:none")


def mbars(u):
    return "".join(
        f'<div class="mrow"><span>{p}</span><div class="mtrack"><div class="mfill" '
        f'style="width:{v * 100:.1f}%;background:{c};box-shadow:0 0 10px {c}"></div></div>'
        f'<span class="mval">{v:.2f}</span></div>'
        for p, v, c in zip(PHASES, u, PHASE_COLORS))


# =============================================================== SIDEBAR
st.sidebar.html(f"""
<div class="brand">
  {battery_svg(0.82, NEON, "sb")}
  <div><div class="t1">Battery Health<br>Checker</div><div class="t2">FUZZY RUL ENGINE</div></div>
</div>""")

model_names = list(MODELS.keys())
st.sidebar.html('<div class="sidehead">Model</div>')
model_name = st.sidebar.selectbox("Model fuzzy", model_names, index=model_names.index(mj["default_model"]),
                                  help="S0 = parameter manual, S1–S4 = hasil FCM & estimasi parameter",
                                  label_visibility="collapsed")
model = MODELS[model_name]

st.sidebar.html('<div class="sidehead">Sumber input</div>')
mode = st.sidebar.radio("Sumber input", ["Contoh dari baterai uji", "Input manual"],
                        label_visibility="collapsed")
actual, cyc_now = None, None
if mode == "Contoh dari baterai uji":
    bid = st.sidebar.selectbox("Baterai uji (tidak dipakai saat training)", mj["test_batteries"],
                               format_func=lambda b: f"Sel #{b}")
    sub = test_df[test_df.battery_id == bid].reset_index(drop=True)
    cyc = st.sidebar.slider("Siklus ke-", int(sub.Cycle_Index.min()), int(sub.Cycle_Index.max()),
                            int(sub.Cycle_Index.min()) + 300)
    row = sub.iloc[(sub.Cycle_Index - cyc).abs().argmin()]
    x_raw = row[FEATS].values.astype(float)
    actual, cyc_now = float(row["RUL"]), int(row["Cycle_Index"])
else:
    x_raw = []
    for s_, f in zip(SHORTS, FEATS):
        lo, hi = mj["feature_ranges"][f]
        step = 0.001 if hi < 10 else 1.0
        x_raw.append(st.sidebar.slider(f, float(np.round(lo, 3)), float(np.round(hi, 3)),
                                       float(np.round((lo + hi) / 2, 3)), step=step))
    x_raw = np.array(x_raw)

st.sidebar.html('<div class="sidehead">Telemetri sel</div>' + '<div class="glass" style="padding:12px 14px">'
                '<div class="meas">' + "".join(f"<div>{s_}</div><div>{v:,.2f}</div>"
                                               for s_, v in zip(SHORTS, x_raw)) + "</div></div>")

# =============================================================== INFERENCE
xn = norm_x(x_raw)[None, :]
y_n, det = model.predict(xn, details=True)
rul = float(np.clip(denorm_y(y_n)[0], 0, None))
u_phase = fcm_predict_membership(xn, V[:, :-1], mj["m"])[0]
dom = int(u_phase.argmax())
icon, label, desc, color = decision(rul)
out_of_range = (xn < -0.05) | (xn > 1.05)
cv_row = CV[CV.scenario == model_name].iloc[0]
base_rmse = CV.iloc[0]["RMSE_mean"]

# =============================================================== HERO
st.html(f"""
<div class="hero">
  <div class="kicker">Li-ion NMC-LCO 18650 · Remaining Useful Life</div>
  <h1>Battery Health Checker</h1>
  <p>Estimasi sisa umur sel baterai dengan Fuzzy Takagi-Sugeno berbasis Fuzzy C-Means, dioptimasi LSE &amp; PSO.</p>
  <span class="chip g"><span class="dot"></span>Engine aktif · {model_name}</span>
  <span class="chip">RMSE CV {cv_row.RMSE_mean:.1f} siklus</span>
  <span class="chip">R² {cv_row.R2_mean:.3f}</span>
  <span class="chip">HNEI · 14 sel · 15.064 siklus</span>
</div>""")
if out_of_range.any():
    st.html(f'<div class="warn">⚠ Sebagian input berada di luar rentang data latih '
            f'({", ".join(np.array(SHORTS)[out_of_range[0]])}). Hasil berupa ekstrapolasi.</div>')

g_col, k_col = st.columns([1, 1.55], gap="medium")
with g_col:
    st.html(gauge_svg(rul, y_hi, color, actual))
with k_col:
    sub_pred = (f'Aktual <b>{actual:,.0f}</b> · error <b>{rul - actual:+,.0f}</b> siklus<br>Sel uji, siklus ke-{cyc_now}'
                if actual is not None else "Input manual (tanpa nilai aktual)")
    better = 100 * (1 - cv_row.RMSE_mean / base_rmse)
    st.html(f"""
<div class="kgrid">
  <div class="glass">
    <div class="kicker">Prediksi RUL</div>
    <div class="big">{rul:,.0f}<span class="unit">siklus</span></div>
    <div class="sub">{sub_pred}</div>
  </div>
  <div class="glass">
    <div class="kicker">Fase degradasi (FCM)</div>
    <div class="big" style="font-family:'Space Grotesk',sans-serif;font-size:30px;color:{PHASE_COLORS[dom]};
         text-shadow:0 0 18px {PHASE_COLORS[dom]}55">{PHASES[dom]}</div>
    {mbars(u_phase)}
  </div>
  <div class="glass" style="border-color:{color}66 !important;box-shadow:0 0 28px {color}22, inset 0 1px 0 rgba(255,255,255,.05)">
    <div class="kicker">Keputusan akhir</div>
    <div class="decision" style="margin-top:8px">
      {battery_svg(rul / y_hi, color, "dc")}
      <div><div class="lbl" style="color:{color};text-shadow:0 0 16px {color}66">{icon} {label}</div>
           <div class="sub" style="margin-top:2px">{desc}</div></div>
    </div>
    <div class="sub" style="margin-top:10px;font-size:11px">Ambang: ≥ 600 layak pakai · 200–600 second-life · &lt; 200 daur ulang</div>
  </div>
  <div class="glass">
    <div class="kicker">Kinerja model (7-fold CV per baterai)</div>
    <div class="big" style="font-size:30px">{cv_row.RMSE_mean:.1f}<span class="unit">RMSE siklus</span></div>
    <div class="sub">MAE <b>{cv_row.MAE_mean:.1f}</b> · R² <b>{cv_row.R2_mean:.3f}</b><br>
      Error <b style="color:{NEON}">{better:.0f}% lebih kecil</b> dari parameter manual (S0)</div>
  </div>
</div>""")

st.html('<div style="height:10px"></div>')
tab1, tab2, tab3, tab4, tab5 = st.tabs(["◉ Clustering FCM", "∿ Fungsi Keanggotaan", "⚙ Inferensi Fuzzy",
                                        "▦ Evaluasi Model", "▶ Replay Umur Baterai"])

# =============================================================== TAB 1 — FCM
with tab1:
    a, b = st.columns([1.6, 1], gap="medium")
    Vx = V[:, :-1] * (x_hi - x_lo) + x_lo
    with a:
        with card():
            view = st.radio("Tampilan", ["3D", "2D"], horizontal=True, label_visibility="collapsed")
            if view == "3D":
                fx, fy, fz = st.columns(3)
                ix = fx.selectbox("Sumbu X", SHORTS, index=0)
                iy = fy.selectbox("Sumbu Y", SHORTS, index=1)
                iz = fz.selectbox("Sumbu Z", SHORTS, index=2)
                kx, ky, kz = SHORTS.index(ix), SHORTS.index(iy), SHORTS.index(iz)

                def rng3(col):
                    lo, hi = scatter_df[col].quantile([0.01, 0.99])
                    pad = 0.06 * (hi - lo)
                    return [float(lo - pad), float(hi + pad)]
                fig = go.Figure()
                for j, p in enumerate(PHASES):
                    d = scatter_df[scatter_df.cluster == p]
                    fig.add_trace(go.Scatter3d(
                        x=d[ix], y=d[iy], z=d[iz], mode="markers", name=p,
                        marker=dict(size=2.8, color=PHASE_COLORS[j], opacity=0.75),
                        customdata=d[["RUL", "u_max"]].values,
                        hovertemplate=f"{p}<br>RUL %{{customdata[0]:.0f}}<br>u maks %{{customdata[1]:.2f}}<extra></extra>"))
                fig.add_trace(go.Scatter3d(x=Vx[:, kx], y=Vx[:, ky], z=Vx[:, kz], mode="markers", name="Pusat cluster",
                                           marker=dict(symbol="x", size=7, color="#ffffff")))
                fig.add_trace(go.Scatter3d(x=[x_raw[kx]], y=[x_raw[ky]], z=[x_raw[kz]], mode="markers",
                                           name="Baterai input",
                                           marker=dict(symbol="diamond", size=11, color=CYAN,
                                                       line=dict(width=2, color="#ffffff"))))
                fig.update_layout(height=540, margin=dict(l=0, r=0, t=10, b=0),
                                  scene=dict(xaxis=dict(title=ix, range=rng3(ix)), yaxis=dict(title=iy, range=rng3(iy)),
                                             zaxis=dict(title=iz, range=rng3(iz)), aspectmode="cube",
                                             camera=dict(eye=dict(x=1.7, y=-1.5, z=0.8))),
                                  legend=dict(orientation="h", y=1.02, x=0))
                chart(fig)
                st.caption("Geser untuk memutar · scroll untuk zoom · berlian cyan = baterai input · × putih = pusat cluster")
            else:
                fx, fy = st.columns(2)
                ix = fx.selectbox("Sumbu X", SHORTS, index=0)
                iy = fy.selectbox("Sumbu Y", SHORTS, index=1)
                kx, ky = SHORTS.index(ix), SHORTS.index(iy)
                fig = go.Figure()
                for j, p in enumerate(PHASES):
                    d = scatter_df[scatter_df.cluster == p]
                    fig.add_trace(go.Scattergl(
                        x=d[ix], y=d[iy], mode="markers", name=p,
                        marker=dict(size=5, color=PHASE_COLORS[j], opacity=0.55),
                        customdata=d[["RUL", "u_max"]].values,
                        hovertemplate=f"{p}<br>RUL %{{customdata[0]:.0f}}<br>u maks %{{customdata[1]:.2f}}<extra></extra>"))
                fig.add_trace(go.Scatter(x=Vx[:, kx], y=Vx[:, ky], mode="markers", name="Pusat cluster",
                                         marker=dict(symbol="x", size=15, color="#ffffff")))
                fig.add_trace(go.Scatter(x=[x_raw[kx]], y=[x_raw[ky]], mode="markers", name="Baterai input",
                                         marker=dict(symbol="star", size=22, color=CYAN,
                                                     line=dict(width=1.5, color="#ffffff"))))
                fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), xaxis_title=ix, yaxis_title=iy,
                                  legend=dict(orientation="h", y=1.08))
                chart(fig)
    with b:
        with card():
            st.markdown("#### Derajat keanggotaan input")
            fig = go.Figure(go.Bar(x=u_phase, y=PHASES, orientation="h",
                                   marker=dict(color=PHASE_COLORS, line=dict(width=0)),
                                   text=[f"{u:.3f}" for u in u_phase], textposition="outside",
                                   textfont=dict(family=MONO, color=INK)))
            fig.update_layout(height=200, margin=dict(l=10, r=30, t=0, b=10), xaxis_range=[0, 1.18],
                              yaxis_autorange="reversed", bargap=0.45)
            chart(fig)
        with card():
            st.markdown("#### Pusat cluster")
            cdf = pd.DataFrame(V * np.r_[x_hi - x_lo, y_hi - y_lo] + np.r_[x_lo, y_lo],
                               columns=SHORTS + ["RUL"], index=PHASES)
            st.dataframe(cdf.style.format("{:,.2f}"), width="stretch")
            st.caption("FCM pada ruang [input, RUL], m = 2, c = 3. Keanggotaan input baru: "
                       "u_j = 1 / Σ_k (d_j / d_k)^(2/(m−1)) terhadap proyeksi pusat ke ruang input.")

# =============================================================== TAB 2 — MF
with tab2:
    show_init = model_name.startswith(("S2", "S4"))
    base_model = MODELS["S1 FCM + LSE (orde-0)"] if model_name.startswith("S2") else MODELS["S3 FCM + LSE (orde-1)"]
    st.caption("Garis tebal = fungsi keanggotaan model aktif" +
               (" · garis putus-putus = inisialisasi FCM sebelum estimasi PSO" if show_init else "") +
               " · garis vertikal cyan = nilai input")
    cols = st.columns(2, gap="medium")
    xs = np.linspace(0, 1, 300)
    for k in range(len(FEATS)):
        xo = xs * (x_hi[k] - x_lo[k]) + x_lo[k]
        fig = go.Figure()
        for j, p in enumerate(PHASES):
            if show_init:
                fig.add_trace(go.Scatter(x=xo, y=np.exp(-0.5 * ((xs - base_model.C[j, k]) / base_model.S[j, k]) ** 2),
                                         line=dict(color=PHASE_COLORS[j], dash="dot", width=1.3),
                                         opacity=0.6, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=xo, y=np.exp(-0.5 * ((xs - model.C[j, k]) / model.S[j, k]) ** 2),
                                     line=dict(color=PHASE_COLORS[j], width=2.6), name=p, showlegend=(k == 0),
                                     fill="tozeroy", fillcolor=PHASE_COLORS[j] + "14"))
        fig.add_vline(x=x_raw[k], line=dict(color=CYAN, width=2))
        mus = det["mu"][0, :, k]
        fig.update_layout(title=dict(text=f"{FEATS[k]}<br><sup style='color:{MUTED}'>μ = " +
                                     " · ".join(f"{p} {m:.2f}" for p, m in zip(PHASES, mus)) + "</sup>"),
                          height=300, margin=dict(l=10, r=10, t=60, b=10), yaxis_range=[0, 1.05],
                          legend=dict(orientation="h", y=-0.18))
        with cols[k % 2]:
            with card():
                chart(fig)

# =============================================================== TAB 3 — INFERENCE
with tab3:
    LING = ["Tinggi", "Sedang", "Rendah"]
    rb, rows = [], []
    for j, p in enumerate(PHASES):
        prem = " AND ".join(f"{s_} is {LING[j]}" for s_ in SHORTS)
        if model.order == 0:
            cons = f"RUL = {denorm_y(model.P[j, 0]):,.0f} siklus"
        else:
            cons = f"y = {model.P[j, 0]:+.3f} " + " ".join(f"{c:+.3f}·{s_}" for c, s_ in zip(model.P[j, 1:], SHORTS))
        rb.append({"Rule": f"R{j + 1} · {p}", "IF": prem, "THEN": cons})
        rows.append({"Rule": f"R{j + 1} · {p}",
                     **{f"μ {s_}": det["mu"][0, j, k] for k, s_ in enumerate(SHORTS)},
                     "w (α-predikat)": det["w"][0, j], "w̄": det["w_bar"][0, j],
                     "y_j (siklus)": float(denorm_y(det["y_rule"][0, j])),
                     "w̄·y_j": float(det["w_bar"][0, j] * denorm_y(det["y_rule"][0, j]))})
    rdf = pd.DataFrame(rows)
    with card():
        st.markdown("#### Rule base")
        st.caption("Tinggi/Sedang/Rendah = fungsi keanggotaan Gaussian rule fase Sehat/Menurun/Kritis hasil FCM")
        st.dataframe(pd.DataFrame(rb), width="stretch", hide_index=True)
    c_l, c_r = st.columns([1.5, 1], gap="medium")
    with c_l:
        with card():
            st.markdown("#### Perhitungan untuk input saat ini")
            st.dataframe(rdf.style.format({c: "{:.4f}" for c in rdf.columns if c.startswith(("μ", "w"))} |
                                          {"y_j (siklus)": "{:,.1f}", "w̄·y_j": "{:,.1f}"}),
                         width="stretch", hide_index=True)
            st.latex(r"w_j=\prod_{k}\mu_{jk}(x_k)\qquad \bar w_j=\frac{w_j}{\sum_r w_r}\qquad "
                     r"\hat y=\sum_j \bar w_j\,y_j")
            total = rdf["w̄·y_j"].sum()
            st.html(f'<div class="note">RUL = Σ w̄·y_j = <b style="font-family:{MONO}">{total:,.1f} siklus</b>'
                    + (" (dipotong ke 0 karena negatif)" if total < 0 else "") + "</div>")
            if model.order == 1:
                st.caption("Konsekuen orde-1 dihitung pada skala ternormalisasi [0,1]; kolom y_j sudah dalam satuan siklus.")
    with c_r:
        with card():
            st.markdown("#### Kontribusi tiap rule")
            fig = go.Figure(go.Bar(x=[f"R{j + 1}" for j in range(len(PHASES))], y=rdf["w̄·y_j"],
                                   marker=dict(color=PHASE_COLORS), text=[f"{v:,.0f}" for v in rdf["w̄·y_j"]],
                                   textposition="outside", textfont=dict(family=MONO, color=INK)))
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="siklus", bargap=0.5)
            chart(fig)

# =============================================================== TAB 4 — EVALUATION
with tab4:
    show = CV[["scenario", "RMSE_mean", "RMSE_std", "MAE_mean", "R2_mean", "Penurunan_RMSE_vs_S0_%"]].copy()
    show.columns = ["Skenario", "RMSE", "± std", "MAE", "R²", "Turun vs S0 (%)"]
    c_l, c_r = st.columns([1.15, 1], gap="medium")
    with c_l:
        with card():
            st.markdown("#### RMSE per skenario · 7-fold CV per baterai")
            sh = show.iloc[::-1]
            fig = go.Figure(go.Bar(
                y=sh["Skenario"], x=sh["RMSE"], orientation="h",
                error_x=dict(type="data", array=sh["± std"], color="#5B6B82", thickness=1.2),
                marker=dict(color=["#5B6B82" if "Linear" in s_ else (NEON if "PSO" in s_ else CYAN)
                                   for s_ in sh["Skenario"]]),
                text=[f"{v:.1f}" for v in sh["RMSE"]], textposition="inside", insidetextanchor="start",
                textfont=dict(color=BG, family=MONO)))
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="RMSE (siklus)", bargap=0.35)
            chart(fig)
            st.caption("Cyan = tanpa PSO · hijau = dengan PSO · abu-abu = regresi linear pembanding")
    with c_r:
        with card():
            st.markdown("#### Ringkasan")
            st.dataframe(show.style.format({"RMSE": "{:.1f}", "± std": "{:.1f}", "MAE": "{:.1f}", "R²": "{:.3f}",
                                            "Turun vs S0 (%)": "{:.1f}"}), width="stretch", hide_index=True)
    c_l, c_r = st.columns([1, 1.15], gap="medium")
    with c_l:
        with card():
            st.markdown("#### Efek PSO per fold")
            if per_fold is not None:
                piv = per_fold.pivot(index="fold", columns="scenario", values="RMSE")
                fig = make_subplots(rows=1, cols=2, subplot_titles=("Orde-0 (S1 → S2)", "Orde-1 (S3 → S4)"),
                                    horizontal_spacing=0.14)
                for ci, (a_, b_) in enumerate([("S1 FCM + LSE (orde-0)", "S2 FCM + LSE + PSO (orde-0)"),
                                               ("S3 FCM + LSE (orde-1)", "S4 FCM + LSE + PSO (orde-1)")], 1):
                    for fo in piv.index:
                        better_ = piv.loc[fo, b_] < piv.loc[fo, a_]
                        fig.add_trace(go.Scatter(x=["Sebelum", "Sesudah"], y=[piv.loc[fo, a_], piv.loc[fo, b_]],
                                                 mode="lines+markers", showlegend=False,
                                                 line=dict(color=NEON if better_ else RED, width=1.4),
                                                 marker=dict(size=6), opacity=0.75,
                                                 hovertemplate=f"fold {fo + 1}: %{{y:.1f}}<extra></extra>"), 1, ci)
                    fig.add_trace(go.Scatter(x=["Sebelum", "Sesudah"], y=[piv[a_].mean(), piv[b_].mean()],
                                             mode="lines+markers", showlegend=False,
                                             line=dict(color=CYAN, width=4), marker=dict(size=11)), 1, ci)
                    wins = int((piv[b_] < piv[a_]).sum())
                    fig.add_annotation(text=f"membaik di {wins}/7 fold", xref=f"x{'' if ci == 1 else ci} domain",
                                       yref=f"y{'' if ci == 1 else ci} domain", x=0.5, y=1.0, showarrow=False,
                                       font=dict(color=NEON, size=12))
                fig.update_yaxes(title_text="RMSE fold (siklus)", row=1, col=1)
                fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                chart(fig)
                st.caption("Hijau = fold membaik setelah PSO · merah = memburuk · cyan tebal = rata-rata")
            else:
                st.info("cv_per_fold.csv tidak ditemukan.")
    with c_r:
        with card():
            st.markdown(f"#### Prediksi vs aktual · baterai uji · {model_name.split(' ')[0]}")
            Xt = norm_x(test_df[FEATS].values)
            yt = test_df["RUL"].values
            yh = np.clip(denorm_y(model.predict(Xt)), 0, None)
            fig = go.Figure()
            for i, bb in enumerate(mj["test_batteries"]):
                mk = test_df.battery_id.values == bb
                fig.add_trace(go.Scattergl(x=yt[mk], y=yh[mk], mode="markers", name=f"Sel #{bb}",
                                           marker=dict(size=4, opacity=0.6,
                                                       color=[CYAN, NEON, AMBER, VIOLET][i % 4])))
            fig.add_trace(go.Scatter(x=[0, 1150], y=[0, 1150], mode="lines", name="ideal",
                                     line=dict(color="#5B6B82", dash="dash", width=1.2)))
            rm = float(np.sqrt(np.mean((yh - yt) ** 2)))
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="RUL aktual",
                              yaxis_title="RUL prediksi", legend=dict(orientation="h", y=1.08))
            chart(fig)
            st.caption(f"4 sel yang tidak dipakai saat training · RMSE {rm:.1f} siklus (holdout tunggal, "
                       "bukan metrik utama; metrik utama = CV di atas).")

# =============================================================== TAB 5 — REPLAY
with tab5:
    st.html('<div class="sub" style="font-size:14px;color:#C7D2E0;margin-bottom:6px">Putar ulang seluruh umur satu '
            'sel uji. Derajat keanggotaan berpindah <b style="color:#2CF5A8">perlahan</b> dari Sehat → Menurun → '
            'Kritis, dan inilah alasan batas tegas (crisp) kurang cocok.</div>')
    rb_id = st.selectbox("Sel uji untuk replay", mj["test_batteries"], key="replay_bat",
                         format_func=lambda b: f"Sel #{b}")
    sub = test_df[test_df.battery_id == rb_id].reset_index(drop=True)
    step = max(1, len(sub) // 90)
    sub = sub.iloc[::step].reset_index(drop=True)
    Xn = norm_x(sub[FEATS].values)
    Ur = fcm_predict_membership(Xn, V[:, :-1], mj["m"])
    yp = np.clip(denorm_y(model.predict(Xn)), 0, None)
    ya = sub["RUL"].values
    cyc_r = sub["Cycle_Index"].values
    kx, ky = 0, 1
    px_, py_ = sub[FEATS[kx]].values, sub[FEATS[ky]].values

    fig = make_subplots(rows=2, cols=2, column_widths=[0.62, 0.38], row_heights=[0.58, 0.42],
                        specs=[[{}, {}], [{"colspan": 2}, None]], vertical_spacing=0.2, horizontal_spacing=0.08,
                        subplot_titles=("Posisi di peta cluster FCM", "Derajat keanggotaan", "RUL prediksi vs aktual"))
    for j, p in enumerate(PHASES):
        d = scatter_df[scatter_df.cluster == p]
        fig.add_trace(go.Scattergl(x=d[SHORTS[kx]], y=d[SHORTS[ky]], mode="markers", name=p,
                                   marker=dict(size=4, color=PHASE_COLORS[j], opacity=0.22),
                                   hoverinfo="skip", showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=cyc_r, y=ya, mode="lines", name="RUL aktual",
                             line=dict(color="#94A3B8", width=1.5, dash="dot")), 2, 1)
    dyn0 = len(fig.data)
    fig.add_trace(go.Scatter(x=px_[:1], y=py_[:1], mode="lines", line=dict(color=CYAN, width=2),
                             showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=px_[:1], y=py_[:1], mode="markers", showlegend=False,
                             marker=dict(symbol="star", size=20, color=CYAN, line=dict(width=1.5, color="#fff"))), 1, 1)
    fig.add_trace(go.Bar(x=PHASES, y=Ur[0], marker=dict(color=PHASE_COLORS), showlegend=False,
                         text=[f"{u:.2f}" for u in Ur[0]], textposition="outside",
                         textfont=dict(family=MONO, color=INK)), 1, 2)
    fig.add_trace(go.Scatter(x=cyc_r[:1], y=yp[:1], mode="lines", name=f"Prediksi {model_name.split(' ')[0]}",
                             line=dict(color=CYAN, width=3)), 2, 1)
    fig.add_trace(go.Scatter(x=cyc_r[:1], y=yp[:1], mode="markers", showlegend=False,
                             marker=dict(size=12, color=CYAN, line=dict(width=2, color="#fff"))), 2, 1)
    dyn = list(range(dyn0, dyn0 + 5))
    base_ann = list(fig.layout.annotations)

    def note(i):
        ic, lb, _, colr = decision(yp[i])
        return [dict(text=f"<b>SIKLUS {cyc_r[i]}</b>   RUL prediksi <b>{yp[i]:,.0f}</b> · aktual {ya[i]:,.0f}   "
                          f"fase <b>{PHASES[int(Ur[i].argmax())]}</b>   {ic} <b>{lb}</b>",
                     x=0, y=1.14, xref="paper", yref="paper", showarrow=False, xanchor="left",
                     font=dict(size=15, color=colr, family="Inter"))]

    fig.frames = [go.Frame(name=str(i), traces=dyn, layout=dict(annotations=base_ann + note(i)),
                           data=[go.Scatter(x=px_[:i + 1], y=py_[:i + 1]), go.Scatter(x=px_[i:i + 1], y=py_[i:i + 1]),
                                 go.Bar(y=Ur[i], text=[f"{u:.2f}" for u in Ur[i]]),
                                 go.Scatter(x=cyc_r[:i + 1], y=yp[:i + 1]), go.Scatter(x=cyc_r[i:i + 1], y=yp[i:i + 1])])
                  for i in range(len(sub))]
    play = dict(frame=dict(duration=70, redraw=True), fromcurrent=True, transition=dict(duration=0))
    btn_style = dict(bgcolor="rgba(44,245,168,0.12)", bordercolor=NEON, font=dict(color=INK))
    fig.update_layout(
        annotations=base_ann + note(0), height=680, margin=dict(l=10, r=10, t=90, b=10),
        legend=dict(orientation="h", x=1, xanchor="right", y=0.36),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.12, xanchor="left", yanchor="top",
                          showactive=False, pad=dict(t=0, r=8), **btn_style,
                          buttons=[dict(label="▶  Play", method="animate", args=[None, play]),
                                   dict(label="❚❚  Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.16, len=0.84, y=-0.09, pad=dict(t=0), currentvalue=dict(visible=False),
                      bgcolor="rgba(148,163,184,0.2)", activebgcolor=NEON, bordercolor="rgba(0,0,0,0)",
                      tickcolor="#5B6B82", font=dict(color=MUTED, size=10),
                      steps=[dict(label=str(cyc_r[i]), method="animate",
                                  args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                      transition=dict(duration=0))]) for i in range(len(sub))])])
    fig.update_xaxes(title_text=SHORTS[kx], row=1, col=1)
    fig.update_yaxes(title_text=SHORTS[ky], row=1, col=1)
    fig.update_yaxes(range=[0, 1.18], row=1, col=2)
    fig.update_xaxes(title_text="Siklus", range=[0, cyc_r.max() * 1.02], row=2, col=1)
    fig.update_yaxes(title_text="RUL (siklus)", range=[min(0, yp.min()) - 20, max(ya.max(), yp.max()) * 1.08], row=2, col=1)
    with card():
        chart(fig)
    st.caption(f"Model: {model_name} · klik ▶ Play atau geser slider · animasi berjalan sepenuhnya di browser")
