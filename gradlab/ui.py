"""Look and feel for the Streamlit app: one stylesheet plus small HTML helpers.

Everything is plain CSS (no JavaScript), injected with st.markdown(unsafe_allow_html=True).
HTML is emitted on a single line: Streamlit runs it through Markdown first, and
indented lines would otherwise turn into code blocks.
"""
import html

CSS = """
<style>
:root{--bg:#07070b;--panel:rgba(255,255,255,.028);--line:rgba(255,255,255,.075);--text:#e4e4e7;--muted:#9a9aa6;
--violet:#a78bfa;--violet2:#8b5cf6;--sky:#38bdf8;--orange:#f97316;--ease:cubic-bezier(.16,1,.3,1)}
html,body,.stApp{background:var(--bg)!important}
.stApp{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
/* drifting aurora behind everything */
.stApp::before{content:"";position:fixed;inset:-20%;z-index:0;pointer-events:none;
background:radial-gradient(38% 34% at 22% 18%,rgba(139,92,246,.20),transparent 70%),
radial-gradient(30% 30% at 82% 12%,rgba(56,189,248,.12),transparent 70%),
radial-gradient(34% 30% at 70% 88%,rgba(249,115,22,.08),transparent 70%);
filter:blur(20px);animation:gl-aurora 26s ease-in-out infinite alternate}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.5;
background-image:radial-gradient(rgba(255,255,255,.06) 1px,transparent 1px);background-size:24px 24px;
mask-image:linear-gradient(to bottom,#000 0%,transparent 55%)}
@keyframes gl-aurora{0%{transform:translate3d(0,0,0) scale(1)}50%{transform:translate3d(3%,2%,0) scale(1.06)}100%{transform:translate3d(-2%,4%,0) scale(1.02)}}
[data-testid="stAppViewContainer"],[data-testid="stMain"],.main{position:relative;z-index:1;background:transparent!important}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stDecoration"]{display:none}
.block-container{padding-top:1.6rem!important;max-width:1260px!important}
h1,h2,h3,h4{letter-spacing:-.02em}
/* entrance: blocks slide up one after another */
@keyframes gl-up{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes gl-in{from{opacity:0}to{opacity:1}}
.block-container [data-testid="stVerticalBlock"]>div{animation:gl-up .7s var(--ease) backwards}
.block-container [data-testid="stVerticalBlock"]>div:nth-child(2){animation-delay:.05s}
.block-container [data-testid="stVerticalBlock"]>div:nth-child(3){animation-delay:.1s}
.block-container [data-testid="stVerticalBlock"]>div:nth-child(4){animation-delay:.15s}
.block-container [data-testid="stVerticalBlock"]>div:nth-child(n+5){animation-delay:.2s}
/* tabs: pill bar with a glowing indicator */
[data-baseweb="tab-list"]{gap:.25rem;background:rgba(255,255,255,.03);border:1px solid var(--line);border-radius:14px;padding:.3rem;width:fit-content;max-width:100%;overflow-x:auto;scrollbar-width:none;backdrop-filter:blur(10px)}
[data-baseweb="tab"]{border:0!important;white-space:nowrap;border-radius:10px!important;padding:.45rem 1rem!important;height:auto!important;background:transparent!important;transition:background .3s var(--ease),color .3s}
[data-baseweb="tab"]:hover{background:rgba(255,255,255,.04)!important}
[data-baseweb="tab"][aria-selected="true"]{background:rgba(167,139,250,.14)!important}
[data-baseweb="tab"][aria-selected="true"] p{color:#fff!important}
[data-baseweb="tab"] p{color:var(--muted);font-weight:500}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--violet),var(--sky))!important;height:2px!important;border-radius:2px;box-shadow:0 0 14px rgba(167,139,250,.8);transition:all .45s var(--ease)!important}
[data-baseweb="tab-border"]{display:none}
[data-baseweb="tab-panel"]{padding-top:1.4rem!important;animation:gl-in .5s ease}
/* buttons */
.stButton>button,[data-testid^="stBaseButton"]{border-radius:11px!important;border:1px solid var(--line)!important;background:rgba(255,255,255,.035)!important;
color:var(--text)!important;font-weight:500!important;transition:transform .25s var(--ease),box-shadow .3s,border-color .3s,background .3s!important}
.stButton>button:hover,[data-testid^="stBaseButton"]:hover{transform:translateY(-1px);border-color:rgba(167,139,250,.45)!important;background:rgba(255,255,255,.06)!important}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#8b5cf6 0%,#7c3aed 55%,#6366f1 100%)!important;border:0!important;color:#fff!important;
box-shadow:0 0 0 1px rgba(167,139,250,.35),0 10px 30px -10px rgba(139,92,246,.75)!important}
.stButton>button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{box-shadow:0 0 0 1px rgba(196,181,253,.6),0 14px 40px -10px rgba(139,92,246,.95)!important;transform:translateY(-2px)}
.stButton>button:active{transform:translateY(0) scale(.98)}
/* inputs, sliders */
[data-baseweb="select"]>div,[data-baseweb="input"],[data-testid="stNumberInput"] input{background:rgba(255,255,255,.03)!important;border-radius:10px!important;border-color:var(--line)!important}
[data-baseweb="slider"] [role="slider"]{box-shadow:0 0 0 4px rgba(167,139,250,.18),0 0 16px rgba(167,139,250,.6)!important;transition:box-shadow .2s}
[data-testid="stWidgetLabel"] p{color:#b4b4bf!important;font-size:.86rem!important}
[data-baseweb="tag"]{background:rgba(167,139,250,.16)!important;border-radius:8px!important}
/* panels: expanders, tables, charts, alerts become glass cards */
[data-testid="stExpander"] details{background:var(--panel);border:1px solid var(--line)!important;border-radius:16px!important;backdrop-filter:blur(8px)}
[data-testid="stExpander"] summary:hover{color:#fff}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stImage"] img,[data-testid="stPyplot"] img,.stPlot img{border-radius:16px;border:1px solid var(--line);box-shadow:0 20px 60px -30px rgba(0,0,0,.9)}
[data-testid="stGraphVizChart"]{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:.6rem}
[data-testid="stAlert"]{border-radius:14px!important;border:1px solid var(--line)!important;backdrop-filter:blur(8px)}
[data-testid="stCode"],.stCode{border-radius:14px!important}
[data-testid="stProgress"]>div>div>div>div{background:linear-gradient(90deg,var(--violet),var(--sky))!important;box-shadow:0 0 14px rgba(139,92,246,.7)}
/* ------------------------------------------------------------ custom components */
.gl-hero{position:relative;display:grid;grid-template-columns:1.15fr 1fr;gap:2rem;align-items:center;padding:1.6rem 0 1.2rem}
.gl-badge{display:inline-flex;align-items:center;gap:.5rem;font-size:.78rem;color:#c4b5fd;border:1px solid rgba(167,139,250,.3);background:rgba(167,139,250,.08);padding:.3rem .7rem;border-radius:999px}
.gl-dot{width:7px;height:7px;border-radius:50%;background:#34d399;box-shadow:0 0 10px #34d399;animation:gl-pulse 1.8s ease-in-out infinite}
@keyframes gl-pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(.8)}}
.gl-title{font-size:clamp(2.6rem,5.4vw,4.4rem);font-weight:700;line-height:1.02;letter-spacing:-.045em;margin:.9rem 0 .2rem;
background:linear-gradient(100deg,#fff 10%,#c4b5fd 40%,#7dd3fc 60%,#fff 90%);background-size:220% auto;-webkit-background-clip:text;background-clip:text;color:transparent;
animation:gl-shine 7s linear infinite,gl-up .9s var(--ease) backwards}
@keyframes gl-shine{to{background-position:220% center}}
.gl-lead{color:var(--muted);font-size:1.08rem;line-height:1.65;max-width:34rem;animation:gl-up .9s .12s var(--ease) backwards}
.gl-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin-top:1.4rem;animation:gl-up .9s .22s var(--ease) backwards}
.gl-stat{position:relative;padding:.85rem .9rem;border-radius:14px;background:var(--panel);border:1px solid var(--line);overflow:hidden;transition:transform .35s var(--ease),border-color .35s}
.gl-stat:hover{transform:translateY(-3px);border-color:rgba(167,139,250,.4)}
.gl-stat::after{content:"";position:absolute;inset:0;background:linear-gradient(120deg,transparent 30%,rgba(255,255,255,.07) 50%,transparent 70%);transform:translateX(-100%);animation:gl-sweep 6s ease-in-out infinite}
.gl-stat:nth-child(2)::after{animation-delay:.6s}.gl-stat:nth-child(3)::after{animation-delay:1.2s}.gl-stat:nth-child(4)::after{animation-delay:1.8s}
@keyframes gl-sweep{0%,60%{transform:translateX(-100%)}100%{transform:translateX(100%)}}
.gl-stat b{display:block;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:1.25rem;font-weight:600;background:linear-gradient(90deg,#fff,#c4b5fd);-webkit-background-clip:text;background-clip:text;color:transparent}
.gl-stat span{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}
.gl-net{width:100%;height:auto;animation:gl-in 1.2s .2s ease backwards;filter:drop-shadow(0 0 30px rgba(139,92,246,.25))}
.gl-net .e{stroke:url(#gl-grad);stroke-width:1.2;opacity:.28}
.gl-net .f{stroke:url(#gl-grad);stroke-width:1.8;stroke-dasharray:6 120;stroke-linecap:round;animation:gl-flow 2.6s linear infinite}
@keyframes gl-flow{from{stroke-dashoffset:126}to{stroke-dashoffset:0}}
.gl-net .n{fill:#0d0d14;stroke:#a78bfa;stroke-width:1.6;transform-box:fill-box;transform-origin:center;animation:gl-node 2.6s ease-in-out infinite}
.gl-net .o{stroke:#38bdf8}
@keyframes gl-node{0%,100%{filter:none}50%{filter:drop-shadow(0 0 6px #a78bfa)}}
.gl-sec{margin:.2rem 0 1rem}
.gl-eyebrow{font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;color:#a78bfa;font-weight:600}
.gl-h{font-size:1.45rem;font-weight:650;color:#fafafa;margin:.25rem 0 .2rem;letter-spacing:-.02em}
.gl-p{color:var(--muted);font-size:.95rem;line-height:1.6;max-width:46rem;margin:0}
.gl-cards{display:grid;gap:.7rem;margin:.2rem 0 1rem}
.gl-card{position:relative;padding:.9rem 1rem;border-radius:16px;background:linear-gradient(180deg,rgba(255,255,255,.045),rgba(255,255,255,.015));border:1px solid var(--line);
overflow:hidden;animation:gl-up .6s var(--ease) backwards;transition:transform .35s var(--ease),border-color .35s,box-shadow .35s}
.gl-card:hover{transform:translateY(-2px);border-color:rgba(167,139,250,.35);box-shadow:0 18px 50px -25px rgba(139,92,246,.6)}
.gl-card .k{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)}
.gl-card .v{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:1.5rem;font-weight:600;color:#fafafa;margin-top:.15rem}
.gl-card.hl{border-color:rgba(167,139,250,.35);box-shadow:0 0 0 1px rgba(167,139,250,.12),0 0 40px -12px rgba(139,92,246,.55)}
.gl-card.hl .v{background:linear-gradient(90deg,#e9d5ff,#a78bfa,#7dd3fc);-webkit-background-clip:text;background-clip:text;color:transparent}
.gl-card .bar{position:absolute;left:0;bottom:0;height:2px;background:linear-gradient(90deg,var(--violet),var(--sky));box-shadow:0 0 10px rgba(139,92,246,.8);transition:width .6s var(--ease)}
.gl-live{display:inline-flex;align-items:center;gap:.5rem;font-size:.8rem;color:#e9d5ff;padding:.35rem .75rem;border-radius:999px;
background:linear-gradient(90deg,rgba(139,92,246,.22),rgba(56,189,248,.14),rgba(139,92,246,.22));background-size:200% 100%;border:1px solid rgba(167,139,250,.35);animation:gl-shift 1.6s linear infinite}
.gl-live .gl-dot{background:#a78bfa;box-shadow:0 0 10px #a78bfa}
@keyframes gl-shift{to{background-position:200% 0}}
.gl-idle{display:inline-flex;align-items:center;gap:.5rem;font-size:.8rem;color:var(--muted);padding:.35rem .75rem;border-radius:999px;border:1px solid var(--line)}
.gl-note{color:#8b8b97;font-size:.85rem;line-height:1.55}
.gl-legend{display:flex;flex-wrap:wrap;gap:1rem;font-size:.8rem;color:var(--muted);margin:.3rem 0 .4rem}
.gl-legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:.4rem;vertical-align:-1px}
.gl-foot{margin-top:3rem;padding:1.4rem 0 .4rem;border-top:1px solid var(--line);display:flex;justify-content:space-between;flex-wrap:wrap;gap:.6rem;color:#71717a;font-size:.85rem}
.gl-foot a{color:#c4b5fd;text-decoration:none}.gl-foot a:hover{color:#fff}
@media (max-width:900px){.gl-hero{grid-template-columns:1fr}.gl-stats{grid-template-columns:repeat(2,1fr)}.gl-net{max-width:420px}}
@media (max-width:640px){.gl-cards{grid-template-columns:repeat(2,minmax(0,1fr))!important}.gl-card .v{font-size:1.3rem;white-space:nowrap}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
/* newer Streamlit keeps the chosen options on one line and hides the rest: let them wrap */
[data-testid="stMultiSelectTagsContainer"] { flex-wrap: wrap !important; height: auto !important; overflow: visible !important; mask-image: none !important; }
[data-testid="stMultiSelect"] div:has([data-testid="stMultiSelectTagsContainer"]) { height: auto !important; max-height: none !important; }
</style>
"""


def esc(s):
    return html.escape(str(s))


def network_svg():
    """A small 3-4-4-2 network whose edges carry pulses forward."""
    layers = [3, 4, 4, 2]
    W, H = 460, 300
    xs = [50 + i * (W - 100) / (len(layers) - 1) for i in range(len(layers))]
    pos = [[(xs[i], H / 2 + (j - (n - 1) / 2) * 62) for j in range(n)] for i, n in enumerate(layers)]
    edges, flows, nodes = [], [], []
    k = 0
    for i in range(len(layers) - 1):
        for a in pos[i]:
            for b in pos[i + 1]:
                d = f"M{a[0]:.0f} {a[1]:.0f} L{b[0]:.0f} {b[1]:.0f}"
                edges.append(f'<path class="e" d="{d}"/>')
                if k % 2 == 0:
                    flows.append(f'<path class="f" d="{d}" style="animation-delay:{(i * 0.55 + (k % 7) * 0.21):.2f}s"/>')
                k += 1
    for i, layer in enumerate(pos):
        for j, (x, y) in enumerate(layer):
            cls = "n o" if i == len(pos) - 1 else "n"
            nodes.append(f'<circle class="{cls}" cx="{x:.0f}" cy="{y:.0f}" r="11" style="animation-delay:{i * 0.55 + j * 0.12:.2f}s"/>')
    grad = ('<defs><linearGradient id="gl-grad" x1="0" x2="1"><stop offset="0" stop-color="#a78bfa"/>'
            '<stop offset="1" stop-color="#38bdf8"/></linearGradient></defs>')
    return (f'<svg class="gl-net" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="A neural network with signals flowing forward">{grad}{"".join(edges)}{"".join(flows)}{"".join(nodes)}</svg>')


def hero(stats):
    cells = "".join(f'<div class="gl-stat"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for v, k in stats)
    return ('<div class="gl-hero"><div>'
            '<span class="gl-badge"><span class="gl-dot"></span>Training happens live, in your browser</span>'
            '<div class="gl-title">GradLab</div>'
            '<p class="gl-lead">Neural networks built from first principles. Every gradient comes from an automatic-differentiation '
            'engine written from scratch in NumPy. No PyTorch, no TensorFlow. Design a network, press train, and watch it think.</p>'
            f'<div class="gl-stats">{cells}</div></div>'
            f'<div>{network_svg()}</div></div>')


def section(eyebrow, title, text):
    return (f'<div class="gl-sec"><div class="gl-eyebrow">{esc(eyebrow)}</div><div class="gl-h">{esc(title)}</div>'
            f'<p class="gl-p">{esc(text)}</p></div>')


def cards(items, cols=4):
    """items: (label, value, highlight, progress 0..1 or None)."""
    out = []
    for i, it in enumerate(items):
        label, value, hl = it[0], it[1], (it[2] if len(it) > 2 else False)
        prog = it[3] if len(it) > 3 else None
        bar = f'<div class="bar" style="width:{max(0, min(1, prog)) * 100:.1f}%"></div>' if prog is not None else ""
        out.append(f'<div class="gl-card{" hl" if hl else ""}" style="animation-delay:{i * 0.06:.2f}s">'
                   f'<div class="k">{esc(label)}</div><div class="v">{esc(value)}</div>{bar}</div>')
    return f'<div class="gl-cards" style="grid-template-columns:repeat({cols},minmax(0,1fr))">{"".join(out)}</div>'


def status(live, text):
    if live:
        return f'<span class="gl-live"><span class="gl-dot"></span>{esc(text)}</span>'
    return f'<span class="gl-idle">{esc(text)}</span>'


def legend():
    return ('<div class="gl-legend"><span><i style="background:#f97316"></i>class A</span>'
            '<span><i style="background:#38bdf8"></i>class B</span>'
            '<span><i style="background:#0a0a0f;border:2px solid #a1a1aa"></i>dark centre: held-out test point</span>'
            '<span><i style="background:#fff;border-radius:1px;height:2px;width:14px;vertical-align:3px"></i>decision boundary</span></div>')


def note(text):
    return f'<p class="gl-note">{esc(text)}</p>'


def footer():
    return ('<div class="gl-foot"><span>◆ GradLab · built from scratch by Priyanshi Misra</span>'
            '<span><a href="https://github.com/ps-devworks/gradlab" target="_blank">Source on GitHub</a></span></div>')
