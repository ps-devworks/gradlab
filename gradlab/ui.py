"""Look and feel for the Streamlit app: a light "lab notebook" design.

Paper-white background, ink text, an Instrument Serif display face, coral and teal accents.
Plain CSS is injected with st.markdown(unsafe_allow_html=True); the interactive hero
(a live loss landscape) is a small HTML/JS page rendered with st.components.v1.html.
HTML is emitted on one line: Streamlit runs it through Markdown first, and indented
lines would otherwise become code blocks.
"""
import html
import os

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
@property --gl-angle{syntax:'<angle>';inherits:false;initial-value:0deg}
:root{--paper:#faf8f4;--card:#fffdf9;--ink:#1c1917;--ink2:#44403c;--muted:#78716c;--line:#e7e1d7;--line2:#d9d1c4;
--coral:#f2643a;--teal:#0f9b8e;--indigo:#4f46e5;--amber:#e0a106;--ease:cubic-bezier(.16,1,.3,1);
--serif:"Instrument Serif",Georgia,"Times New Roman",serif;--mono:"JetBrains Mono",ui-monospace,Menlo,Consolas,monospace}
html,body,.stApp{background:var(--paper)!important;color:var(--ink)}
.stApp{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
/* graph-paper grid that fades out down the page, plus soft colour washes */
.stApp::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
background-image:linear-gradient(rgba(28,25,23,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(28,25,23,.045) 1px,transparent 1px);
background-size:28px 28px;mask-image:radial-gradient(ellipse 90% 70% at 50% 0%,#000 30%,transparent 80%)}
.stApp::after{content:"";position:fixed;inset:-10%;z-index:0;pointer-events:none;
background:radial-gradient(30% 26% at 85% 8%,rgba(15,155,142,.10),transparent 70%),radial-gradient(28% 24% at 8% 30%,rgba(242,100,58,.08),transparent 70%);
animation:gl-wash 30s ease-in-out infinite alternate}
@keyframes gl-wash{to{transform:translate3d(-3%,3%,0) scale(1.05)}}
[data-testid="stAppViewContainer"],[data-testid="stMain"],.main{position:relative;z-index:1;background:transparent!important}
[data-testid="stHeader"]{background:rgba(250,248,244,.7)!important;backdrop-filter:blur(10px)}
[data-testid="stDecoration"]{display:none}
.block-container{padding-top:4.2rem!important;max-width:1260px!important}
h1,h2,h3,h4{color:var(--ink)!important;letter-spacing:-.01em}
p,li,label,span{color:inherit}
/* entrance */
@keyframes gl-rise{from{opacity:0;transform:translateY(22px);filter:blur(4px)}to{opacity:1;transform:none;filter:none}}
:is([data-baseweb="tab-panel"],[data-testid="stTabPanel"]) [data-testid="stVerticalBlock"]>div{animation:gl-rise .75s var(--ease) backwards}
:is([data-baseweb="tab-panel"],[data-testid="stTabPanel"]) [data-testid="stVerticalBlock"]>div:nth-child(2){animation-delay:.06s}
:is([data-baseweb="tab-panel"],[data-testid="stTabPanel"]) [data-testid="stVerticalBlock"]>div:nth-child(3){animation-delay:.12s}
:is([data-baseweb="tab-panel"],[data-testid="stTabPanel"]) [data-testid="stVerticalBlock"]>div:nth-child(n+4){animation-delay:.18s}
/* scroll-driven reveal where the browser supports it */
@supports (animation-timeline:view()){
.gl-reveal{animation:gl-rise linear both;animation-timeline:view();animation-range:entry 0% entry 40%}}
/* tabs: an underline drawn in ink */
:is([data-baseweb="tab-list"],[role="tablist"]){gap:1.6rem;border-bottom:1px solid var(--line2);background:transparent;max-width:100%;overflow-x:auto;scrollbar-width:none}
:is([data-baseweb="tab"],[data-testid="stTab"]){border:0!important;background:transparent!important;padding:.7rem 0!important;height:auto!important;white-space:nowrap}
:is([data-baseweb="tab"],[data-testid="stTab"]) p{font-family:var(--serif)!important;font-size:1.35rem!important;color:var(--muted)!important;transition:color .3s}
:is([data-baseweb="tab"],[data-testid="stTab"]):hover p{color:var(--ink2)!important}
:is([data-baseweb="tab"],[data-testid="stTab"])[aria-selected="true"] p{color:var(--ink)!important;font-style:italic}
[data-baseweb="tab-highlight"]{background:var(--ink)!important;height:2px!important;transition:all .5s var(--ease)!important}
[data-baseweb="tab-border"]{display:none}
:is([data-baseweb="tab-panel"],[data-testid="stTabPanel"]){padding-top:1.6rem!important}
/* buttons: ink pills; the primary one has a slowly rotating gradient ring */
.stButton>button,[data-testid^="stBaseButton"]{border-radius:999px!important;border:1px solid var(--line2)!important;background:var(--card)!important;
color:var(--ink)!important;font-weight:500!important;box-shadow:0 1px 0 rgba(255,255,255,.8) inset,0 1px 2px rgba(60,40,20,.06)!important;
transition:transform .3s var(--ease),box-shadow .3s,border-color .3s,background .3s!important}
.stButton>button:hover,[data-testid^="stBaseButton"]:hover{transform:translateY(-1px);border-color:var(--ink2)!important;box-shadow:0 8px 20px -10px rgba(60,40,20,.35)!important}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{position:relative;background:var(--ink)!important;color:#faf8f4!important;border:0!important;isolation:isolate;
box-shadow:0 10px 24px -12px rgba(28,25,23,.7)!important}
.stButton>button[kind="primary"]::before,[data-testid="stBaseButton-primary"]::before{content:"";position:absolute;inset:-2px;border-radius:inherit;z-index:-1;
background:conic-gradient(from var(--gl-angle),var(--coral),var(--amber),var(--teal),var(--indigo),var(--coral));animation:gl-spin 4s linear infinite}
.stButton>button[kind="primary"]::after,[data-testid="stBaseButton-primary"]::after{content:"";position:absolute;inset:1px;border-radius:inherit;z-index:-1;background:var(--ink)}
@keyframes gl-spin{to{--gl-angle:360deg}}
.stButton>button[kind="primary"] p,[data-testid="stBaseButton-primary"] p{color:#faf8f4!important}
.stButton>button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{transform:translateY(-2px) scale(1.01);box-shadow:0 16px 32px -14px rgba(242,100,58,.65)!important}
.stButton>button:active{transform:scale(.97)!important}
/* inputs */
[data-testid="stWidgetLabel"] p{color:var(--ink2)!important;font-size:.84rem!important;font-weight:500!important}
:is([data-baseweb="select"]>div,:is([data-testid="stSelectbox"],[data-testid="stMultiSelect"]) div[role="group"]),[data-baseweb="input"],[data-testid="stNumberInput"] input{background:var(--card)!important;border-radius:12px!important;border-color:var(--line2)!important;color:var(--ink)!important}
[data-baseweb="slider"] [role="slider"]{background:var(--card)!important;border:2px solid var(--ink)!important;box-shadow:0 2px 8px rgba(28,25,23,.25)!important;transition:transform .2s var(--ease)}
[data-baseweb="slider"] [role="slider"]:hover{transform:scale(1.15)}
:is([data-baseweb="tag"],[data-testid="stMultiSelect"] [data-tag]){background:rgba(15,155,142,.12)!important;border-radius:999px!important}
:is([data-baseweb="tag"],[data-testid="stMultiSelect"] [data-tag]) span{color:#0b6e65!important}
/* cards and panels */
[data-testid="stExpander"] details{background:var(--card);border:1px solid var(--line)!important;border-radius:18px!important;box-shadow:0 1px 2px rgba(60,40,20,.05)}
[data-testid="stExpander"] summary p{font-weight:500}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stImage"] img,[data-testid="stPyplot"] img,.stPlot img{border-radius:18px;border:1px solid var(--line);background:var(--card);
box-shadow:0 1px 0 #fff inset,0 24px 48px -30px rgba(60,40,20,.35);transition:transform .5s var(--ease),box-shadow .5s}
[data-testid="stImage"] img:hover,[data-testid="stPyplot"] img:hover{transform:translateY(-3px);box-shadow:0 30px 60px -30px rgba(60,40,20,.45)}
[data-testid="stGraphVizChart"]{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:.6rem}
[data-testid="stAlert"]{border-radius:16px!important;border:1px solid var(--line)!important;background:var(--card)!important}
[data-testid="stCode"],.stCode{border-radius:14px!important}
[data-testid="stProgress"]>div>div>div>div{background:linear-gradient(90deg,var(--coral),var(--amber),var(--teal))!important}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted)!important;opacity:1!important}
iframe{border-radius:0}
/* ------------------------------------------------------------ custom components */
.gl-sec{margin:.2rem 0 1.2rem}
.gl-eyebrow{font-size:.7rem;letter-spacing:.18em;text-transform:uppercase;color:var(--muted);font-weight:600;display:flex;align-items:center;gap:.6rem}
.gl-eyebrow::before{content:"";width:22px;height:1px;background:var(--ink2)}
.gl-h{font-family:var(--serif);font-size:clamp(1.9rem,3.2vw,2.6rem);line-height:1.05;color:var(--ink);margin:.35rem 0 .45rem;letter-spacing:-.01em}
.gl-h em{position:relative;font-style:italic;white-space:nowrap}
.gl-h em::after{content:"";position:absolute;left:-3%;right:-3%;bottom:.06em;height:.34em;z-index:-1;border-radius:3px;
background:linear-gradient(90deg,rgba(242,100,58,.22),rgba(224,161,6,.22));transform-origin:left;animation:gl-mark 1s .3s var(--ease) backwards}
@keyframes gl-mark{from{transform:scaleX(0)}}
.gl-h{position:relative;z-index:0}
.gl-p{color:var(--muted);font-size:.98rem;line-height:1.65;max-width:46rem;margin:0}
.gl-cards{display:grid;gap:.75rem;margin:.3rem 0 1rem}
.gl-card{position:relative;padding:1rem 1.05rem .95rem;border-radius:18px;background:var(--card);border:1px solid var(--line);overflow:hidden;
box-shadow:0 1px 0 #fff inset,0 10px 30px -22px rgba(60,40,20,.4);animation:gl-rise .7s var(--ease) backwards;
transition:transform .4s var(--ease),box-shadow .4s,border-color .4s}
.gl-card:hover{transform:translateY(-3px) rotate(-.3deg);box-shadow:0 1px 0 #fff inset,0 24px 44px -26px rgba(60,40,20,.5);border-color:var(--line2)}
.gl-card .k{font-size:.68rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600}
.gl-card .v{font-family:var(--mono);font-size:1.55rem;color:var(--ink);margin-top:.3rem;letter-spacing:-.03em}
.gl-card.hl{background:linear-gradient(160deg,#fffdf9 40%,#f1faf8)}
.gl-card.hl .v{color:var(--teal)}
.gl-card .bar{position:absolute;left:0;bottom:0;height:3px;background:linear-gradient(90deg,var(--coral),var(--amber),var(--teal));transition:width .8s var(--ease)}
.gl-card .spark{position:absolute;right:12px;top:12px;width:8px;height:8px;border-radius:50%;background:var(--teal);opacity:.0}
.gl-card.hl .spark{opacity:1;animation:gl-ping 2s infinite}
@keyframes gl-ping{0%{box-shadow:0 0 0 0 rgba(15,155,142,.5)}80%,100%{box-shadow:0 0 0 10px rgba(15,155,142,0)}}
.gl-live{display:inline-flex;align-items:center;gap:.55rem;font-size:.8rem;font-weight:500;color:var(--ink);padding:.42rem .85rem;border-radius:999px;background:var(--card);
border:1px solid var(--line2);position:relative;overflow:hidden}
.gl-live::after{content:"";position:absolute;inset:0;background:linear-gradient(100deg,transparent 30%,rgba(242,100,58,.18) 50%,transparent 70%);animation:gl-scan 1.3s linear infinite}
@keyframes gl-scan{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
.gl-live i{width:8px;height:8px;border-radius:50%;background:var(--coral);animation:gl-ping 1.4s infinite}
.gl-idle{display:inline-flex;align-items:center;gap:.5rem;font-size:.8rem;color:var(--muted);padding:.42rem .85rem;border-radius:999px;border:1px dashed var(--line2)}
.gl-idle i{width:8px;height:8px;border-radius:50%;background:var(--teal)}
.gl-note{color:var(--muted);font-size:.86rem;line-height:1.6;border-left:2px solid var(--coral);padding:.15rem 0 .15rem .8rem;margin:.6rem 0}
.gl-legend{display:flex;flex-wrap:wrap;gap:1.1rem;font-size:.78rem;color:var(--muted);margin:.2rem 0 .5rem}
.gl-legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:.4rem;vertical-align:-1px}
.gl-foot{margin-top:3.5rem;padding:1.6rem 0 .6rem;border-top:1px solid var(--line2);display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:.8rem;color:var(--muted);font-size:.85rem}
.gl-foot b{font-family:var(--serif);font-weight:400;font-size:1.4rem;color:var(--ink)}
.gl-foot a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--coral);transition:color .3s}
.gl-foot a:hover{color:var(--coral)}
/* newer Streamlit keeps the chosen options on one line and hides the rest: let them wrap */
[data-testid="stMultiSelectTagsContainer"]{flex-wrap:wrap!important;height:auto!important;overflow:visible!important;mask-image:none!important}
[data-testid="stMultiSelect"] div:has([data-testid="stMultiSelectTagsContainer"]){height:auto!important;max-height:none!important}
[data-testid="stMultiSelect"] [data-tag] *{color:#0b6e65!important}
/* phones: two cards per row so numbers stay whole */
@media (max-width:640px){.gl-cards{grid-template-columns:repeat(2,minmax(0,1fr))!important}.gl-card .v{font-size:1.3rem;white-space:nowrap}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
"""

HERE = os.path.dirname(os.path.abspath(__file__))


def esc(s):
    return html.escape(str(s))


def hero_html(stats):
    """stats: (number, label, decimals, prefix, suffix). The page counts the numbers up when it loads."""
    cells = "".join(
        f'<div class="stat"><b data-count="{n}" data-dec="{dec}" data-pre="{esc(pre)}" data-suf="{esc(suf)}">{esc(pre)}0{esc(suf)}</b>'
        f'<span>{esc(label)}</span></div>' for n, label, dec, pre, suf in stats)
    with open(os.path.join(HERE, "hero.html"), encoding="utf-8") as f:
        return f.read().replace("__STATS__", cells)


def section(eyebrow, title, text, accent=None):
    t = esc(title)
    if accent and accent in title:
        t = t.replace(esc(accent), f"<em>{esc(accent)}</em>", 1)
    return (f'<div class="gl-sec"><div class="gl-eyebrow">{esc(eyebrow)}</div><div class="gl-h">{t}</div>'
            f'<p class="gl-p">{esc(text)}</p></div>')


def cards(items, cols=4):
    """items: (label, value, highlight, progress 0..1 or None)."""
    out = []
    for i, it in enumerate(items):
        label, value, hl = it[0], it[1], (it[2] if len(it) > 2 else False)
        prog = it[3] if len(it) > 3 else None
        bar = f'<div class="bar" style="width:{max(0, min(1, prog)) * 100:.1f}%"></div>' if prog is not None else ""
        out.append(f'<div class="gl-card{" hl" if hl else ""}" style="animation-delay:{i * 0.07:.2f}s"><span class="spark"></span>'
                   f'<div class="k">{esc(label)}</div><div class="v">{esc(value)}</div>{bar}</div>')
    return f'<div class="gl-cards" style="grid-template-columns:repeat({cols},minmax(0,1fr))">{"".join(out)}</div>'


def status(live, text):
    if live:
        return f'<span class="gl-live"><i></i>{esc(text)}</span>'
    return f'<span class="gl-idle"><i></i>{esc(text)}</span>'


def legend():
    return ('<div class="gl-legend"><span><i style="background:#f2643a"></i>class A</span>'
            '<span><i style="background:#0f9b8e"></i>class B</span>'
            '<span><i style="background:#fffdf9;border:1.5px solid #44403c"></i>held-out test point</span>'
            '<span><i style="background:#1c1917;border-radius:1px;height:2px;width:14px;vertical-align:3px"></i>decision boundary</span></div>')


def note(text):
    return f'<p class="gl-note">{esc(text)}</p>'


def footer():
    return ('<div class="gl-foot"><span><b>GradLab</b> &nbsp;· neural networks from first principles, by Priyanshi Misra</span>'
            '<span><a href="https://github.com/ps-devworks/gradlab" target="_blank">Read the source on GitHub →</a></span></div>')
