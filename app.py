"""
app.py - SMS Smishing Detector FINAL demo (Streamlit, Charcoal Amber design).

Run from inside this folder:
    py -3.10 -m streamlit run app.py
(or double-click Run_SMS_Smishing_Detector.bat)

The screen is one full-width dashboard, everything visible at a glance:
  header -> dataset stats -> SMS checker + verdict -> dataset donut,
  model comparison, confusion matrix -> model table -> top words ->
  error analysis -> how it works / dataset / imbalance notes.

The trained model and every number on screen come from
model/best_model.joblib and model/results.json (created by train_model.py).
Nothing is hard-coded from imagination; if the model is re-trained, the
dashboard updates itself from results.json.
"""

import html
import json
import re
from pathlib import Path

import joblib
import streamlit as st

from features import EMAIL_RE, PHONE_RE, SUSPICIOUS_WORDS, URL_RE

BASE = Path(__file__).resolve().parent
LABELS = ["ham", "spam", "smishing"]

# Extra danger words we highlight in the analysed SMS, on top of the
# SUSPICIOUS_WORDS list from features.py (e.g. "your card is locked").
EXTRA_HIGHLIGHT_WORDS = [
    "locked", "unlock", "update", "security", "details", "blocked",
    "verify", "verification", "otp", "pin", "cvv", "debit", "credit",
]
HIGHLIGHT_WORDS = sorted(set(SUSPICIOUS_WORDS + EXTRA_HIGHLIGHT_WORDS),
                         key=len, reverse=True)

# Colour + wording for each class. Green = safe, amber = ads, red = fraud.
CLASS_STYLE = {
    "ham": {
        "title": "HAM — Safe Message", "risk": "SAFE",
        "color": "#35c759", "dark": "#14532d",
        "bg": "linear-gradient(135deg, rgba(53,199,89,.20), rgba(53,199,89,.05))",
        "line": "This looks like a normal, genuine message.",
    },
    "spam": {
        "title": "SPAM — Advertising", "risk": "CAUTION",
        "color": "#ffb02e", "dark": "#7a4d00",
        "bg": "linear-gradient(135deg, rgba(255,176,46,.20), rgba(255,176,46,.05))",
        "line": "This looks like unwanted advertising / promotion. "
                "Do not reply or buy anything from it.",
    },
    "smishing": {
        "title": "SMISHING — Fraud Danger!", "risk": "DANGER",
        "color": "#ff5252", "dark": "#7f1d1d",
        "bg": "linear-gradient(135deg, rgba(255,82,82,.22), rgba(255,82,82,.06))",
        "line": "This looks like a fraud SMS. Do NOT click any link and "
                "do NOT share bank details or OTP codes.",
    },
}

st.set_page_config(page_title="SMS Smishing Detector",
                   page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ styling
# Charcoal background, amber accents, glass cards. One <style> block keeps
# the whole dashboard in the approved Design 5 look.
st.markdown("""
<style>
  .stApp { background: radial-gradient(1200px 600px at 85% -10%, #3a2a10 0%, #171208 55%) fixed, #171208; }
  .block-container { padding: 1rem 1.4rem 1rem 1.4rem; max-width: 100%; }
  [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stSidebar"], #MainMenu, footer { display: none !important; }
  [data-testid="stAppHeader"], [data-testid="stHeader"] {
    background: transparent !important; height: 0 !important;
    min-height: 0 !important; visibility: hidden; }
  .stApp, .stApp p, .stApp li, .stApp span, .stApp div { color: #f3e7cf; }
  h1, h2, h3 { color: #fdf6e3 !important; }

  /* every bordered Streamlit container becomes a glass card */
  [data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(160deg, rgba(255,176,46,.07), rgba(255,255,255,.02));
    border: 1px solid #4a3818 !important; border-radius: 16px;
    box-shadow: 0 6px 24px rgba(0,0,0,.45); padding: .4rem .6rem;
  }

  .header-band {
    background: linear-gradient(100deg, #241a0c 0%, #33240f 55%, #5a3d12 100%);
    border: 1px solid #6b4d1a; border-radius: 18px;
    padding: 22px 30px; margin-bottom: 14px;
    display: flex; align-items: center; gap: 22px;
    box-shadow: 0 10px 30px rgba(0,0,0,.5);
  }
  .shield-badge {
    background: linear-gradient(145deg, #ffc14d, #f59e0b);
    border-radius: 16px; width: 74px; height: 74px; flex: 0 0 74px;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 0 26px rgba(245,158,11,.55);
  }
  .design-pill {
    display: inline-block; border: 1px solid #b97f1e; color: #ffb02e;
    border-radius: 999px; padding: 3px 14px; font-size: .78rem;
    font-weight: 800; letter-spacing: 2px; margin-bottom: 8px;
  }
  .header-band h1 { margin: 0; font-size: 2.6rem; letter-spacing: .5px; line-height: 1.05; }
  .header-band h1 .amber { color: #ffb02e; }
  .header-band p { margin: 6px 0 0 0; font-size: 1.02rem; color: #e8d5ae; }
  .header-acc { margin-left: auto; text-align: right; }
  .header-acc .big { font-size: 2.7rem; font-weight: 900; color: #ffb02e; line-height: 1; }
  .header-acc .small { color: #e8d5ae; font-size: .95rem; margin-top: 4px; }

  .stat-card {
    background: linear-gradient(165deg, #2b2010, #1e170b);
    border: 1px solid #4a3818; border-top: 4px solid #f59e0b;
    border-radius: 14px; padding: 14px 10px 12px; text-align: center;
    box-shadow: 0 6px 18px rgba(0,0,0,.45); height: 100%;
  }
  .stat-card .ico { color: #ffb02e; font-size: 1.05rem; }
  .stat-card .num { font-size: 1.85rem; font-weight: 900; color: #fdf6e3; line-height: 1.15; }
  .stat-card .lbl { font-size: .88rem; color: #cdb287; font-weight: 700; }

  .panel-title { font-size: 1.12rem; font-weight: 900; letter-spacing: 1.5px;
                 color: #fdf6e3; margin: 2px 0 10px 0; }
  .panel-title .ico { color: #ffb02e; }
  .muted { color: #cdb287; font-size: .96rem; }

  /* buttons: dark glass with amber border; primary = filled amber */
  .stButton > button {
    background: #2b2010; color: #f3e7cf; border: 1px solid #6b4d1a;
    border-radius: 12px; font-weight: 800; padding: .55rem .8rem;
    transition: all .15s ease;
  }
  .stButton > button:hover { border-color: #ffb02e; color: #ffb02e;
                             box-shadow: 0 0 14px rgba(245,158,11,.35); }
  .stButton > button[kind="primary"] {
    background: linear-gradient(145deg, #ffc14d, #f59e0b); color: #241a05;
    border: none; font-size: 1.08rem; padding: .7rem .8rem;
    box-shadow: 0 6px 20px rgba(245,158,11,.45);
  }
  .stButton > button[kind="primary"]:hover { color: #000; filter: brightness(1.07); }

  /* the SMS typing box */
  .stTextArea textarea {
    background: #171208 !important; color: #fdf6e3 !important;
    border: 1px solid #6b4d1a !important; border-radius: 12px !important;
    font-size: 1.05rem !important; line-height: 1.5 !important;
  }
  .stTextArea textarea:focus { border-color: #ffb02e !important;
    box-shadow: 0 0 0 2px rgba(245,158,11,.35) !important; }

  .tip-box { background: rgba(245,158,11,.10); border: 1px solid #6b4d1a;
             border-radius: 12px; padding: 12px 16px; font-size: .97rem; }
  .tip-box b { color: #ffb02e; }

  .verdict { border-radius: 16px; padding: 20px 24px; border: 2px solid; }
  .verdict .big { font-size: 2rem; font-weight: 900; line-height: 1.15; }
  .verdict .sub { font-size: 1.02rem; margin-top: 6px; color: #f3e7cf; }
  .risk-pill { float: right; color: #fff; font-weight: 900; letter-spacing: 1.5px;
               border-radius: 999px; padding: 5px 18px; font-size: .92rem; }
  .conf-label { letter-spacing: 2px; font-size: .82rem; font-weight: 800;
                color: #cdb287; margin-top: 16px; }
  .conf-big { float: right; font-size: 1.9rem; font-weight: 900; color: #fdf6e3;
              margin-top: -8px; }
  .meter { clear: both; background: rgba(0,0,0,.55); border-radius: 999px;
           height: 16px; overflow: hidden; margin-top: 8px; }
  .meter-fill { height: 100%; border-radius: 999px;
                animation: grow 1s ease-out; }
  @keyframes grow { from { width: 0; } }

  .analysed { background: rgba(0,0,0,.35); border: 1px solid #4a3818;
              border-radius: 12px; padding: 14px 18px; margin-top: 14px;
              font-size: 1.05rem; line-height: 1.65; word-wrap: break-word; }
  .analysed .cap { letter-spacing: 1.5px; font-size: .78rem; font-weight: 800;
                   color: #cdb287; margin-bottom: 6px; }
  mark.hl { background: rgba(255,82,82,.45); color: #fff; border-radius: 5px;
            padding: 0 5px; font-weight: 800; }

  .chip { display: inline-block; border: 1px solid #6b4d1a; background: #241a0c;
          color: #e8d5ae; border-radius: 999px; padding: 4px 14px;
          margin: 10px 6px 2px 0; font-size: .92rem; font-weight: 700; }
  .chip.bad { border-color: #ff5252; color: #ff8a80; background: rgba(255,82,82,.12); }
  .chip b { color: #ffb02e; }
  .chip.bad b { color: #ff5252; }

  .conf-row { display: flex; align-items: center; gap: 12px; margin: 7px 0; }
  .conf-row .name { width: 96px; font-weight: 800; }
  .conf-bar { flex: 1; background: rgba(0,0,0,.55); border-radius: 999px;
              height: 17px; overflow: hidden; }
  .conf-fill { height: 100%; border-radius: 999px; animation: grow 1s ease-out; }
  .conf-row .pct { width: 66px; text-align: right; font-weight: 800; }

  .acc-row { display: flex; align-items: center; gap: 12px; margin: 10px 0; }
  .acc-row .name { width: 190px; font-weight: 800; font-size: .98rem; }
  .best-tag { background: #f59e0b; color: #241a05; border-radius: 6px;
              padding: 0 8px; font-size: .72rem; font-weight: 900;
              letter-spacing: 1px; margin-left: 6px; }
  .acc-bar { flex: 1; background: rgba(0,0,0,.55); border-radius: 999px;
             height: 18px; overflow: hidden; }
  .acc-fill { height: 100%; border-radius: 999px;
              background: linear-gradient(90deg, #b97f1e, #ffb02e); }
  .acc-row .pct { width: 72px; text-align: right; font-weight: 900; }

  table.cmp { width: 100%; border-collapse: collapse; font-size: 1rem; }
  table.cmp th { background: #33240f; color: #ffb02e; padding: 10px;
                 text-align: center; letter-spacing: .5px; }
  table.cmp td { padding: 9px 10px; text-align: center;
                 border-bottom: 1px solid #3a2c14; color: #f3e7cf; }
  table.cmp td:first-child { text-align: left; font-weight: 800; }
  table.cmp tr.best td { background: rgba(245,158,11,.14); }

  .cm { border-collapse: separate; border-spacing: 5px; width: 100%; }
  .cm th { background: #33240f; color: #ffb02e; padding: 9px 6px;
           border-radius: 9px; font-size: .95rem; }
  .cm td { padding: 12px 6px; text-align: center; border-radius: 9px;
           font-size: 1.15rem; font-weight: 900; color: #fdf6e3; }
  .cm td .rowpct { display: block; font-size: .78rem; font-weight: 700;
                   opacity: .85; }
  .cm td.rowhead { background: #241a0c; font-size: 1rem; }

  .word-chip { display: inline-block; border: 1px solid #6b4d1a;
               background: #241a0c; border-radius: 999px;
               padding: 3px 13px; margin: 3px 4px 3px 0; font-weight: 700; }

  .err-card { border: 1px solid #4a3818; border-left: 5px solid #ff5252;
              background: rgba(0,0,0,.30); border-radius: 12px;
              padding: 13px 16px; margin-bottom: 12px; height: 100%; }
  .err-pill { display: inline-block; border-radius: 999px; padding: 1px 12px;
              font-size: .82rem; font-weight: 900; margin-right: 6px; }
  .err-card .txt { margin: 8px 0; font-size: .99rem; line-height: 1.5;
                   word-wrap: break-word; }
  .err-card .why { color: #cdb287; font-size: .93rem; }

  .legend-card { border-radius: 14px; padding: 14px 18px; border: 2px solid;
                 margin-bottom: 10px; font-size: 1.02rem; }
  .footer { color: #a98f5f; font-size: .9rem; text-align: center;
            margin-top: 18px; }
  .donut-wrap { display: flex; align-items: center; gap: 18px; }
  .donut-legend div { margin: 7px 0; font-weight: 700; font-size: 1rem; }
  .dot { display: inline-block; width: 12px; height: 12px;
         border-radius: 50%; margin-right: 8px; }
</style>
""", unsafe_allow_html=True)

SHIELD_SVG = (
    '<svg width="40" height="40" viewBox="0 0 24 24" fill="none">'
    '<path d="M12 2l8 3v6c0 5-3.4 9.4-8 11-4.6-1.6-8-6-8-11V5l8-3z" '
    'fill="#241a05"/><path d="M8.5 12l2.4 2.4L15.6 9.7" stroke="#ffc14d" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

# ------------------------------------------------------------------ loading
@st.cache_resource
def load_model():
    """Load the saved best model once (joblib file from train_model.py)."""
    return joblib.load(BASE / "model" / "best_model.joblib")


@st.cache_data
def load_results():
    """Load every number the dashboard shows (metrics, words, errors)."""
    with open(BASE / "model" / "results.json", encoding="utf-8") as f:
        return json.load(f)


results = load_results()
model = load_model()
ds = results["dataset"]
best = results["best_model"]
best_metrics = results["models"][best]


def analyse(text):
    """Predict one SMS and collect everything the result panel shows."""
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    scores = {lab: float(proba[classes.index(lab)]) for lab in LABELS}
    label = max(scores, key=scores.get)

    low = text.lower()
    digits = sum(ch.isdigit() for ch in text)
    letters = sum(ch.isalpha() for ch in text) or 1
    capitals = round(100 * sum(ch.isupper() for ch in text) / letters)
    found = [w for w in HIGHLIGHT_WORDS
             if re.search(r"\b" + re.escape(w) + r"\b", low)]
    top_for_class = [w for w in results["top_words"][label]
                     if w.split()[0] in low]

    reasons = []
    if URL_RE.search(text):
        reasons.append("Contains a link (URL)")
    if EMAIL_RE.search(text):
        reasons.append("Contains an email address")
    if PHONE_RE.search(text):
        reasons.append("Contains a phone number")
    if found:
        reasons.append("Suspicious words found: " + ", ".join(found[:6]))
    if top_for_class:
        reasons.append(f"Words the model links with {label}: "
                       + ", ".join(top_for_class[:6]))
    if not reasons:
        reasons.append("No link, email, phone number or suspicious words — "
                       "the wording matches normal messages.")

    return {
        "text": text, "label": label, "scores": scores,
        "confidence": scores[label] * 100,
        "has_url": bool(URL_RE.search(text)),
        "has_email": bool(EMAIL_RE.search(text)),
        "has_phone": bool(PHONE_RE.search(text)),
        "digits": digits, "capitals": capitals,
        "found_words": found, "reasons": reasons,
    }


def highlighted_html(text):
    """Escape the SMS, then wrap suspicious words in a red highlight."""
    safe = html.escape(text)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(w) for w in HIGHLIGHT_WORDS) + r")\b",
        re.IGNORECASE)
    return pattern.sub(r'<mark class="hl">\1</mark>', safe)


def run_check(text):
    """Analyse one SMS, remember the result and add it to recent checks."""
    result = analyse(text.strip())
    st.session_state["result"] = result
    history = st.session_state.setdefault("history", [])
    if not history or history[0]["text"] != result["text"]:
        history.insert(0, result)
    st.session_state["history"] = history[:6]


# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="header-band">
  <div class="shield-badge">{SHIELD_SVG}</div>
  <div>
    <span class="design-pill">● FINAL DESIGN — CHARCOAL AMBER</span>
    <h1>SMS <span class="amber">SMISHING</span> DETECTOR</h1>
    <p>Machine Learning Exhibition - Text Classification &nbsp;|&nbsp;
       Team Project, Superior University &nbsp;|&nbsp;
       Is the SMS safe, advertising, or fraud?</p>
  </div>
  <div class="header-acc">
    <div class="big">{best_metrics['accuracy'] * 100:.1f}%</div>
    <div class="small">Test accuracy · {best}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ stats
stats = [
    ("✉", f"{ds['total']:,}", "Total SMS in dataset"),
    ("✓", f"{ds['counts']['ham']:,}", "Ham (safe)"),
    ("📣", f"{ds['counts']['spam']:,}", "Spam (ads)"),
    ("⚠", f"{ds['counts']['smishing']:,}", "Smishing (fraud)"),
    ("🏆", best.replace("Multinomial ", ""), "Best model"),
    ("◎", f"{best_metrics['accuracy'] * 100:.1f}%", "Test accuracy"),
]
for col, (ico, num, lbl) in zip(st.columns(len(stats)), stats):
    col.markdown(f'<div class="stat-card"><div class="ico">{ico}</div>'
                 f'<div class="num">{num}</div>'
                 f'<div class="lbl">{lbl}</div></div>',
                 unsafe_allow_html=True)

st.write("")

# ------------------------------------------------------------- session state
# ?demo=ham / ?demo=spam / ?demo=smishing auto-fills and checks a sample.
demo = st.query_params.get("demo", "")
if "sms_text" not in st.session_state:
    st.session_state["sms_text"] = results["samples"].get(demo, "")
    st.session_state["result"] = None
    st.session_state["history"] = []
    if demo in LABELS:
        run_check(st.session_state["sms_text"])

# ------------------------------------------------------------- main panels
left, right = st.columns([1.05, 1.0], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">✉</span> '
                    'CHECK AN SMS</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Type or paste any SMS, or try a '
                    'real example from the dataset:</div>',
                    unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        if b1.button("● Ham example", use_container_width=True):
            st.session_state["sms_text"] = results["samples"]["ham"]
            run_check(st.session_state["sms_text"])
        if b2.button("● Spam example", use_container_width=True):
            st.session_state["sms_text"] = results["samples"]["spam"]
            run_check(st.session_state["sms_text"])
        if b3.button("● Smishing example", use_container_width=True):
            st.session_state["sms_text"] = results["samples"]["smishing"]
            run_check(st.session_state["sms_text"])

        sms = st.text_area(
            "SMS message", key="sms_text", height=132,
            label_visibility="collapsed",
            placeholder="Example: Your account is suspended. "
                        "Verify now at http://bank-verify.xyz")
        st.markdown(
            f'<div class="muted" style="font-size:.88rem;">'
            f'{len(sms)} characters &nbsp;·&nbsp; '
            f'Press Ctrl + Enter after typing, then Analyse</div>',
            unsafe_allow_html=True)

        run_col, clear_col = st.columns([3.2, 1.0])
        if run_col.button("Analyse SMS", type="primary",
                          use_container_width=True):
            if sms.strip():
                run_check(sms)
            else:
                st.warning("Please type an SMS first, or press one of the "
                           "example buttons above.")
        if clear_col.button("Clear", use_container_width=True):
            st.session_state["sms_text"] = ""
            st.session_state["result"] = None
            st.rerun()

        # Recent checks from this session; click one to load it again.
        if st.session_state.get("history"):
            st.markdown('<div class="panel-title" style="font-size:.95rem;'
                        'margin-top:14px;"><span class="ico">◷</span> '
                        'RECENT CHECKS</div>', unsafe_allow_html=True)
            for i, item in enumerate(st.session_state["history"]):
                snippet = item["text"].replace("\n", " ")[:52]
                label_txt = (f"● {item['label'].capitalize()}   {snippet}…   "
                             f"{item['confidence']:.1f}%")
                if st.button(label_txt, key=f"hist_{i}",
                             use_container_width=True):
                    st.session_state["sms_text"] = item["text"]
                    run_check(item["text"])
                    st.rerun()

        st.markdown(
            '<div class="tip-box"><b>How to test:</b> paste any real SMS '
            'from your phone, or change a few words in an example and '
            'analyse again. Green means safe, amber means advertising, '
            'red means fraud danger — never click links in a red message.'
            '</div>', unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">▤</span> '
                    'RESULT</div>', unsafe_allow_html=True)
        result = st.session_state.get("result")
        if result:
            style = CLASS_STYLE[result["label"]]
            conf = result["confidence"]
            st.markdown(f"""
            <div class="verdict" style="background:{style['bg']};
                 border-color:{style['color']};">
              <span class="risk-pill" style="background:{style['color']};">
                ● {style['risk']}</span>
              <div class="big" style="color:{style['color']};">
                {style['title']}</div>
              <div class="sub">{style['line']}</div>
              <div class="conf-label">MODEL CONFIDENCE</div>
              <div class="conf-big">{conf:.1f}%</div>
              <div class="meter"><div class="meter-fill"
                   style="width:{conf:.1f}%;background:{style['color']};">
              </div></div>
            </div>
            <div class="analysed">
              <div class="cap">ANALYSED SMS (SUSPICIOUS WORDS HIGHLIGHTED)</div>
              {highlighted_html(result['text'])}
            </div>
            """, unsafe_allow_html=True)

            def chip(name, found):
                cls = "chip bad" if found else "chip"
                word = "found" if found else "not found"
                return f'<span class="{cls}">{name}: <b>{word}</b></span>'

            st.markdown(
                chip("🔗 URL", result["has_url"])
                + chip("✉ Email", result["has_email"])
                + chip("☎ Phone number", result["has_phone"])
                + f'<span class="chip"># Digits: <b>{result["digits"]}</b></span>'
                + f'<span class="chip">A Capital letters: '
                  f'<b>{result["capitals"]}%</b></span>',
                unsafe_allow_html=True)

            st.markdown("**Confidence for each class**")
            bars = ""
            for lab in LABELS:
                pct = result["scores"][lab] * 100
                bars += (
                    f'<div class="conf-row"><div class="name">'
                    f'{lab.capitalize()}</div><div class="conf-bar">'
                    f'<div class="conf-fill" style="width:{pct:.1f}%;'
                    f'background:{CLASS_STYLE[lab]["color"]};"></div></div>'
                    f'<div class="pct">{pct:.1f}%</div></div>')
            st.markdown(bars, unsafe_allow_html=True)

            st.markdown("**Why this decision?**")
            st.markdown("\n".join(f"- {r}" for r in result["reasons"]))
        else:
            st.markdown(
                '<div class="muted" style="margin-bottom:12px;">Type an SMS '
                'on the left and press <b>Analyse SMS</b>. The result '
                'appears here with a colour warning:</div>',
                unsafe_allow_html=True)
            for lab in LABELS:
                s = CLASS_STYLE[lab]
                st.markdown(
                    f'<div class="legend-card" style="background:{s["bg"]};'
                    f'border-color:{s["color"]};">'
                    f'<b style="color:{s["color"]};">{s["title"]}</b>'
                    f' — {s["line"]}</div>', unsafe_allow_html=True)

st.write("")

# ------------------------------------------- donut / accuracy / confusion
donut_col, acc_col, cm_col = st.columns([1.0, 1.45, 1.25], gap="large")

with donut_col:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">◔</span> '
                    'DATASET MIX</div>', unsafe_allow_html=True)
        total = ds["total"]
        # SVG donut: each class is one arc of the circle.
        radius, circ = 62, 2 * 3.14159 * 62
        arcs, offset = "", 25.0  # start at the top of the circle
        legend = ""
        for lab in LABELS:
            share = ds["counts"][lab] / total
            arcs += (f'<circle cx="80" cy="80" r="{radius}" fill="none" '
                     f'stroke="{CLASS_STYLE[lab]["color"]}" stroke-width="26" '
                     f'stroke-dasharray="{share * circ:.1f} {circ:.1f}" '
                     f'stroke-dashoffset="{offset / 100 * circ:.1f}" '
                     f'transform="rotate(-90 80 80)"/>')
            offset -= share * 100
            legend += (f'<div><span class="dot" '
                       f'style="background:{CLASS_STYLE[lab]["color"]};">'
                       f'</span>{lab.capitalize()} &nbsp;'
                       f'{ds["counts"][lab]:,} · {share * 100:.1f}%</div>')
        st.markdown(f"""
        <div class="donut-wrap">
          <svg width="160" height="160" viewBox="0 0 160 160">{arcs}
            <text x="80" y="78" text-anchor="middle" fill="#fdf6e3"
                  font-size="27" font-weight="900">{total:,}</text>
            <text x="80" y="98" text-anchor="middle" fill="#cdb287"
                  font-size="12" font-weight="700">SMS total</text>
          </svg>
          <div class="donut-legend">{legend}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown('<div class="muted">Ham is 81% of the data, so the '
                    'models were trained to give the small spam and '
                    'smishing classes proper importance.</div>',
                    unsafe_allow_html=True)

with acc_col:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">▥</span> '
                    'MODEL COMPARISON (TESTED ON UNSEEN SMS)</div>',
                    unsafe_allow_html=True)
        # Bars are zoomed to 94-98% so small differences stay visible.
        ranked = sorted(results["models"].items(),
                        key=lambda kv: kv[1]["accuracy"], reverse=True)
        bars = ""
        for name, m in ranked:
            acc = m["accuracy"] * 100
            width = max(4.0, min(100.0, (acc - 94) / 4 * 100))
            tag = '<span class="best-tag">BEST</span>' if name == best else ""
            bars += (f'<div class="acc-row"><div class="name">{name}{tag}'
                     f'</div><div class="acc-bar"><div class="acc-fill" '
                     f'style="width:{width:.1f}%;"></div></div>'
                     f'<div class="pct">{acc:.2f}%</div></div>')
        st.markdown(bars, unsafe_allow_html=True)
        st.markdown('<div class="muted">Accuracy bars are zoomed to '
                    '94–98% so the small differences are visible. All 4 '
                    'models were tuned with 5-fold cross-validation; the '
                    'best model was chosen by macro F1, which is fair when '
                    'classes are imbalanced.</div>', unsafe_allow_html=True)

with cm_col:
    with st.container(border=True):
        st.markdown(f'<div class="panel-title"><span class="ico">▦</span> '
                    f'CONFUSION MATRIX — {best.upper()}</div>',
                    unsafe_allow_html=True)
        cm = results["confusion_matrix"]["matrix"]
        html_cm = ('<table class="cm"><tr><th>Real \\ Predicted</th>'
                   + "".join(f"<th>{lab.capitalize()}</th>" for lab in LABELS)
                   + "</tr>")
        for i, lab in enumerate(LABELS):
            row_total = sum(cm[i]) or 1
            html_cm += f'<tr><td class="rowhead">{lab.capitalize()}</td>'
            for j in range(3):
                val = cm[i][j]
                pct = val / row_total * 100
                if i == j:  # correct answers: green, stronger = higher %
                    bg = f"rgba(53,199,89,{0.25 + 0.65 * pct / 100:.2f})"
                elif val == 0:
                    bg = "rgba(255,255,255,.04)"
                else:       # mistakes: red, stronger = more mistakes
                    bg = f"rgba(255,82,82,{0.18 + 0.6 * pct / 100:.2f})"
                html_cm += (f'<td style="background:{bg};">{val:,}'
                            f'<span class="rowpct">{pct:.1f}%</span></td>')
            html_cm += "</tr>"
        html_cm += "</table>"
        st.markdown(html_cm, unsafe_allow_html=True)
        st.markdown('<div class="muted">Green diagonal = correct answers. '
                    'Red cells = mistakes. Spam and smishing look alike, '
                    'so they confuse each other most.</div>',
                    unsafe_allow_html=True)

st.write("")

# ------------------------------------------------------------- model table
with st.container(border=True):
    st.markdown('<div class="panel-title"><span class="ico">🏆</span> '
                'FULL RESULTS TABLE</div>', unsafe_allow_html=True)
    rows = ""
    for name, m in ranked:
        cls = ' class="best"' if name == best else ""
        tag = '<span class="best-tag">BEST</span>' if name == best else ""
        rows += (f"<tr{cls}><td>{name}{tag}</td>"
                 f"<td>{m['accuracy'] * 100:.2f}%</td>"
                 f"<td>{m['precision_macro'] * 100:.2f}%</td>"
                 f"<td>{m['recall_macro'] * 100:.2f}%</td>"
                 f"<td><b>{m['f1_macro'] * 100:.2f}%</b></td>"
                 f"<td>{m['cv_f1_macro'] * 100:.2f}%</td></tr>")
    st.markdown(
        '<table class="cmp"><tr><th>Model</th><th>Accuracy</th>'
        '<th>Precision (macro)</th><th>Recall (macro)</th>'
        '<th>F1 (macro)</th><th>CV F1</th></tr>' + rows + "</table>",
        unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------- top words
with st.container(border=True):
    st.markdown('<div class="panel-title"><span class="ico">🔎</span> '
                'EXPLAINABILITY — TOP WORDS FOR EACH CLASS</div>',
                unsafe_allow_html=True)
    for col, lab in zip(st.columns(3), LABELS):
        s = CLASS_STYLE[lab]
        chips = ""
        words = results["top_words"][lab]
        for rank, word in enumerate(words):
            # Bigger, brighter chip = stronger word for this class.
            size = 1.08 - rank * 0.025
            opacity = 1.0 - rank * 0.045
            chips += (f'<span class="word-chip" style="font-size:{size:.2f}rem;'
                      f'opacity:{opacity:.2f};color:{s["color"]};">'
                      f'{html.escape(word)}</span>')
        col.markdown(f'<b style="color:{s["color"]};">● {lab.capitalize()}'
                     f'</b><br>{chips}', unsafe_allow_html=True)
    st.markdown('<div class="muted">These are the words with the strongest '
                'weight for each class in the trained model — this is how '
                'the model explains itself.</div>', unsafe_allow_html=True)

st.write("")

# ------------------------------------------------------------------- errors
with st.container(border=True):
    st.markdown('<div class="panel-title"><span class="ico">✕</span> '
                'ERROR ANALYSIS — 10 MESSAGES THE MODEL GOT WRONG</div>',
                unsafe_allow_html=True)
    err_cols = st.columns(2)
    for idx, err in enumerate(results["errors"]):
        real_c = CLASS_STYLE[err["true"]]["color"]
        pred_c = CLASS_STYLE[err["predicted"]]["color"]
        with err_cols[idx % 2]:
            st.markdown(
                f'<div class="err-card">'
                f'<span class="err-pill" style="background:{real_c}33;'
                f'color:{real_c};border:1px solid {real_c};">'
                f'Real: {err["true"].capitalize()}</span>'
                f'<span class="err-pill" style="background:{pred_c}33;'
                f'color:{pred_c};border:1px solid {pred_c};">'
                f'Predicted: {err["predicted"].capitalize()}</span>'
                f'<div class="txt">“{html.escape(err["text"].strip())}”</div>'
                f'<div class="why"><b>Why it failed:</b> '
                f'{html.escape(err["reason"])}</div></div>',
                unsafe_allow_html=True)

st.write("")

# ------------------------------------------------------- info panels + footer
info1, info2, info3 = st.columns(3, gap="large")
with info1:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">🛡</span> '
                    'HOW IT WORKS</div>', unsafe_allow_html=True)
        st.markdown(
            "1. **Clean** the SMS text (small letters, tidy spaces)\n"
            "2. **TF-IDF** turns words + letter patterns into numbers\n"
            "3. **Hand-made features** check link / email / phone, length, "
            "digits and suspicious words\n"
            "4. The **best model** (chosen from 4 classifiers) predicts "
            "Ham, Spam or Smishing")
with info2:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">📚</span> '
                    'DATASET</div>', unsafe_allow_html=True)
        st.markdown(
            f"**{ds['name']}**\n\n{ds['authors']}  \n{ds['source']}  \n"
            f"{ds['total']:,} messages — trained on {ds['train_size']:,}, "
            f"tested on {ds['test_size']:,}.")
with info3:
    with st.container(border=True):
        st.markdown('<div class="panel-title"><span class="ico">⚖</span> '
                    'IMBALANCED DATA</div>', unsafe_allow_html=True)
        st.markdown(results["imbalance_note"])

st.markdown(
    f'<div class="footer">Dataset: {ds["name"]} — {ds["authors"]}, '
    f'{ds["source"]} &nbsp;|&nbsp; SMS Smishing Detector — ML Exhibition, '
    f'Superior University &nbsp;|&nbsp; Team: Daniyal (lead), Nadeem, '
    f'Aleena, Maham</div>', unsafe_allow_html=True)
