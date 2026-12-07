"""
HeartCare AI - Heart Disease Risk Check (Streamlit website)

Run:  streamlit run app.py
Needs these files in the same folder (made by the notebook):
    heart_model.pkl, feature_columns.pkl, metrics.json
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# 1. PAGE SETUP
# ---------------------------------------------------------------
st.set_page_config(
    page_title="HeartCare AI | Heart Disease Risk Check",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = Path(__file__).parent
PAGES = ["Home", "Risk Check", "Model Performance", "About"]


def html(text):
    """Show HTML. Leading spaces are removed so Markdown does not treat it as code."""
    st.markdown("\n".join(line.strip() for line in text.splitlines()), unsafe_allow_html=True)


# ---------------------------------------------------------------
# 2. STYLE (CSS) - this makes it look like a real website
# ---------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: #f8fafc; }

/* hide default Streamlit parts */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
.block-container { padding-top: 1rem; padding-bottom: 0; max-width: 1180px; }

/* ---------- navbar ---------- */
.brand { display:flex; align-items:center; gap:10px; padding:6px 0; }
.brand-logo { width:40px; height:40px; border-radius:12px; display:flex; align-items:center;
  justify-content:center; font-size:20px; background:linear-gradient(135deg,#ef4444,#b91c1c);
  box-shadow:0 6px 16px rgba(239,68,68,.35); }
.brand-name { font-size:21px; font-weight:800; color:#0f172a; letter-spacing:-.3px; }
.brand-name .ai { color:#ef4444; }

div[data-testid="stRadio"] { display:flex; justify-content:flex-end; }
div[data-testid="stRadio"] > label { display:none; }
div[data-testid="stRadio"] div[role="radiogroup"] { gap:4px; justify-content:flex-end; flex-wrap:nowrap; }
/* nav items (new + old Streamlit versions) */
div[data-testid="stRadio"] label[data-testid="stRadioOption"],
div[data-testid="stRadio"] label[data-baseweb="radio"] {
  padding:8px 18px; border-radius:999px; cursor:pointer; margin:0; transition:.15s; }
/* hide the round radio dot */
div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child,
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child { display:none; }
div[data-testid="stRadio"] label p { font-weight:600; color:#475569; font-size:15px; margin:0; }
div[data-testid="stRadio"] label[data-testid="stRadioOption"]:hover,
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover { background:#f1f5f9; }
div[data-testid="stRadio"] label[data-selected="true"],
div[data-testid="stRadio"] label:has(input:checked) { background:#fee2e2; }
div[data-testid="stRadio"] label[data-selected="true"] p,
div[data-testid="stRadio"] label:has(input:checked) p { color:#b91c1c; }
.nav-line { height:1px; background:#e2e8f0; margin:6px 0 22px 0; }

/* ---------- hero ---------- */
.hero { background:linear-gradient(135deg,#0f172a 0%,#1e293b 55%,#7f1d1d 130%); border-radius:24px;
  padding:64px 56px; color:white; position:relative; overflow:hidden;
  box-shadow:0 20px 40px rgba(15,23,42,.25); }
.hero:after { content:"❤"; position:absolute; right:40px; top:10px; font-size:260px; opacity:.07; }
.pill { display:inline-block; background:rgba(239,68,68,.18); color:#fecaca; border:1px solid rgba(239,68,68,.4);
  padding:6px 14px; border-radius:999px; font-size:13px; font-weight:600; margin-bottom:18px; }
.hero h1 { font-size:50px; line-height:1.1; font-weight:800; margin:0 0 16px 0; letter-spacing:-1px; color:white; }
.hero h1 .hl { color:#f87171; }
.hero p { font-size:18px; color:#cbd5e1; max-width:560px; margin:0; line-height:1.6; }

/* ---------- stats / cards ---------- */
.stat { background:white; border:1px solid #e2e8f0; border-radius:18px; padding:22px; text-align:center;
  box-shadow:0 2px 8px rgba(15,23,42,.04); }
.stat .num { font-size:32px; font-weight:800; color:#0f172a; }
.stat .lbl { font-size:13px; color:#64748b; font-weight:500; margin-top:2px; }
.card { background:white; border:1px solid #e2e8f0; border-radius:18px; padding:26px; height:100%;
  box-shadow:0 2px 8px rgba(15,23,42,.04); transition:.2s; }
.card:hover { transform:translateY(-4px); box-shadow:0 14px 28px rgba(15,23,42,.10); }
.card .ic { width:46px; height:46px; border-radius:14px; background:#fee2e2; display:flex;
  align-items:center; justify-content:center; font-size:22px; margin-bottom:14px; }
.card h4 { margin:0 0 6px 0; font-size:18px; font-weight:700; color:#0f172a; }
.card p { margin:0; color:#64748b; font-size:14.5px; line-height:1.6; }
.section-title { font-size:30px; font-weight:800; color:#0f172a; letter-spacing:-.5px; margin:42px 0 4px 0; }
.section-sub { color:#64748b; font-size:16px; margin-bottom:22px; }
.page-title { font-size:34px; font-weight:800; color:#0f172a; letter-spacing:-.6px; margin:4px 0 4px 0; }
.step-num { width:34px; height:34px; border-radius:50%; background:#ef4444; color:white; display:flex;
  align-items:center; justify-content:center; font-weight:700; margin-bottom:12px; }

/* ---------- form ---------- */
div[data-testid="stForm"] { background:white; border:1px solid #e2e8f0; border-radius:20px; padding:28px;
  box-shadow:0 2px 10px rgba(15,23,42,.05); }
.form-head { font-size:15px; font-weight:700; color:#b91c1c; text-transform:uppercase; letter-spacing:.8px;
  margin:6px 0 10px 0; }
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
  background:linear-gradient(135deg,#ef4444,#dc2626); color:white; border:none; border-radius:12px;
  padding:12px 28px; font-weight:700; font-size:16px; box-shadow:0 8px 18px rgba(239,68,68,.35); transition:.15s; }
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
  transform:translateY(-2px); box-shadow:0 12px 24px rgba(239,68,68,.45); color:white; border:none; }
.stButton > button p, div[data-testid="stFormSubmitButton"] > button p { color:white; }

/* ---------- result ---------- */
.result { background:white; border:1px solid #e2e8f0; border-radius:22px; padding:30px; text-align:center;
  box-shadow:0 14px 30px rgba(15,23,42,.08); }
.badge { display:inline-block; padding:7px 18px; border-radius:999px; font-weight:700; font-size:15px; }
.factor { margin:10px 0; }
.factor .row { display:flex; justify-content:space-between; font-size:14px; color:#334155; font-weight:500; }
.bar-bg { height:8px; background:#f1f5f9; border-radius:99px; margin-top:5px; overflow:hidden; }
.bar { height:8px; border-radius:99px; }
.note { background:#fffbeb; border:1px solid #fde68a; color:#92400e; border-radius:14px; padding:14px 18px;
  font-size:14px; margin-top:18px; }

/* ---------- footer ---------- */
.footer { margin-top:60px; background:#0f172a; color:#94a3b8; padding:34px 40px; border-radius:24px 24px 0 0;
  font-size:14px; text-align:center; line-height:1.7; }
.footer b { color:white; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------
# 3. LOAD MODEL
# ---------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = joblib.load(BASE / "heart_model.pkl")
    columns = joblib.load(BASE / "feature_columns.pkl")
    metrics = json.load(open(BASE / "metrics.json"))
    return model, columns, metrics


try:
    model, FEATURES, METRICS = load_assets()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook first so it creates heart_model.pkl, "
             "feature_columns.pkl and metrics.json in this folder.")
    st.stop()

# Friendly names: which model columns belong to which input
GROUPS = {
    "Age": ["age"],
    "Sex": ["sex"],
    "Resting blood pressure": ["trestbps"],
    "Cholesterol": ["chol", "chol_age_ratio"],
    "Fasting blood sugar": ["fbs"],
    "Max heart rate": ["thalach", "hr_reserve"],
    "Exercise angina": ["exang", "exang_oldpeak"],
    "ST depression (oldpeak)": ["oldpeak"],
    "Major vessels (ca)": ["ca", "ca_any"],
    "Chest pain type": ["cp_1", "cp_2", "cp_3", "cp0"],
    "Resting ECG": ["restecg_1", "restecg_2"],
    "ST slope": ["slope_1", "slope_2"],
    "Thalassemia (thal)": ["thal_2", "thal_3"],
}


def make_row(v):
    """Turn the form values into the same 23 columns used in training."""
    caps = METRICS["caps"]
    chol = min(max(v["chol"], caps["chol"][0]), caps["chol"][1])
    bp = min(max(v["trestbps"], caps["trestbps"][0]), caps["trestbps"][1])
    old = min(max(v["oldpeak"], caps["oldpeak"][0]), caps["oldpeak"][1])
    row = {
        "age": v["age"], "sex": v["sex"], "trestbps": bp, "chol": chol, "fbs": v["fbs"],
        "thalach": v["thalach"], "exang": v["exang"], "oldpeak": old, "ca": v["ca"],
        "cp_1": int(v["cp"] == 1), "cp_2": int(v["cp"] == 2), "cp_3": int(v["cp"] == 3),
        "restecg_1": int(v["restecg"] == 1), "restecg_2": int(v["restecg"] == 2),
        "slope_1": int(v["slope"] == 1), "slope_2": int(v["slope"] == 2),
        "thal_2": int(v["thal"] == 2), "thal_3": int(v["thal"] == 3),
        "hr_reserve": (220 - v["age"]) - v["thalach"],
        "chol_age_ratio": chol / v["age"],
        "cp0": int(v["cp"] == 0),
        "exang_oldpeak": v["exang"] * old,
        "ca_any": int(v["ca"] > 0),
    }
    return pd.DataFrame([row])[FEATURES]


def predict(v):
    X = make_row(v)
    prob = float(model.predict_proba(X)[0, 1])
    # How much each input pushed the score up or down compared with an average patient
    z = model.named_steps["scaler"].transform(X)[0]
    coef = model.named_steps["model"].coef_[0]
    contrib = pd.Series(z * coef, index=FEATURES)
    grouped = {name: float(contrib[cols].sum()) for name, cols in GROUPS.items()}
    return prob, grouped


def risk_level(p):
    if p < 0.30:
        return "Low risk", "#16a34a", "#dcfce7"
    if p < 0.50:
        return "Moderate risk", "#d97706", "#fef3c7"
    return "High risk", "#dc2626", "#fee2e2"


def gauge(p):
    label, color, _ = risk_level(p)
    arc = 251.33
    dash = p * arc
    return f"""
    <svg viewBox="0 0 200 125" width="290">
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#e5e7eb" stroke-width="16" stroke-linecap="round"/>
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16"
            stroke-linecap="round" stroke-dasharray="{dash:.1f} 400"/>
      <text x="100" y="90" text-anchor="middle" font-size="36" font-weight="800" fill="#0f172a">{p*100:.0f}%</text>
      <text x="100" y="110" text-anchor="middle" font-size="11" fill="#64748b">estimated risk score</text>
    </svg>"""


# ---------------------------------------------------------------
# 4. NAVBAR
# ---------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"


def go(page):
    st.session_state.page = page


c1, c2 = st.columns([1.3, 2.7], vertical_alignment="center")
with c1:
    html("""
    <div class="brand"><div class="brand-logo">❤️</div>
    <div class="brand-name">HeartCare<span class="ai">AI</span></div></div>""")
with c2:
    st.radio("Menu", PAGES, key="page", horizontal=True, label_visibility="collapsed")
html('<div class="nav-line"></div>')

page = st.session_state.page


# ---------------------------------------------------------------
# 5. PAGES
# ---------------------------------------------------------------
def page_home():
    html("""
    <div class="hero">
      <div class="pill">🩺 AI-powered heart health screening</div>
      <h1>Check your heart risk in <span class="hl">under a minute</span></h1>
      <p>Enter a few simple medical details and our machine learning model gives an
      instant risk estimate, with the factors that affected it.</p>
    </div>""")
    st.write("")
    st.button("Start Risk Check  →", on_click=go, args=("Risk Check",))

    acc = METRICS["cv_accuracy"] * 100
    html(f"""
    <div class="section-title">Why trust the model?</div>
    <div class="section-sub">Tested many times on real patient records, not just once.</div>""")
    s = st.columns(4)
    stats = [(f"{acc:.1f}%", "Accuracy (repeated CV)"),
             (f"{METRICS['recall']*100:.0f}%", "Of sick patients found (recall)"),
             (f"{METRICS['roc_auc']:.2f}", "ROC-AUC score"),
             (f"{METRICS['n_patients']}", "Patient records used")]
    for col, (n, l) in zip(s, stats):
        col.markdown(f'<div class="stat"><div class="num">{n}</div><div class="lbl">{l}</div></div>',
                     unsafe_allow_html=True)

    html("""
    <div class="section-title">How it works</div>
    <div class="section-sub">Three simple steps.</div>""")
    h = st.columns(3)
    steps = [("1", "Enter your details", "Age, blood pressure, cholesterol, heart rate and a few test results."),
             ("2", "Model checks the pattern", "A tuned Logistic Regression compares you with 302 real patient records."),
             ("3", "Get your result", "See a risk score, a risk level and the top factors that raised or lowered it.")]
    for col, (n, t, d) in zip(h, steps):
        col.markdown(f'<div class="card"><div class="step-num">{n}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)

    html("""
    <div class="section-title">What makes it better</div>
    <div class="section-sub">Improvements made in this version.</div>""")
    f = st.columns(3)
    feats = [("🧹", "Cleaner data", "Invalid values in the dataset were found and fixed before training."),
             ("🧠", "Smarter features", "New features combine angina, ST depression and vessel results."),
             ("🎯", "High recall", "The model is tuned to catch sick patients, because a missed case costs more than a false alarm.")]
    for col, (i, t, d) in zip(f, feats):
        col.markdown(f'<div class="card"><div class="ic">{i}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)


def page_check():
    html('<div class="page-title">Heart Risk Check</div>'
         '<div class="section-sub">Fill in the details below. Values are never stored.</div>')

    yn = {"No": 0, "Yes": 1}
    with st.form("patient_form"):
        html('<div class="form-head">👤 Personal details</div>')
        a, b, c = st.columns(3)
        age = a.number_input("Age (years)", 20, 90, 55)
        sex = b.selectbox("Sex", ["Male", "Female"])
        fbs = c.selectbox("Fasting blood sugar above 120 mg/dl?", ["No", "Yes"])

        html('<div class="form-head">🩸 Vitals and blood tests</div>')
        a, b, c = st.columns(3)
        trestbps = a.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
        chol = b.number_input("Cholesterol (mg/dl)", 100, 600, 240)
        thalach = c.number_input("Maximum heart rate achieved", 60, 220, 150)

        html('<div class="form-head">📈 ECG and exercise test</div>')
        a, b, c = st.columns(3)
        cp = a.selectbox("Chest pain type", [0, 1, 2, 3], index=0,
                         format_func=lambda x: f"Type {x}",
                         help="Chest pain code used in the dataset (0 to 3).")
        restecg = b.selectbox("Resting ECG result", [0, 1, 2], index=1,
                              format_func=lambda x: f"Result {x}")
        exang = c.selectbox("Exercise induced angina", ["No", "Yes"])

        a, b, c = st.columns(3)
        oldpeak = a.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope = b.selectbox("Slope of peak exercise ST", [0, 1, 2], index=1,
                            format_func=lambda x: f"Slope {x}")
        ca = c.selectbox("Major vessels coloured (0-3)", [0, 1, 2, 3])
        a, b, c = st.columns(3)
        thal = a.selectbox("Thalassemia (thal)", [1, 2, 3], index=1,
                           format_func=lambda x: f"Type {x}")

        submitted = st.form_submit_button("🔍  Check my risk")

    if submitted:
        values = dict(age=age, sex=1 if sex == "Male" else 0, trestbps=trestbps, chol=chol,
                      fbs=yn[fbs], thalach=thalach, exang=yn[exang], oldpeak=oldpeak, ca=ca,
                      cp=cp, restecg=restecg, slope=slope, thal=thal)
        st.session_state.result = predict(values)

    if "result" in st.session_state:
        prob, grouped = st.session_state.result
        label, color, bg = risk_level(prob)
        msg = {
            "Low risk": "Your values look similar to patients without heart disease.",
            "Moderate risk": "Some values are in the borderline range. A routine check-up is a good idea.",
            "High risk": "Your values look similar to patients with heart disease. Please see a doctor for proper tests.",
        }[label]

        st.write("")
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            html(f"""
            <div class="result">
              {gauge(prob)}
              <div style="margin-top:6px"><span class="badge" style="background:{bg};color:{color}">{label}</span></div>
              <p style="color:#475569;margin:16px 0 0 0;font-size:15px;line-height:1.6">{msg}</p>
            </div>""")
        with right:
            ordered = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
            raising = [x for x in ordered if x[1] > 0.05][:4]
            lowering = [x for x in ordered[::-1] if x[1] < -0.05][:4]
            top = max([abs(v) for _, v in raising + lowering] + [0.01])

            def bars(items, col):
                out = ""
                for name, val in items:
                    w = abs(val) / top * 100
                    out += (f'<div class="factor"><div class="row"><span>{name}</span></div>'
                            f'<div class="bar-bg"><div class="bar" style="width:{w:.0f}%;background:{col}"></div></div></div>')
                return out or '<p style="color:#94a3b8;font-size:14px">No strong factors.</p>'

            html(f"""
            <div class="result" style="text-align:left">
              <h4 style="margin:0 0 4px 0;color:#0f172a">Top factors in this result</h4>
              <p style="color:#64748b;font-size:13px;margin:0 0 10px 0">Compared with an average patient.</p>
              <div style="font-weight:700;color:#dc2626;font-size:14px;margin-top:10px">⬆ Raising the risk score</div>
              {bars(raising, '#ef4444')}
              <div style="font-weight:700;color:#16a34a;font-size:14px;margin-top:16px">⬇ Lowering the risk score</div>
              {bars(lowering, '#22c55e')}
            </div>""")

        html("""<div class="note"><b>Please note:</b> this is a screening aid made from a small research dataset.
        It is <b>not</b> a medical diagnosis. Always talk to a qualified doctor about your health.</div>""")


def page_performance():
    m = METRICS
    html('<div class="page-title">Model Performance</div>'
         '<div class="section-sub">How well the model works, and how it was improved.</div>')

    cols = st.columns(5)
    items = [(f"{m['cv_accuracy']*100:.1f}%", "CV accuracy (50 tests)"),
             (f"{m['test_accuracy']*100:.1f}%", "Test accuracy"),
             (f"{m['precision']*100:.1f}%", "Precision"),
             (f"{m['recall']*100:.1f}%", "Recall"),
             (f"{m['roc_auc']:.3f}", "ROC-AUC")]
    for col, (n, l) in zip(cols, items):
        col.markdown(f'<div class="stat"><div class="num">{n}</div><div class="lbl">{l}</div></div>',
                     unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Before and after")
        st.dataframe(pd.DataFrame({
            "Version": ["Earlier notebook", "Improved model"],
            "Accuracy (repeated CV)": ["84.2%", f"{m['cv_accuracy']*100:.1f}%"],
            "What changed": ["Raw data, 17 features", "Clean data, 23 features"],
        }), hide_index=True, width="stretch")

        st.markdown("#### Confusion matrix (test set)")
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        html(f"""
        <table style="width:100%;border-collapse:separate;border-spacing:6px;text-align:center;font-size:15px">
          <tr><td></td><td style="color:#64748b">Predicted: No disease</td><td style="color:#64748b">Predicted: Disease</td></tr>
          <tr><td style="color:#64748b">Actual: No disease</td>
              <td style="background:#dcfce7;border-radius:12px;padding:18px;font-weight:800;font-size:24px;color:#166534">{tn}</td>
              <td style="background:#fee2e2;border-radius:12px;padding:18px;font-weight:800;font-size:24px;color:#991b1b">{fp}</td></tr>
          <tr><td style="color:#64748b">Actual: Disease</td>
              <td style="background:#fee2e2;border-radius:12px;padding:18px;font-weight:800;font-size:24px;color:#991b1b">{fn}</td>
              <td style="background:#dcfce7;border-radius:12px;padding:18px;font-weight:800;font-size:24px;color:#166534">{tp}</td></tr>
        </table>
        <p style="color:#64748b;font-size:13px">Only {fn} sick patients were missed out of {fn + tp}.</p>""")

    with right:
        st.markdown("#### What the model looks at")
        coef = pd.Series(model.named_steps["model"].coef_[0], index=FEATURES)
        grouped = pd.Series({k: coef[v].abs().sum() for k, v in GROUPS.items()}).sort_values()
        st.bar_chart(grouped, horizontal=True, color="#ef4444", height=430)
        st.caption("Longer bar = the model relies on that input more.")

    html("""<div class="note" style="background:#eff6ff;border-color:#bfdbfe;color:#1e40af">
    <b>Honest note:</b> with only 302 patients, about 85-86% is a realistic limit for this dataset.
    Going far above this on a small test set usually means luck or data leakage, not a better model.</div>""")


def page_about():
    html('<div class="page-title">About this project</div>'
         '<div class="section-sub">A machine learning capstone project for heart disease screening.</div>')
    a, b = st.columns(2, gap="large")
    a.markdown("""
<div class="card"><h4>📚 Dataset</h4>
<p>Heart Disease UCI dataset: 303 patient records (302 after removing one duplicate) with 13 medical
inputs. The target is 1 for heart disease and 0 for no disease.</p></div>""", unsafe_allow_html=True)
    b.markdown("""
<div class="card"><h4>⚙️ Model</h4>
<p>Logistic Regression with StandardScaler inside one pipeline. 23 features, including 5 engineered ones.
Checked with 5-fold cross-validation repeated 10 times.</p></div>""", unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2, gap="large")
    a.markdown("""
<div class="card"><h4>⚠️ Limitations</h4>
<p>Small dataset, from a few hospitals only. It may not work well for every population.
Some inputs (vessels, thal) need hospital tests.</p></div>""", unsafe_allow_html=True)
    b.markdown("""
<div class="card"><h4>🩺 Medical disclaimer</h4>
<p>This website is for learning and screening support only. It does not replace a doctor.
In an emergency, contact your local emergency number right away.</p></div>""", unsafe_allow_html=True)


{"Home": page_home, "Risk Check": page_check,
 "Model Performance": page_performance, "About": page_about}[page]()

# ---------------------------------------------------------------
# 6. FOOTER
# ---------------------------------------------------------------
html("""
<div class="footer"><b>HeartCare AI</b><br>
Machine Learning Capstone Project · Built with Python, scikit-learn and Streamlit<br>
For education only. Not a medical diagnosis.</div>""")
