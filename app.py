"""
JobGuard AI — Fake Job Posting Detector
Run: streamlit run app.py
"""

import streamlit as st
import joblib, re, nltk, numpy as np
from scipy.sparse import hstack, csr_matrix
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="JobGuard AI", page_icon="🛡️",
                   layout="centered", initial_sidebar_state="collapsed")

@st.cache_resource
def setup():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
setup()

@st.cache_resource
def load_models():
    return joblib.load('best_model.pkl'), joblib.load('tfidf_vectorizer.pkl')

try:
    model, tfidf = load_models()
    model_loaded = True
except:
    model_loaded = False

sw  = set(stopwords.words('english'))
lem = WordNetLemmatizer()

def clean(text):
    text = re.sub(r'http\S+|<.*?>', '', text.lower())
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join(lem.lemmatize(w) for w in text.split() if w not in sw and len(w)>2)

def rule_based_score(title, desc, req, ben, comp, logo, qs, salary):
    """Returns extra fraud score (0.0 to 1.0) based on hard rules."""
    score = 0.0
    text  = (title + ' ' + desc + ' ' + req + ' ' + ben + ' ' + comp).lower()
    wc    = len(desc.split())

    # ── Red flag keywords ────────────────────────────────────────────────────
    fake_kw = [
        'guaranteed', 'earn fast', 'no experience', 'registration fee',
        'no qualification', 'work from home earn', 'call now', 'limited seats',
        'easy money', 'no interview', 'start immediately', 'send your details',
        'bank details', 'upfront', 'nothing to do', 'only manage',
        'laptop required', 'earn daily', 'earn weekly', 'income guaranteed',
        'no skill', 'anyone can apply', 'no degree', 'part time earn',
    ]
    hits = sum(1 for kw in fake_kw if kw in text)
    score += min(hits * 0.18, 0.55)

    # ── Very short description ────────────────────────────────────────────────
    if wc < 15:  score += 0.35
    elif wc < 30: score += 0.20

    # ── Missing all flags ─────────────────────────────────────────────────────
    missing = sum([not logo, not qs, not salary])
    if missing == 3: score += 0.25
    elif missing == 2: score += 0.12

    # ── Unrealistic salary in text ────────────────────────────────────────────
    salary_nums = re.findall(r'\d[\d,]*', text)
    for n in salary_nums:
        val = int(n.replace(',', ''))
        if val >= 300000 and not any(w in text for w in ['annual','per year','yearly','lpa']):
            score += 0.20
            break

    # ── Qualification mismatch ────────────────────────────────────────────────
    low_qual = ['12th', '10th', 'matric', 'high school', 'ssc', 'hsc', '12 pass', '10 pass']
    high_role = ['manager', 'engineer', 'analyst', 'developer', 'officer',
                 'consultant', 'executive', 'hr', 'director', 'lead']
    if any(q in text for q in low_qual) and any(r in text for r in high_role):
        score += 0.30

    # ── No company info ───────────────────────────────────────────────────────
    if not comp.strip() or len(comp.strip()) < 4:
        score += 0.15

    return min(score, 1.0)

def predict(title, desc, req, ben, comp, remote, logo, qs, salary):
    raw = ' '.join([title, comp, desc, req, ben])
    X_t = tfidf.transform([clean(raw)])
    X_n = csr_matrix([[int(remote), int(logo), int(qs),
                       len(raw.split()), len(raw),
                       1 if salary else 0,
                       raw.count('!'),
                       sum(1 for w in raw.split() if w.isupper() and len(w)>1)]])
    X   = hstack([X_t, X_n])

    ml_prob = model.predict_proba(X)[0][1] if hasattr(model,'predict_proba') else \
              1/(1+np.exp(-model.decision_function(X)[0]))

    rule_score = rule_based_score(title, desc, req, ben, comp, logo, qs, salary)

    # Blend: 55% ML model + 45% rule-based
    final_prob = 0.55 * ml_prob + 0.45 * rule_score

    # Lower threshold — flag as fake if combined score > 0.30
    p = 1 if final_prob > 0.30 else 0

    return int(p), float(final_prob)

# ─────────────────────────────────────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background: #060912 !important;
    color: #dde3f0 !important;
}

#MainMenu, footer, header, [data-testid="stToolbar"] { visibility: hidden !important; }

/* ── CENTER everything ── */
.block-container {
    max-width: 820px !important;
    padding: 0 24px 80px !important;
    margin: 0 auto !important;
}

/* ── INPUTS ── */
.stTextInput > div > div > input,
.stTextArea  > div > div > textarea {
    background: #0e1422 !important;
    border: 1.5px solid #1e2740 !important;
    border-radius: 14px !important;
    color: #dde3f0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 14px !important;
    padding: 13px 16px !important;
    transition: border-color .2s, box-shadow .2s !important;
    caret-color: #60a5fa !important;
}
.stTextInput > div > div > input:focus,
.stTextArea  > div > div > textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 4px rgba(59,130,246,.12) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder,
.stTextArea  > div > div > textarea::placeholder { color: #2d3a55 !important; }
.stTextInput label, .stTextArea label {
    color: #6b7fa8 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: .7px !important;
    text-transform: uppercase !important;
    margin-bottom: 6px !important;
}

/* ── TOGGLE ── */
.stToggle p { color: #8899bb !important; font-size: 14px !important; font-weight: 500 !important; }
[data-testid="stToggleLabel"] { gap: 12px !important; }

/* ── BUTTON ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%) !important;
    color: #fff !important; border: none !important;
    border-radius: 16px !important; padding: 18px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 15px !important; font-weight: 700 !important;
    letter-spacing: .3px !important;
    transition: filter .2s, transform .1s !important;
    box-shadow: 0 8px 32px rgba(37,99,235,.3) !important;
}
.stButton > button:hover  { filter: brightness(1.1) !important; transform: translateY(-2px) !important; }
.stButton > button:active { transform: translateY(0) !important; }
.stButton > button:disabled { opacity: .35 !important; box-shadow: none !important; }

/* ── TABS ── */
[data-baseweb="tab-list"] {
    background: #0e1422 !important;
    border-radius: 14px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1.5px solid #1e2740 !important;
    margin-bottom: 32px !important;
}
[data-baseweb="tab"] {
    border-radius: 10px !important;
    color: #4a5c80 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 24px !important;
    border: none !important;
    background: transparent !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: #1e2d4d !important;
    color: #60a5fa !important;
}
[data-baseweb="tab-highlight"] { display: none !important; }
[data-baseweb="tab-border"]    { display: none !important; }

/* ── SPINNER ── */
[data-testid="stSpinner"] p { color: #4a5c80 !important; }

/* ── COLUMNS gap fix ── */
[data-testid="column"] { padding: 0 6px !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 56px 0 40px;">

  <div style="display:inline-flex; align-items:center; gap:10px;
              background:#0e1422; border:1.5px solid #1e2740;
              border-radius:999px; padding:8px 20px; margin-bottom:28px;">
    <span style="font-size:14px;">🛡️</span>
    <span style="font-size:12px; font-weight:700; color:#3b82f6;
                 letter-spacing:1.2px; text-transform:uppercase;">JobGuard AI</span>
    <span style="width:6px;height:6px;border-radius:50%;
                 background:#22c55e;display:inline-block;
                 box-shadow:0 0 8px #22c55e;"></span>
  </div>

  <h1 style="font-size:clamp(36px,6vw,58px); font-weight:800; line-height:1.1;
             letter-spacing:-2px; color:#f0f4ff; margin-bottom:18px;">
    Is this job real<br>
    <span style="background:linear-gradient(135deg,#3b82f6,#38bdf8,#818cf8);
                 -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                 background-clip:text;">or a scam?</span>
  </h1>

  <p style="font-size:16px; color:#4a5c80; max-width:480px;
            margin:0 auto 48px; line-height:1.75; font-weight:400;">
    Paste any job posting below. Our AI analyses the text and signals
    to instantly flag fraudulent listings.
  </p>

</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["  🔍  Detect Fake Job  ", "  📊  How It Works  "])

# ═══════════════════════════════════════════════════════════
#  TAB 1 — DETECT
# ═══════════════════════════════════════════════════════════
with tab1:

    if not model_loaded:
        st.markdown("""
        <div style="background:#1a0e0e;border:1.5px solid #7f1d1d;border-radius:14px;
                    padding:20px 24px;color:#fca5a5;font-size:14px;font-weight:500;">
          ⚠️ &nbsp; Model not found. Run the Jupyter notebook first to generate
          <code style="background:#2a0e0e;padding:2px 6px;border-radius:4px;">best_model.pkl</code> and
          <code style="background:#2a0e0e;padding:2px 6px;border-radius:4px;">tfidf_vectorizer.pkl</code>.
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # ── Job Title ──
    title = st.text_input("Job Title", placeholder="e.g.  Data Analyst · Software Engineer · Marketing Manager")

    # ── Description ──
    description = st.text_area("Job Description", height=160,
        placeholder="Paste the full job description here — responsibilities, company info, what you'll do...")

    # ── Two column row ──
    c1, c2 = st.columns(2)
    with c1:
        requirements = st.text_area("Requirements", height=110,
            placeholder="Skills, experience, qualifications...")
    with c2:
        benefits = st.text_area("Benefits / Salary", height=110,
            placeholder="Pay, perks, leave, remote policy...")

    company_profile = st.text_input("Company Name / Profile",
        placeholder="Who is hiring? Company description...")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Toggles ──
    st.markdown("""
    <div style="font-size:11px;font-weight:700;color:#2d3a55;
                letter-spacing:1.2px;text-transform:uppercase;margin-bottom:14px;">
      Quick Signals
    </div>
    """, unsafe_allow_html=True)

    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1: logo      = st.toggle("Has Logo",      value=False)
    with tc2: qs        = st.toggle("Has Questions", value=False)
    with tc3: remote    = st.toggle("Remote Work",   value=False)
    with tc4: sal       = st.toggle("Salary Shown",  value=False)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # ── Analyse button ──
    btn = st.button("🔍  Analyse Job Posting", disabled=not model_loaded)

    # ── RESULT ───────────────────────────────────────────────────────────────
    if btn:
        if not title.strip() or not description.strip():
            st.markdown("""
            <div style="margin-top:20px;background:#12100e;border:1.5px solid #78350f;
                        border-radius:14px;padding:16px 20px;color:#fbbf24;font-size:14px;">
              ⚠️ &nbsp; Please enter at least a <strong>Job Title</strong> and <strong>Description</strong>.
            </div>""", unsafe_allow_html=True)
        else:
            with st.spinner("Analysing…"):
                pred, prob = predict(title, description, requirements, benefits,
                                     company_profile, remote, logo, qs, sal)

            pct  = int(prob * 100)
            conf = int(max(prob, 1-prob) * 100)
            wc   = len(description.split())
            is_fake = pred == 1

            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

            if is_fake:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#1a0a0a,#1f0e0e);
                            border:1.5px solid #7f1d1d; border-radius:20px;
                            padding:32px 36px; position:relative; overflow:hidden;">

                  <div style="position:absolute;top:-40px;right:-40px;width:160px;height:160px;
                              background:rgba(239,68,68,0.06);border-radius:50%;"></div>

                  <div style="display:flex;align-items:center;gap:14px;margin-bottom:20px;">
                    <div style="width:48px;height:48px;background:#7f1d1d;border-radius:14px;
                                display:flex;align-items:center;justify-content:center;font-size:22px;">⚠️</div>
                    <div>
                      <div style="font-size:11px;font-weight:700;color:#ef4444;
                                  letter-spacing:1.2px;text-transform:uppercase;margin-bottom:4px;">
                        Fraud Alert
                      </div>
                      <div style="font-size:24px;font-weight:800;color:#fef2f2;letter-spacing:-0.8px;">
                        This looks like a FAKE job
                      </div>
                    </div>
                  </div>

                  <p style="font-size:14px;color:#9ca3af;margin-bottom:24px;line-height:1.7;">
                    Do <strong style="color:#fca5a5;">not</strong> share personal details,
                    pay any fees, or click suspicious links from this posting.
                  </p>

                  <div style="display:flex;gap:12px;flex-wrap:wrap;">
                    <div style="background:#2a0e0e;border:1px solid #7f1d1d;border-radius:12px;
                                padding:14px 20px;flex:1;min-width:100px;text-align:center;">
                      <div style="font-size:22px;font-weight:800;color:#f87171;
                                  font-family:'Space Mono',monospace;">{pct}%</div>
                      <div style="font-size:11px;color:#6b7280;margin-top:3px;
                                  text-transform:uppercase;letter-spacing:.6px;">Fraud Risk</div>
                    </div>
                    <div style="background:#2a0e0e;border:1px solid #7f1d1d;border-radius:12px;
                                padding:14px 20px;flex:1;min-width:100px;text-align:center;">
                      <div style="font-size:22px;font-weight:800;color:#f87171;
                                  font-family:'Space Mono',monospace;">{conf}%</div>
                      <div style="font-size:11px;color:#6b7280;margin-top:3px;
                                  text-transform:uppercase;letter-spacing:.6px;">Confidence</div>
                    </div>
                    <div style="background:#2a0e0e;border:1px solid #7f1d1d;border-radius:12px;
                                padding:14px 20px;flex:1;min-width:100px;text-align:center;">
                      <div style="font-size:22px;font-weight:800;color:#f87171;
                                  font-family:'Space Mono',monospace;">{wc}</div>
                      <div style="font-size:11px;color:#6b7280;margin-top:3px;
                                  text-transform:uppercase;letter-spacing:.6px;">Words</div>
                    </div>
                  </div>

                  <!-- Risk bar -->
                  <div style="margin-top:24px;">
                    <div style="display:flex;justify-content:space-between;
                                font-size:11px;color:#4b5563;margin-bottom:6px;">
                      <span>RISK LEVEL</span><span style="color:#f87171;font-weight:700;">{pct}% FRAUD PROBABILITY</span>
                    </div>
                    <div style="background:#2a0e0e;border-radius:999px;height:6px;">
                      <div style="width:{pct}%;height:100%;border-radius:999px;
                                  background:linear-gradient(90deg,#dc2626,#f87171);"></div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # Red flags
                flags = []
                if not logo:  flags.append("No company logo")
                if not qs:    flags.append("No screening questions")
                if not sal:   flags.append("No salary disclosed")
                if description.count('!') > 2: flags.append(f"{description.count('!')} exclamation marks")
                if not company_profile.strip(): flags.append("Missing company info")
                if wc < 30:   flags.append("Very short description")
                kw = ['guaranteed','earn fast','no experience','registration fee','no qualification',
                      'work from home earn','call now','limited seats']
                if any(k in (description+title).lower() for k in kw):
                    flags.append("Suspicious keywords")

                if flags:
                    chips = "".join([
                        f'<span style="background:#1f0e0e;border:1px solid #7f1d1d;color:#fca5a5;'
                        f'font-size:12px;font-weight:600;padding:6px 14px;border-radius:8px;'
                        f'display:inline-block;margin:4px 4px 0 0;">⚑ {f}</span>'
                        for f in flags])
                    st.markdown(f"""
                    <div style="margin-top:16px;">
                      <div style="font-size:11px;font-weight:700;color:#6b7280;
                                  letter-spacing:1px;text-transform:uppercase;margin-bottom:10px;">
                        Detected red flags
                      </div>
                      <div>{chips}</div>
                    </div>""", unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#030f09,#061510);
                            border:1.5px solid #14532d; border-radius:20px;
                            padding:32px 36px; position:relative; overflow:hidden;">

                  <div style="position:absolute;top:-40px;right:-40px;width:160px;height:160px;
                              background:rgba(34,197,94,0.05);border-radius:50%;"></div>

                  <div style="display:flex;align-items:center;gap:14px;margin-bottom:20px;">
                    <div style="width:48px;height:48px;background:#14532d;border-radius:14px;
                                display:flex;align-items:center;justify-content:center;font-size:22px;">✅</div>
                    <div>
                      <div style="font-size:11px;font-weight:700;color:#22c55e;
                                  letter-spacing:1.2px;text-transform:uppercase;margin-bottom:4px;">
                        Looks Legitimate
                      </div>
                      <div style="font-size:24px;font-weight:800;color:#f0fdf4;letter-spacing:-0.8px;">
                        This job appears REAL
                      </div>
                    </div>
                  </div>

                  <p style="font-size:14px;color:#9ca3af;margin-bottom:24px;line-height:1.7;">
                    No major fraud signals detected. Always do your own research
                    before sharing personal information or attending interviews.
                  </p>

                  <div style="display:flex;gap:12px;flex-wrap:wrap;">
                    <div style="background:#031a0c;border:1px solid #14532d;border-radius:12px;
                                padding:14px 20px;flex:1;min-width:100px;text-align:center;">
                      <div style="font-size:22px;font-weight:800;color:#4ade80;
                                  font-family:'Space Mono',monospace;">{pct}%</div>
                      <div style="font-size:11px;color:#6b7280;margin-top:3px;
                                  text-transform:uppercase;letter-spacing:.6px;">Fraud Risk</div>
                    </div>
                    <div style="background:#031a0c;border:1px solid #14532d;border-radius:12px;
                                padding:14px 20px;flex:1;min-width:100px;text-align:center;">
                      <div style="font-size:22px;font-weight:800;color:#4ade80;
                                  font-family:'Space Mono',monospace;">{conf}%</div>
                      <div style="font-size:11px;color:#6b7280;margin-top:3px;
                                  text-transform:uppercase;letter-spacing:.6px;">Confidence</div>
                    </div>
                    <div style="background:#031a0c;border:1px solid #14532d;border-radius:12px;
                                padding:14px 20px;flex:1;min-width:100px;text-align:center;">
                      <div style="font-size:22px;font-weight:800;color:#4ade80;
                                  font-family:'Space Mono',monospace;">{wc}</div>
                      <div style="font-size:11px;color:#6b7280;margin-top:3px;
                                  text-transform:uppercase;letter-spacing:.6px;">Words</div>
                    </div>
                  </div>

                  <div style="margin-top:24px;">
                    <div style="display:flex;justify-content:space-between;
                                font-size:11px;color:#4b5563;margin-bottom:6px;">
                      <span>RISK LEVEL</span><span style="color:#4ade80;font-weight:700;">LOW — {pct}% FRAUD PROBABILITY</span>
                    </div>
                    <div style="background:#031a0c;border-radius:999px;height:6px;">
                      <div style="width:{pct}%;height:100%;border-radius:999px;
                                  background:linear-gradient(90deg,#16a34a,#4ade80);"></div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  TAB 2 — HOW IT WORKS
# ═══════════════════════════════════════════════════════════
with tab2:

    # What we check
    st.markdown("""
    <div style="margin-bottom:32px;">
      <div style="font-size:11px;font-weight:700;color:#2d3a55;
                  letter-spacing:1.2px;text-transform:uppercase;margin-bottom:20px;">
        What JobGuard checks
      </div>
    </div>
    """, unsafe_allow_html=True)

    checks = [
        ("📝", "Job Text", "Title, description, requirements and benefits are combined and analysed using TF-IDF — 15,000 word and phrase features."),
        ("🚩", "Fraud Keywords", "Phrases like 'guaranteed income', 'no experience needed', 'earn fast' are strong signals the model looks for."),
        ("🏢", "Company Signals", "Missing logos, absent company profiles, and no screening questions are classic fake-job patterns."),
        ("💰", "Salary Transparency", "Legitimate jobs almost always disclose a salary range. Hidden pay is a red flag."),
        ("‼️", "Writing Style", "Excessive punctuation, ALL CAPS words, and unusually short or long descriptions are analysed."),
        ("⚖️", "4 ML Models", "Logistic Regression, Random Forest, SVM, and XGBoost were trained and compared. The best-performing model powers this app."),
    ]

    for i in range(0, len(checks), 2):
        c1, c2 = st.columns(2, gap="small")
        for col, item in zip([c1, c2], checks[i:i+2]):
            icon, heading, body = item
            with col:
                st.markdown(f"""
                <div style="background:#0e1422;border:1.5px solid #1e2740;border-radius:16px;
                            padding:22px 24px;margin-bottom:12px;height:100%;">
                  <div style="font-size:24px;margin-bottom:12px;">{icon}</div>
                  <div style="font-size:14px;font-weight:700;color:#c7d4f0;margin-bottom:8px;">{heading}</div>
                  <div style="font-size:13px;color:#4a5c80;line-height:1.7;">{body}</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Tips
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0d1628,#0a1020);
                border:1.5px solid #1e3a5f; border-radius:20px; padding:28px 32px; margin-top:8px;">
      <div style="font-size:11px;font-weight:700;color:#1d4ed8;
                  letter-spacing:1.2px;text-transform:uppercase;margin-bottom:16px;">
        💡 Tips for accurate results
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
        <div style="font-size:13px;color:#4a5c80;line-height:1.8;">✓ Paste the full job description, not a summary</div>
        <div style="font-size:13px;color:#4a5c80;line-height:1.8;">✓ Toggle the flags honestly — they matter a lot</div>
        <div style="font-size:13px;color:#4a5c80;line-height:1.8;">✓ Short inputs (&lt;30 words) give less reliable results</div>
        <div style="font-size:13px;color:#4a5c80;line-height:1.8;">✓ Always verify independently before applying</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:48px 0 24px;color:#1e2740;font-size:12px;font-weight:500;">
  JobGuard AI &nbsp;·&nbsp; Supervised ML Final Project &nbsp;·&nbsp;
  Trained on <a href="https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"
  target="_blank" style="color:#1e3a5f;text-decoration:none;">Kaggle Real/Fake Job Dataset</a>
</div>
""", unsafe_allow_html=True)