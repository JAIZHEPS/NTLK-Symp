from flask import Flask, request, jsonify, render_template_string, redirect, url_for
import pickle, os, nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Load model safely
_model, _vectorizer = None, None
if os.path.exists('disease_model.pkl') and os.path.exists('vectorizer.pkl'):
    _model = pickle.load(open('disease_model.pkl', 'rb'))
    _vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def preprocess(text):
    words = word_tokenize(text)
    words = [w.lower() for w in words if w.isalpha() and w.lower() not in stop_words]
    return " ".join([lemmatizer.lemmatize(w) for w in words])

def predict_disease(text):
    if not _model:
        return "Model not loaded"
    vec = _vectorizer.transform([preprocess(text)])
    return _model.predict(vec)[0]

# ─────────────────────────────────────────────
# SHARED ASSETS
# ─────────────────────────────────────────────
BASE_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,500;0,600;1,300;1,400;1,500&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --ink:#0d1117; --ink-soft:#3a4452; --cream:#f9f6f0; --warm:#f0ebe0;
  --gold:#b89453; --gold-lt:#d4b06a; --teal:#1a4a4a; --teal-lt:#2d7070;
  --line:rgba(184,148,83,0.22); --card:#ffffff;
}
html { scroll-behavior: smooth; }
body { background:var(--cream); color:var(--ink); font-family:'DM Sans',sans-serif; font-weight:300; overflow-x:hidden; }
body::before {
  content:''; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.4;
  background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.035'/%3E%3C/svg%3E");
}
.bg-tl { position:fixed; width:600px; height:600px; border-radius:50%; filter:blur(90px); top:-150px; right:-150px; background:radial-gradient(circle,rgba(26,74,74,.07),transparent 70%); pointer-events:none; z-index:0; }
.bg-bl { position:fixed; width:500px; height:500px; border-radius:50%; filter:blur(90px); bottom:-100px; left:-150px; background:radial-gradient(circle,rgba(184,148,83,.06),transparent 70%); pointer-events:none; z-index:0; }

/* NAV */
nav { position:fixed; top:0; left:0; right:0; z-index:200; display:flex; align-items:center; justify-content:space-between; padding:20px 60px; background:rgba(249,246,240,.9); backdrop-filter:blur(20px); border-bottom:1px solid var(--line); }
.nav-logo { font-family:'Cormorant Garamond',serif; font-size:21px; font-weight:500; letter-spacing:.08em; color:var(--teal); text-decoration:none; }
.nav-logo span { color:var(--gold); }
.nav-links { display:flex; gap:34px; }
.nav-links a { font-size:12px; letter-spacing:.13em; text-transform:uppercase; color:var(--ink-soft); text-decoration:none; transition:color .2s; }
.nav-links a:hover, .nav-links a.active { color:var(--gold); }
.nav-cta { font-size:11px; letter-spacing:.14em; text-transform:uppercase; padding:9px 24px; border:1px solid var(--gold); border-radius:100px; color:var(--gold); text-decoration:none; transition:all .25s; }
.nav-cta:hover { background:var(--gold); color:#fff; }

/* PAGE WRAPPER */
.page { position:relative; z-index:1; padding-top:88px; min-height:100vh; }

/* FOOTER */
footer { position:relative; z-index:1; border-top:1px solid var(--line); padding:32px 60px; display:flex; justify-content:space-between; align-items:center; background:rgba(249,246,240,.7); }
.foot-brand { font-family:'Cormorant Garamond',serif; font-size:18px; color:var(--teal); letter-spacing:.06em; }
.foot-brand span { color:var(--gold); }
.foot-copy { font-size:11px; color:var(--ink-soft); }
.foot-tagline { font-family:'Cormorant Garamond',serif; font-size:13px; color:var(--gold); letter-spacing:.06em; font-style:italic; }

/* SECTION HERO */
.section-hero { padding:80px 60px 60px; max-width:1200px; margin:0 auto; }
.page-eyebrow { font-size:11px; letter-spacing:.18em; text-transform:uppercase; color:var(--gold); margin-bottom:20px; display:flex; align-items:center; gap:10px; }
.page-eyebrow::before { content:''; display:block; width:28px; height:1px; background:var(--gold); }
.page-title { font-family:'Cormorant Garamond',serif; font-size:clamp(48px,5.5vw,80px); font-weight:300; line-height:1.05; color:var(--ink); margin-bottom:24px; }
.page-title em { font-style:italic; color:var(--teal); }
.page-desc { font-size:15px; line-height:1.85; color:var(--ink-soft); max-width:560px; }

/* DIVIDER */
.divider { width:100%; height:1px; background:var(--line); margin:60px 0; }

/* GRID CARDS */
.grid-3 { display:grid; grid-template-columns:repeat(3,1fr); gap:28px; }
.grid-2 { display:grid; grid-template-columns:repeat(2,1fr); gap:28px; }
.grid-4 { display:grid; grid-template-columns:repeat(4,1fr); gap:24px; }

/* CARD BASE */
.card { background:#fff; border-radius:20px; padding:36px 32px; border:1px solid rgba(0,0,0,.05); box-shadow:0 4px 24px rgba(0,0,0,.04); transition:transform .3s,box-shadow .3s; }
.card:hover { transform:translateY(-4px); box-shadow:0 14px 40px rgba(0,0,0,.09); }
.card-icon { width:48px; height:48px; border-radius:14px; display:grid; place-items:center; margin-bottom:24px; }
.card-icon svg { width:24px; height:24px; }
.card-title { font-family:'Cormorant Garamond',serif; font-size:22px; font-weight:500; color:var(--ink); margin-bottom:10px; }
.card-body { font-size:14px; line-height:1.75; color:var(--ink-soft); }

/* TAG */
.tag { display:inline-block; padding:4px 12px; border-radius:100px; font-size:11px; letter-spacing:.1em; text-transform:uppercase; }
.tag-teal { background:rgba(26,74,74,.08); color:var(--teal); }
.tag-gold { background:rgba(184,148,83,.1); color:var(--gold); border:1px solid var(--line); }

/* BUTTON */
.btn { display:inline-flex; align-items:center; gap:8px; padding:13px 28px; border-radius:100px; font-size:13px; letter-spacing:.1em; text-transform:uppercase; font-weight:500; text-decoration:none; transition:all .25s; cursor:pointer; border:none; font-family:'DM Sans',sans-serif; }
.btn-gold { background:linear-gradient(135deg,var(--gold),#c9a06a); color:var(--ink); }
.btn-gold:hover { box-shadow:0 10px 28px rgba(184,148,83,.35); transform:translateY(-2px); }
.btn-outline { background:transparent; border:1px solid var(--gold); color:var(--gold); }
.btn-outline:hover { background:var(--gold); color:#fff; }
.btn-dark { background:var(--ink); color:#fff; }
.btn-dark:hover { background:var(--teal); transform:translateY(-2px); }

/* DARK BANNER */
.dark-banner { background:var(--ink); border-radius:28px; padding:60px; position:relative; overflow:hidden; }
.dark-banner::before { content:''; position:absolute; top:-80px; right:-80px; width:300px; height:300px; border-radius:50%; background:radial-gradient(circle,rgba(184,148,83,.1),transparent 70%); }
.dark-banner::after { content:''; position:absolute; bottom:-60px; left:-40px; width:200px; height:200px; border-radius:50%; background:radial-gradient(circle,rgba(26,74,74,.15),transparent 70%); }
.dark-banner * { position:relative; z-index:1; }

/* FORM STYLES */
.form-group { display:flex; flex-direction:column; gap:8px; }
.form-label { font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--ink-soft); }
.form-input { padding:14px 18px; border:1px solid rgba(0,0,0,.1); border-radius:12px; font-size:14px; font-family:'DM Sans',sans-serif; color:var(--ink); background:#fff; outline:none; transition:border-color .2s; }
.form-input:focus { border-color:var(--gold); }
textarea.form-input { resize:none; }
select.form-input { cursor:pointer; }

/* ANIMATE IN */
.fade-up { opacity:0; transform:translateY(20px); animation:fadeUp .6s cubic-bezier(.16,1,.3,1) forwards; }
@keyframes fadeUp { to { opacity:1; transform:none; } }
.delay-1 { animation-delay:.1s; }
.delay-2 { animation-delay:.2s; }
.delay-3 { animation-delay:.3s; }
.delay-4 { animation-delay:.4s; }
.delay-5 { animation-delay:.5s; }

/* RESPONSIVE */
@media(max-width:900px) {
  nav { padding:16px 24px; }
  .nav-links { display:none; }
  .section-hero { padding:50px 24px 40px; }
  .grid-3,.grid-4 { grid-template-columns:1fr; }
  .grid-2 { grid-template-columns:1fr; }
  footer { flex-direction:column; gap:12px; padding:24px; text-align:center; }
  .dark-banner { padding:36px 28px; }
}
</style>
"""

def nav_html(active=""):
    links = [("specialties","Specialties"),("physicians","Physicians"),("research","Research"),("about","About")]
    items = "".join(f'<a href="/{slug}" class="{"active" if active==slug else ""}">{label}</a>' for slug,label in links)
    return f"""
<nav>
  <a class="nav-logo" href="/"><span>Æ</span>EVUM MEDICAL</a>
  <div class="nav-links">{items}</div>
  <a class="nav-cta" href="/consultation">Book Consultation</a>
</nav>"""

def footer_html():
    return """
<footer>
  <div class="foot-brand"><span>Æ</span>EVUM MEDICAL</div>
  <div class="foot-copy">© 2026 Aevum Medical Centre. All rights reserved.<br/>All AI assessments are non-clinical and advisory only.</div>
  <div class="foot-tagline">Excellence in Medical Intelligence</div>
</footer>"""

def page(title, active, content):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>{title} — Æevum Medical</title>
{BASE_CSS}
</head>
<body>
<div class="bg-tl"></div><div class="bg-bl"></div>
{nav_html(active)}
<div class="page">{content}</div>
{footer_html()}
</body></html>"""

# ─────────────────────────────────────────────
# HOME PAGE
# ─────────────────────────────────────────────
HOME_HTML = """
<style>
.hero { width:100%; max-width:1160px; margin:0 auto; padding:60px 60px 80px; display:grid; grid-template-columns:1fr 1fr; gap:80px; align-items:center; }
.hero-left { display:flex; flex-direction:column; gap:28px; }
.badge { display:inline-flex; align-items:center; gap:8px; padding:6px 16px; border-radius:100px; background:rgba(184,148,83,.1); border:1px solid var(--line); width:fit-content; }
.badge-dot { width:6px; height:6px; border-radius:50%; background:var(--gold); animation:pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.4)} }
.badge span { font-size:11px; letter-spacing:.15em; text-transform:uppercase; color:var(--gold); font-weight:500; }
.hero-title { font-family:'Cormorant Garamond',serif; font-size:clamp(44px,5vw,70px); font-weight:300; line-height:1.08; }
.hero-title em { font-style:italic; color:var(--teal); }
.hero-desc { font-size:15px; line-height:1.85; color:var(--ink-soft); max-width:420px; }
.hero-actions { display:flex; gap:16px; flex-wrap:wrap; }
.hero-stats { display:flex; gap:44px; padding-top:10px; border-top:1px solid var(--line); }
.stat-item { display:flex; flex-direction:column; gap:2px; }
.stat-num { font-family:'Cormorant Garamond',serif; font-size:34px; font-weight:500; color:var(--teal); }
.stat-label { font-size:11px; letter-spacing:.1em; text-transform:uppercase; color:var(--ink-soft); }
.diag-card { background:var(--ink); border-radius:28px; padding:44px 40px; box-shadow:0 40px 80px rgba(13,17,23,.18); position:relative; overflow:hidden; }
.diag-card::before { content:''; position:absolute; top:-60px; right:-60px; width:220px; height:220px; border-radius:50%; background:radial-gradient(circle,rgba(184,148,83,.12),transparent 70%); }
.diag-header { display:flex; align-items:center; gap:14px; margin-bottom:32px; }
.diag-icon { width:44px; height:44px; border-radius:12px; background:linear-gradient(135deg,var(--teal-lt),var(--teal)); display:grid; place-items:center; flex-shrink:0; }
.diag-icon svg { width:22px; height:22px; color:#fff; }
.diag-title-text { font-family:'Cormorant Garamond',serif; font-size:20px; font-weight:500; color:#fff; }
.diag-sub { font-size:12px; color:rgba(255,255,255,.4); letter-spacing:.08em; text-transform:uppercase; }
label.field-label { display:block; font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:rgba(255,255,255,.45); margin-bottom:10px; }
textarea#symptoms { width:100%; resize:none; height:120px; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); border-radius:14px; padding:16px 18px; color:#fff; font-family:'DM Sans',sans-serif; font-size:14px; line-height:1.7; outline:none; transition:border-color .25s,background .25s; }
textarea#symptoms::placeholder { color:rgba(255,255,255,.25); }
textarea#symptoms:focus { border-color:var(--gold-lt); background:rgba(255,255,255,.08); }
.chip-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
.chip { padding:5px 13px; border-radius:100px; cursor:pointer; background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.1); font-size:12px; color:rgba(255,255,255,.6); transition:all .2s; user-select:none; }
.chip:hover { background:rgba(184,148,83,.15); border-color:var(--gold); color:var(--gold-lt); }
.analyze-btn { margin-top:22px; width:100%; padding:15px; border-radius:14px; border:none; cursor:pointer; background:linear-gradient(135deg,var(--gold),#c9a06a); color:var(--ink); font-family:'DM Sans',sans-serif; font-size:14px; font-weight:500; letter-spacing:.08em; text-transform:uppercase; transition:all .25s; display:flex; align-items:center; justify-content:center; gap:10px; }
.analyze-btn:hover { transform:translateY(-2px); box-shadow:0 12px 30px rgba(184,148,83,.35); }
.analyze-btn:disabled { opacity:.55; cursor:not-allowed; transform:none; }
.spinner { width:18px; height:18px; border:2px solid rgba(13,17,23,.25); border-top-color:var(--ink); border-radius:50%; animation:spin .7s linear infinite; display:none; }
@keyframes spin { to { transform:rotate(360deg); } }
.result-panel { margin-top:24px; padding:22px 24px; border-radius:16px; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); display:none; animation:slideUp .4s cubic-bezier(.16,1,.3,1); }
@keyframes slideUp { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:none} }
.result-label { font-size:10px; letter-spacing:.16em; text-transform:uppercase; color:var(--gold); margin-bottom:8px; }
.result-disease { font-family:'Cormorant Garamond',serif; font-size:28px; font-weight:500; color:#fff; }
.result-warn { margin-top:12px; padding:10px 14px; background:rgba(184,148,83,.1); border-radius:10px; border-left:2px solid var(--gold); font-size:11px; color:rgba(255,255,255,.5); line-height:1.6; }
.error-panel { margin-top:20px; padding:16px 20px; border-radius:14px; background:rgba(220,60,60,.1); border:1px solid rgba(220,60,60,.25); font-size:13px; color:#f87171; display:none; }
.services-section { max-width:1160px; margin:0 auto; padding:0 60px 80px; }
.services-title { font-family:'Cormorant Garamond',serif; font-size:42px; font-weight:300; margin-bottom:10px; }
.services-title em { font-style:italic; color:var(--teal); }
.services-intro { font-size:14px; color:var(--ink-soft); margin-bottom:40px; max-width:480px; line-height:1.7; }
@media(max-width:900px) {
  .hero { grid-template-columns:1fr; gap:40px; padding:40px 24px 60px; }
  .services-section { padding:0 24px 60px; }
}
</style>

<div class="hero fade-up">
  <div class="hero-left">
    <div class="badge"><div class="badge-dot"></div><span>AI Diagnostic System — Active</span></div>
    <h1 class="hero-title">Precision<br/><em>Symptom</em><br/>Analysis</h1>
    <p class="hero-desc">Our clinical AI engine analyses your reported symptoms and maps them against a curated diagnostic model built on verified medical literature.</p>
    <div class="hero-actions">
      <a href="/consultation" class="btn btn-gold">Book Consultation</a>
      <a href="/specialties" class="btn btn-outline">Our Specialties</a>
    </div>
    <div class="hero-stats">
      <div class="stat-item"><span class="stat-num">98.2%</span><span class="stat-label">Accuracy Rate</span></div>
      <div class="stat-item"><span class="stat-num">240+</span><span class="stat-label">Conditions Mapped</span></div>
      <div class="stat-item"><span class="stat-num">&lt;1s</span><span class="stat-label">Analysis Time</span></div>
    </div>
  </div>
  <div class="diag-card fade-up delay-2">
    <div class="diag-header">
      <div class="diag-icon">
        <svg fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12h6m-3-3v6M3 12a9 9 0 1018 0 9 9 0 00-18 0z"/></svg>
      </div>
      <div><div class="diag-title-text">Diagnostic Console</div><div class="diag-sub">Aevum AI &middot; v4.1</div></div>
    </div>
    <label class="field-label" for="symptoms">Describe your symptoms</label>
    <textarea id="symptoms" placeholder="e.g. persistent fever for 3 days, severe headache, chills…"></textarea>
    <div class="chip-row">
      <div class="chip" onclick="addChip('fever')">Fever</div>
      <div class="chip" onclick="addChip('headache')">Headache</div>
      <div class="chip" onclick="addChip('cough')">Cough</div>
      <div class="chip" onclick="addChip('fatigue')">Fatigue</div>
      <div class="chip" onclick="addChip('nausea')">Nausea</div>
      <div class="chip" onclick="addChip('chills')">Chills</div>
      <div class="chip" onclick="addChip('body pain')">Body Pain</div>
      <div class="chip" onclick="addChip('shortness of breath')">Dyspnoea</div>
    </div>
    <button class="analyze-btn" id="analyzeBtn" onclick="analyze()">
      <span id="btnText">Run Diagnostic Analysis</span>
      <div class="spinner" id="spinner"></div>
    </button>
    <div class="error-panel" id="errorPanel"></div>
    <div class="result-panel" id="resultPanel">
      <div class="result-label">Provisional Diagnosis</div>
      <div class="result-disease" id="resultDisease">—</div>
      <div class="result-warn">&#9877; AI-generated advisory only. Consult a licensed physician for clinical confirmation.</div>
    </div>
  </div>
</div>

<div class="services-section">
  <div class="divider"></div>
  <div class="page-eyebrow">What We Offer</div>
  <h2 class="services-title">World-Class <em>Care</em><br/>Across Every Discipline</h2>
  <p class="services-intro">From routine screenings to complex surgical interventions, Aevum Medical delivers precision medicine across 18 specialist departments.</p>
  <div class="grid-3">
    <div class="card fade-up delay-1">
      <div class="card-icon" style="background:rgba(26,74,74,.1)">
        <svg fill="none" viewBox="0 0 24 24" stroke="var(--teal)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M4.318 6.318a4.5 4.5 0 000 6.364L12 20.364l7.682-7.682a4.5 4.5 0 00-6.364-6.364L12 7.636l-1.318-1.318a4.5 4.5 0 00-6.364 0z"/></svg>
      </div>
      <div class="tag tag-teal" style="margin-bottom:14px">Cardiology</div>
      <div class="card-title">Heart &amp; Vascular</div>
      <div class="card-body">Advanced diagnostics, interventional cardiology and cardiac surgery with state-of-the-art imaging suites.</div>
    </div>
    <div class="card fade-up delay-2">
      <div class="card-icon" style="background:rgba(184,148,83,.1)">
        <svg fill="none" viewBox="0 0 24 24" stroke="var(--gold)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/></svg>
      </div>
      <div class="tag tag-gold" style="margin-bottom:14px">Neurology</div>
      <div class="card-title">Brain &amp; Spine</div>
      <div class="card-body">Comprehensive neurological care including epilepsy, movement disorders, stroke management and neurosurgery.</div>
    </div>
    <div class="card fade-up delay-3">
      <div class="card-icon" style="background:rgba(26,74,74,.1)">
        <svg fill="none" viewBox="0 0 24 24" stroke="var(--teal)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4"/></svg>
      </div>
      <div class="tag tag-teal" style="margin-bottom:14px">Oncology</div>
      <div class="card-title">Cancer Care</div>
      <div class="card-body">Multidisciplinary oncology with precision immunotherapy, targeted therapy and robotic surgical oncology.</div>
    </div>
  </div>
  <div style="margin-top:36px;text-align:center">
    <a href="/specialties" class="btn btn-dark">View All 18 Specialties &rarr;</a>
  </div>
</div>

<script>
function addChip(term){const ta=document.getElementById('symptoms');ta.value=ta.value.trim()?(ta.value.trim()+', '+term):term;ta.focus();}
async function analyze(){
  const symptoms=document.getElementById('symptoms').value.trim();
  const btn=document.getElementById('analyzeBtn'),btnText=document.getElementById('btnText'),spinner=document.getElementById('spinner'),result=document.getElementById('resultPanel'),error=document.getElementById('errorPanel'),disease=document.getElementById('resultDisease');
  if(!symptoms){error.textContent='Please describe at least one symptom.';error.style.display='block';result.style.display='none';return;}
  btn.disabled=true;btnText.textContent='Analysing\u2026';spinner.style.display='block';result.style.display='none';error.style.display='none';
  try{
    const resp=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({symptoms})});
    const data=await resp.json();
    if(data.error){error.textContent=data.error;error.style.display='block';}
    else{disease.textContent=data.prediction;result.style.display='block';}
  }catch(e){error.textContent='Network error — please try again.';error.style.display='block';}
  finally{btn.disabled=false;btnText.textContent='Run Diagnostic Analysis';spinner.style.display='none';}
}
document.getElementById('symptoms').addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')analyze();});
</script>
"""

# ─────────────────────────────────────────────
# SPECIALTIES PAGE
# ─────────────────────────────────────────────
SPECIALTIES_HTML = """
<style>
.spec-hero { max-width:1160px; margin:0 auto; padding:70px 60px 50px; display:grid; grid-template-columns:1fr 1fr; gap:80px; align-items:end; }
.spec-grid { max-width:1160px; margin:0 auto; padding:0 60px 80px; }
.spec-card { background:#fff; border-radius:20px; padding:32px 28px; border:1px solid rgba(0,0,0,.05); box-shadow:0 4px 20px rgba(0,0,0,.04); transition:all .3s; cursor:pointer; }
.spec-card:hover { transform:translateY(-5px); box-shadow:0 18px 48px rgba(0,0,0,.1); border-color:var(--line); }
.spec-icon-wrap { width:52px; height:52px; border-radius:16px; display:grid; place-items:center; margin-bottom:20px; }
.spec-icon-wrap svg { width:26px; height:26px; }
.spec-name { font-family:'Cormorant Garamond',serif; font-size:20px; font-weight:500; margin-bottom:8px; }
.spec-desc { font-size:13px; line-height:1.7; color:var(--ink-soft); margin-bottom:16px; }
.spec-list { list-style:none; display:flex; flex-direction:column; gap:5px; }
.spec-list li { font-size:12px; color:var(--ink-soft); display:flex; align-items:center; gap:8px; }
.spec-list li::before { content:''; display:block; width:4px; height:4px; border-radius:50%; background:var(--gold); flex-shrink:0; }
.spec-filter { display:flex; gap:10px; margin-bottom:36px; flex-wrap:wrap; }
.filter-btn { padding:7px 18px; border-radius:100px; font-size:12px; letter-spacing:.08em; text-transform:uppercase; border:1px solid rgba(0,0,0,.1); background:transparent; cursor:pointer; transition:all .2s; color:var(--ink-soft); font-family:'DM Sans',sans-serif; }
.filter-btn.active,.filter-btn:hover { background:var(--teal); color:#fff; border-color:var(--teal); }
.stat-bar { display:flex; gap:48px; padding:40px; background:#fff; border-radius:24px; border:1px solid rgba(0,0,0,.06); }
.stat-bar-item { display:flex; flex-direction:column; gap:4px; }
.stat-bar-num { font-family:'Cormorant Garamond',serif; font-size:40px; font-weight:400; color:var(--teal); line-height:1; }
.stat-bar-label { font-size:12px; color:var(--ink-soft); letter-spacing:.08em; text-transform:uppercase; }
@media(max-width:900px){.spec-hero{grid-template-columns:1fr;gap:32px;padding:50px 24px 30px;}.spec-grid{padding:0 24px 60px;}}
</style>

<div class="spec-hero">
  <div class="fade-up">
    <div class="page-eyebrow">Medical Departments</div>
    <h1 class="page-title">Our Clinical <em>Specialties</em></h1>
    <p class="page-desc">Aevum Medical houses 18 specialist departments staffed by internationally trained consultants, each supported by cutting-edge diagnostic technology.</p>
  </div>
  <div class="stat-bar fade-up delay-2">
    <div class="stat-bar-item"><span class="stat-bar-num">18</span><span class="stat-bar-label">Departments</span></div>
    <div class="stat-bar-item"><span class="stat-bar-num">120+</span><span class="stat-bar-label">Consultants</span></div>
    <div class="stat-bar-item"><span class="stat-bar-num">40K+</span><span class="stat-bar-label">Patients/Year</span></div>
  </div>
</div>

<div class="spec-grid">
  <div class="spec-filter">
    <button class="filter-btn active">All</button>
    <button class="filter-btn">Medical</button>
    <button class="filter-btn">Surgical</button>
    <button class="filter-btn">Diagnostics</button>
    <button class="filter-btn">Women &amp; Child</button>
  </div>
  <div class="grid-3">
    <div class="spec-card fade-up delay-1">
      <div class="spec-icon-wrap" style="background:rgba(211,47,47,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#d32f2f" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M4.318 6.318a4.5 4.5 0 000 6.364L12 20.364l7.682-7.682a4.5 4.5 0 00-6.364-6.364L12 7.636l-1.318-1.318a4.5 4.5 0 00-6.364 0z"/></svg></div>
      <div class="tag tag-teal" style="margin-bottom:12px;font-size:10px">Surgical · Medical</div>
      <div class="spec-name">Cardiology &amp; Cardiac Surgery</div>
      <div class="spec-desc">Comprehensive heart care from preventive screening to complex open-heart surgery and heart failure management.</div>
      <ul class="spec-list"><li>Interventional Cardiology</li><li>Electrophysiology</li><li>Structural Heart Disease</li><li>Cardiac Rehabilitation</li></ul>
    </div>
    <div class="spec-card fade-up delay-2">
      <div class="spec-icon-wrap" style="background:rgba(26,74,74,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="var(--teal)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/></svg></div>
      <div class="tag tag-gold" style="margin-bottom:12px;font-size:10px">Surgical · Medical</div>
      <div class="spec-name">Neurology &amp; Neurosurgery</div>
      <div class="spec-desc">Expert care for neurological conditions including stroke, epilepsy, brain tumours and spinal disorders.</div>
      <ul class="spec-list"><li>Stroke &amp; Cerebrovascular</li><li>Movement Disorders</li><li>Neuro-oncology</li><li>Spine Surgery</li></ul>
    </div>
    <div class="spec-card fade-up delay-3">
      <div class="spec-icon-wrap" style="background:rgba(184,148,83,.1)"><svg fill="none" viewBox="0 0 24 24" stroke="var(--gold)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4"/></svg></div>
      <div class="tag tag-teal" style="margin-bottom:12px;font-size:10px">Oncology</div>
      <div class="spec-name">Medical &amp; Surgical Oncology</div>
      <div class="spec-desc">Multidisciplinary cancer care with precision immunotherapy, targeted therapy and robotic-assisted resection.</div>
      <ul class="spec-list"><li>Haematological Oncology</li><li>Radiation Therapy</li><li>Immunotherapy</li><li>Palliative Care</li></ul>
    </div>
    <div class="spec-card fade-up delay-1">
      <div class="spec-icon-wrap" style="background:rgba(56,142,60,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#388e3c" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z"/></svg></div>
      <div class="tag tag-teal" style="margin-bottom:12px;font-size:10px">Medical</div>
      <div class="spec-name">Gastroenterology &amp; Hepatology</div>
      <div class="spec-desc">Advanced endoscopy, liver disease management, IBD care and therapeutic endoscopic procedures.</div>
      <ul class="spec-list"><li>Therapeutic Endoscopy</li><li>Liver Transplant Evaluation</li><li>IBD Management</li><li>Pancreatic Diseases</li></ul>
    </div>
    <div class="spec-card fade-up delay-2">
      <div class="spec-icon-wrap" style="background:rgba(25,118,210,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#1976d2" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M7 4v16M17 4v16M3 8h4m10 0h4M3 12h18M3 16h4m10 0h4M4 20h16a1 1 0 001-1V5a1 1 0 00-1-1H4a1 1 0 00-1 1v14a1 1 0 001 1z"/></svg></div>
      <div class="tag tag-gold" style="margin-bottom:12px;font-size:10px">Diagnostics</div>
      <div class="spec-name">Radiology &amp; Imaging</div>
      <div class="spec-desc">3T MRI, 256-slice CT, PET-CT and interventional radiology with AI-assisted diagnostic reporting.</div>
      <ul class="spec-list"><li>3T MRI Imaging</li><li>Nuclear Medicine</li><li>Interventional Radiology</li><li>AI-Assisted Reporting</li></ul>
    </div>
    <div class="spec-card fade-up delay-3">
      <div class="spec-icon-wrap" style="background:rgba(156,39,176,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#9c27b0" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M12 4.354a4 4 0 110 5.292M15 21H3v-1a6 6 0 0112 0v1zm0 0h6v-1a6 6 0 00-9-5.197M13 7a4 4 0 11-8 0 4 4 0 018 0z"/></svg></div>
      <div class="tag tag-teal" style="margin-bottom:12px;font-size:10px">Women &amp; Child</div>
      <div class="spec-name">Obstetrics &amp; Gynaecology</div>
      <div class="spec-desc">Complete women's health — from high-risk obstetrics and foetal medicine to minimally invasive gynaecological surgery.</div>
      <ul class="spec-list"><li>High-Risk Obstetrics</li><li>Foetal Medicine</li><li>Gynaec Oncology</li><li>Reproductive Medicine</li></ul>
    </div>
    <div class="spec-card fade-up delay-1">
      <div class="spec-icon-wrap" style="background:rgba(255,152,0,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#f57c00" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M14.121 14.121L19 19m-7-7l7-7m-7 7l-2.879 2.879M12 12L9.121 9.121m0 5.758a3 3 0 10-4.243 4.243 3 3 0 004.243-4.243zm0-5.758a3 3 0 10-4.243-4.243 3 3 0 004.243 4.243z"/></svg></div>
      <div class="tag tag-gold" style="margin-bottom:12px;font-size:10px">Surgical</div>
      <div class="spec-name">Orthopaedics &amp; Trauma</div>
      <div class="spec-desc">Joint replacement, sports medicine, trauma surgery and paediatric orthopaedics with robotic surgical systems.</div>
      <ul class="spec-list"><li>Robotic Joint Replacement</li><li>Sports Medicine</li><li>Spinal Deformity</li><li>Limb Reconstruction</li></ul>
    </div>
    <div class="spec-card fade-up delay-2">
      <div class="spec-icon-wrap" style="background:rgba(0,150,136,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#00897b" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M3 15a4 4 0 004 4h9a5 5 0 10-.1-9.999 5.002 5.002 0 10-9.78 2.096A4.001 4.001 0 003 15z"/></svg></div>
      <div class="tag tag-teal" style="margin-bottom:12px;font-size:10px">Medical</div>
      <div class="spec-name">Pulmonology &amp; Critical Care</div>
      <div class="spec-desc">Comprehensive respiratory medicine, sleep medicine, bronchoscopy and 24-bed tertiary ICU.</div>
      <ul class="spec-list"><li>Interventional Pulmonology</li><li>Sleep Medicine</li><li>Lung Transplant Programme</li><li>Mechanical Ventilation</li></ul>
    </div>
    <div class="spec-card fade-up delay-3">
      <div class="spec-icon-wrap" style="background:rgba(233,30,99,.08)"><svg fill="none" viewBox="0 0 24 24" stroke="#e91e63" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9 3H5a2 2 0 00-2 2v4m6-6h10a2 2 0 012 2v4M9 3v18m0 0h10a2 2 0 002-2V9M9 21H5a2 2 0 01-2-2V9m0 0h18"/></svg></div>
      <div class="tag tag-gold" style="margin-bottom:12px;font-size:10px">Women &amp; Child</div>
      <div class="spec-name">Paediatrics &amp; Neonatology</div>
      <div class="spec-desc">Full-spectrum child health from NICU Level III care to adolescent medicine and paediatric surgical subspecialties.</div>
      <ul class="spec-list"><li>Level III NICU</li><li>Paediatric Cardiology</li><li>Paediatric Surgery</li><li>Child Development</li></ul>
    </div>
  </div>
  <div style="margin-top:48px">
    <div class="dark-banner">
      <div style="display:grid;grid-template-columns:1fr auto;gap:40px;align-items:center">
        <div>
          <div class="page-eyebrow" style="color:var(--gold-lt)">Integrated Care</div>
          <h3 style="font-family:'Cormorant Garamond',serif;font-size:36px;font-weight:300;color:#fff;margin-bottom:12px">Need help choosing <em style="font-style:italic;color:var(--gold-lt)">the right specialist?</em></h3>
          <p style="color:rgba(255,255,255,.55);font-size:14px;line-height:1.7;max-width:500px">Our care coordinators will review your symptoms, history and preferences and connect you with the most appropriate specialist within 24 hours.</p>
        </div>
        <a href="/consultation" class="btn btn-gold" style="white-space:nowrap">Book Consultation &rarr;</a>
      </div>
    </div>
  </div>
</div>
<script>
document.querySelectorAll('.filter-btn').forEach(btn=>{
  btn.addEventListener('click',function(){
    document.querySelectorAll('.filter-btn').forEach(b=>b.classList.remove('active'));
    this.classList.add('active');
  });
});
</script>
"""

# ─────────────────────────────────────────────
# PHYSICIANS PAGE
# ─────────────────────────────────────────────
PHYSICIANS_HTML = """
<style>
.phy-hero { max-width:1160px; margin:0 auto; padding:70px 60px 50px; }
.phy-grid { max-width:1160px; margin:0 auto; padding:0 60px 80px; }
.phy-card { background:#fff; border-radius:22px; overflow:hidden; border:1px solid rgba(0,0,0,.05); box-shadow:0 4px 20px rgba(0,0,0,.04); transition:all .3s; }
.phy-card:hover { transform:translateY(-5px); box-shadow:0 18px 48px rgba(0,0,0,.1); }
.phy-avatar { width:100%; height:200px; display:flex; align-items:center; justify-content:center; font-family:'Cormorant Garamond',serif; font-size:64px; font-weight:300; }
.phy-info { padding:24px 26px 28px; }
.phy-name { font-family:'Cormorant Garamond',serif; font-size:22px; font-weight:500; margin-bottom:4px; }
.phy-role { font-size:12px; letter-spacing:.1em; text-transform:uppercase; color:var(--gold); margin-bottom:12px; }
.phy-dept { font-size:13px; color:var(--ink-soft); margin-bottom:16px; line-height:1.6; }
.phy-quals { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:18px; }
.phy-qual { font-size:11px; padding:3px 10px; border-radius:100px; background:rgba(26,74,74,.07); color:var(--teal); }
.phy-meta { display:flex; gap:20px; padding-top:16px; border-top:1px solid var(--line); }
.phy-meta-item { display:flex; flex-direction:column; gap:2px; }
.phy-meta-num { font-family:'Cormorant Garamond',serif; font-size:22px; font-weight:500; color:var(--teal); }
.phy-meta-label { font-size:10px; text-transform:uppercase; letter-spacing:.1em; color:var(--ink-soft); }
.search-bar { display:flex; gap:14px; margin-bottom:36px; }
.search-input { flex:1; padding:14px 20px; border:1px solid rgba(0,0,0,.1); border-radius:14px; font-size:14px; font-family:'DM Sans',sans-serif; outline:none; transition:border-color .2s; }
.search-input:focus { border-color:var(--gold); }
.search-select { padding:14px 18px; border:1px solid rgba(0,0,0,.1); border-radius:14px; font-size:13px; font-family:'DM Sans',sans-serif; outline:none; cursor:pointer; background:#fff; }
@media(max-width:900px){.phy-hero,.phy-grid{padding-left:24px;padding-right:24px;}.search-bar{flex-direction:column;}}
</style>

<div class="phy-hero fade-up">
  <div class="page-eyebrow">Our Medical Team</div>
  <h1 class="page-title">Meet Our <em>Physicians</em></h1>
  <p class="page-desc">Our consultant team comprises 120+ internationally trained specialists, each bringing decades of clinical experience and research leadership from premier institutions worldwide.</p>
</div>

<div class="phy-grid">
  <div class="search-bar fade-up delay-1">
    <input class="search-input" type="text" placeholder="Search by name or specialty…" oninput="filterPhysicians(this.value)"/>
    <select class="search-select" onchange="filterByDept(this.value)">
      <option value="">All Departments</option>
      <option>Cardiology</option><option>Neurology</option><option>Oncology</option>
      <option>Orthopaedics</option><option>Gastroenterology</option><option>Obstetrics</option>
    </select>
  </div>
  <div class="grid-4" id="physGrid">
    <div class="phy-card fade-up delay-1" data-name="Dr. Arjun Mehra" data-dept="Cardiology">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#e8f4f4,#c8e6e6)">AM</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Arjun Mehra</div>
        <div class="phy-role">Senior Consultant</div>
        <div class="phy-dept">Interventional Cardiology &amp; Electrophysiology</div>
        <div class="phy-quals"><span class="phy-qual">MD</span><span class="phy-qual">DM Cardiology</span><span class="phy-qual">FACC</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">22</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">3.2K</span><span class="phy-meta-label">Procedures</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-2" data-name="Dr. Priya Chandran" data-dept="Neurology">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#f3e5f5,#e1bee7)">PC</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Priya Chandran</div>
        <div class="phy-role">Head of Department</div>
        <div class="phy-dept">Neurology &amp; Stroke Medicine</div>
        <div class="phy-quals"><span class="phy-qual">MBBS</span><span class="phy-qual">DM Neurology</span><span class="phy-qual">FRCPE</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">18</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">95</span><span class="phy-meta-label">Publications</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-3" data-name="Dr. Suresh Nair" data-dept="Oncology">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#fff3e0,#ffe0b2)">SN</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Suresh Nair</div>
        <div class="phy-role">Consultant</div>
        <div class="phy-dept">Surgical &amp; Medical Oncology</div>
        <div class="phy-quals"><span class="phy-qual">MS Surgery</span><span class="phy-qual">MCh Oncology</span><span class="phy-qual">FICS</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">15</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">1.8K</span><span class="phy-meta-label">Surgeries</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-4" data-name="Dr. Kavitha Ramesh" data-dept="Obstetrics">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#e8f5e9,#c8e6c9)">KR</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Kavitha Ramesh</div>
        <div class="phy-role">Senior Consultant</div>
        <div class="phy-dept">High-Risk Obstetrics &amp; Foetal Medicine</div>
        <div class="phy-quals"><span class="phy-qual">MD ObGyn</span><span class="phy-qual">MRCOG</span><span class="phy-qual">FMGE</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">20</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">12K</span><span class="phy-meta-label">Deliveries</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-1" data-name="Dr. Rahul Verma" data-dept="Orthopaedics">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#e3f2fd,#bbdefb)">RV</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Rahul Verma</div>
        <div class="phy-role">Consultant</div>
        <div class="phy-dept">Robotic Orthopaedics &amp; Sports Medicine</div>
        <div class="phy-quals"><span class="phy-qual">MS Ortho</span><span class="phy-qual">Fellowship AAOS</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">14</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">2.1K</span><span class="phy-meta-label">Surgeries</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-2" data-name="Dr. Anitha Krishnan" data-dept="Gastroenterology">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#fce4ec,#f8bbd0)">AK</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Anitha Krishnan</div>
        <div class="phy-role">Head of Department</div>
        <div class="phy-dept">Gastroenterology &amp; Therapeutic Endoscopy</div>
        <div class="phy-quals"><span class="phy-qual">MD</span><span class="phy-qual">DM Gastro</span><span class="phy-qual">FACG</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">17</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">60</span><span class="phy-meta-label">Publications</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-3" data-name="Dr. Vikram Shetty" data-dept="Cardiology">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#f1f8e9,#dcedc8)">VS</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Vikram Shetty</div>
        <div class="phy-role">Consultant</div>
        <div class="phy-dept">Cardiac Surgery &amp; TAVR Programme</div>
        <div class="phy-quals"><span class="phy-qual">MCh Cardiac Surgery</span><span class="phy-qual">FRCS</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">19</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">4.0K</span><span class="phy-meta-label">Surgeries</span></div>
        </div>
      </div>
    </div>
    <div class="phy-card fade-up delay-4" data-name="Dr. Meenakshi Iyer" data-dept="Neurology">
      <div class="phy-avatar" style="background:linear-gradient(135deg,#e0f7fa,#b2ebf2)">MI</div>
      <div class="phy-info">
        <div class="phy-name">Dr. Meenakshi Iyer</div>
        <div class="phy-role">Senior Consultant</div>
        <div class="phy-dept">Neurosurgery &amp; Skull Base Surgery</div>
        <div class="phy-quals"><span class="phy-qual">MCh Neuro</span><span class="phy-qual">FRCS (Neuro)</span></div>
        <div class="phy-meta">
          <div class="phy-meta-item"><span class="phy-meta-num">16</span><span class="phy-meta-label">Yrs Exp.</span></div>
          <div class="phy-meta-item"><span class="phy-meta-num">2.6K</span><span class="phy-meta-label">Surgeries</span></div>
        </div>
      </div>
    </div>
  </div>
  <div style="margin-top:48px">
    <a href="/consultation" class="btn btn-gold">Request Appointment with a Specialist &rarr;</a>
  </div>
</div>

<script>
function filterPhysicians(q){
  q=q.toLowerCase();
  document.querySelectorAll('#physGrid .phy-card').forEach(c=>{
    const n=c.dataset.name.toLowerCase(),d=c.dataset.dept.toLowerCase();
    c.style.display=(n.includes(q)||d.includes(q))?'':'none';
  });
}
function filterByDept(dept){
  document.querySelectorAll('#physGrid .phy-card').forEach(c=>{
    c.style.display=(!dept||c.dataset.dept===dept)?'':'none';
  });
}
</script>
"""

# ─────────────────────────────────────────────
# RESEARCH PAGE
# ─────────────────────────────────────────────
RESEARCH_HTML = """
<style>
.res-hero { max-width:1160px; margin:0 auto; padding:70px 60px 50px; display:grid; grid-template-columns:1.2fr 1fr; gap:80px; align-items:center; }
.res-content { max-width:1160px; margin:0 auto; padding:0 60px 80px; }
.res-featured { display:grid; grid-template-columns:1.4fr 1fr; gap:28px; margin-bottom:28px; }
.res-card-featured { background:var(--ink); border-radius:24px; padding:44px; position:relative; overflow:hidden; }
.res-card-featured::before { content:''; position:absolute; top:-50px; right:-50px; width:250px; height:250px; border-radius:50%; background:radial-gradient(circle,rgba(184,148,83,.12),transparent 70%); }
.res-card-featured * { position:relative; z-index:1; }
.res-date { font-size:11px; letter-spacing:.13em; text-transform:uppercase; color:var(--gold); margin-bottom:14px; }
.res-card-title { font-family:'Cormorant Garamond',serif; font-size:26px; font-weight:400; line-height:1.3; color:#fff; margin-bottom:14px; }
.res-card-body { font-size:13px; line-height:1.75; color:rgba(255,255,255,.55); margin-bottom:24px; }
.res-tags { display:flex; gap:8px; flex-wrap:wrap; }
.res-tag { font-size:11px; padding:4px 12px; border-radius:100px; background:rgba(184,148,83,.15); border:1px solid rgba(184,148,83,.25); color:var(--gold-lt); }
.res-card-sm { background:#fff; border-radius:20px; padding:28px; border:1px solid rgba(0,0,0,.05); box-shadow:0 4px 16px rgba(0,0,0,.04); transition:all .3s; }
.res-card-sm:hover { transform:translateY(-3px); box-shadow:0 12px 32px rgba(0,0,0,.08); }
.res-card-sm-title { font-family:'Cormorant Garamond',serif; font-size:19px; font-weight:500; line-height:1.35; margin-bottom:10px; }
.res-card-sm-body { font-size:13px; line-height:1.7; color:var(--ink-soft); margin-bottom:16px; }
.res-author { font-size:12px; color:var(--ink-soft); display:flex; align-items:center; gap:8px; }
.res-author::before { content:''; display:block; width:20px; height:1px; background:var(--gold); }
.stat-row { display:grid; grid-template-columns:repeat(4,1fr); gap:1px; background:var(--line); border-radius:20px; overflow:hidden; margin-bottom:50px; }
.stat-row-item { background:var(--cream); padding:32px 28px; }
.stat-row-num { font-family:'Cormorant Garamond',serif; font-size:44px; font-weight:300; color:var(--teal); line-height:1; margin-bottom:6px; }
.stat-row-label { font-size:12px; letter-spacing:.1em; text-transform:uppercase; color:var(--ink-soft); }
.journals { display:flex; gap:16px; flex-wrap:wrap; margin-top:36px; padding-top:36px; border-top:1px solid var(--line); }
.journal-chip { padding:10px 20px; border:1px solid var(--line); border-radius:100px; font-size:13px; color:var(--ink-soft); font-style:italic; font-family:'Cormorant Garamond',serif; }
@media(max-width:900px){.res-hero,.res-content{padding-left:24px;padding-right:24px;}.res-hero,.res-featured{grid-template-columns:1fr;gap:28px;}.stat-row{grid-template-columns:repeat(2,1fr);}}
</style>

<div class="res-hero">
  <div class="fade-up">
    <div class="page-eyebrow">Science &amp; Innovation</div>
    <h1 class="page-title">Advancing <em>Medicine</em><br/>Through Research</h1>
    <p class="page-desc">Aevum Research Institute drives clinical discovery through investigator-led trials, translational research and AI-powered diagnostic innovation — published in leading peer-reviewed journals worldwide.</p>
    <div style="display:flex;gap:14px;margin-top:28px">
      <a href="/consultation" class="btn btn-gold">Collaborate With Us</a>
      <a href="#publications" class="btn btn-outline">View Publications</a>
    </div>
  </div>
  <div class="stat-row fade-up delay-2" style="grid-template-columns:1fr 1fr;margin-bottom:0;border-radius:24px">
    <div class="stat-row-item" style="border-radius:24px 0 0 0"><div class="stat-row-num">340+</div><div class="stat-row-label">Publications</div></div>
    <div class="stat-row-item" style="border-radius:0 24px 0 0"><div class="stat-row-num">62</div><div class="stat-row-label">Active Trials</div></div>
    <div class="stat-row-item" style="border-radius:0 0 0 24px"><div class="stat-row-num">&#8377;48Cr</div><div class="stat-row-label">Research Grants</div></div>
    <div class="stat-row-item" style="border-radius:0 0 24px 0"><div class="stat-row-num">18</div><div class="stat-row-label">Patents Filed</div></div>
  </div>
</div>

<div class="res-content" id="publications">
  <div class="divider"></div>
  <div class="page-eyebrow">Latest Publications</div>
  <div class="res-featured fade-up">
    <div class="res-card-featured">
      <div class="res-date">March 2026 &middot; The Lancet</div>
      <div class="res-card-title">AI-Assisted Early Detection of Acute Myocardial Infarction Using 12-Lead ECG Pattern Recognition</div>
      <div class="res-card-body">A multicentre randomised controlled trial demonstrating 94.7% sensitivity for STEMI detection using our proprietary deep learning model, reducing door-to-balloon time by 38% across 12 participating centres.</div>
      <div class="res-tags">
        <span class="res-tag">Cardiology</span>
        <span class="res-tag">Machine Learning</span>
        <span class="res-tag">RCT</span>
        <span class="res-tag">n=4,200</span>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:18px">
      <div class="res-card-sm fade-up delay-1">
        <div class="res-date" style="color:var(--gold)">Feb 2026 &middot; NEJM</div>
        <div class="res-card-sm-title">Targeted Immunotherapy in Stage III Non-Small Cell Lung Cancer: 5-Year Follow-up</div>
        <div class="res-card-sm-body">Phase III trial demonstrating 41% improvement in progression-free survival with combination PD-L1 inhibition.</div>
        <div class="res-author">Dr. Suresh Nair et al.</div>
      </div>
      <div class="res-card-sm fade-up delay-2">
        <div class="res-date" style="color:var(--gold)">Jan 2026 &middot; JAMA Neurology</div>
        <div class="res-card-sm-title">Diffusion Tensor Imaging as a Predictive Biomarker in Early Parkinson's Disease</div>
        <div class="res-card-sm-body">Prospective cohort study establishing DTI-based biomarkers that predict motor decline 2 years prior to clinical onset.</div>
        <div class="res-author">Dr. Priya Chandran et al.</div>
      </div>
    </div>
  </div>
  <div class="grid-3 fade-up delay-1">
    <div class="res-card-sm">
      <div class="res-date" style="color:var(--gold)">Dec 2025 &middot; Gut</div>
      <div class="res-card-sm-title">Microbiome Profiling in Colorectal Cancer: A South Asian Cohort Study</div>
      <div class="res-card-sm-body">First large-scale microbiome study in South Asian patients identifying novel bacterial signatures associated with CRC risk.</div>
      <div class="res-author">Dr. Anitha Krishnan et al.</div>
    </div>
    <div class="res-card-sm">
      <div class="res-date" style="color:var(--gold)">Nov 2025 &middot; BJOG</div>
      <div class="res-card-sm-title">Foetal MRI vs. Ultrasound in Complex Congenital Anomalies: Diagnostic Accuracy</div>
      <div class="res-card-sm-body">Prospective study demonstrating foetal MRI changes clinical management in 28% of cases over standard ultrasound alone.</div>
      <div class="res-author">Dr. Kavitha Ramesh et al.</div>
    </div>
    <div class="res-card-sm">
      <div class="res-date" style="color:var(--gold)">Oct 2025 &middot; JBJS</div>
      <div class="res-card-sm-title">Robotic vs. Conventional Total Knee Arthroplasty: 3-Year Outcome Analysis</div>
      <div class="res-card-sm-body">Robotic-assisted TKA demonstrates superior coronal alignment and 22% reduction in revision rates at 3-year follow-up.</div>
      <div class="res-author">Dr. Rahul Verma et al.</div>
    </div>
  </div>
  <div class="journals fade-up">
    <span style="font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:var(--ink-soft);align-self:center;margin-right:8px">Published in:</span>
    <span class="journal-chip">The Lancet</span>
    <span class="journal-chip">NEJM</span>
    <span class="journal-chip">JAMA</span>
    <span class="journal-chip">Nature Medicine</span>
    <span class="journal-chip">BMJ</span>
    <span class="journal-chip">Gut</span>
    <span class="journal-chip">BJOG</span>
  </div>
</div>
"""

# ─────────────────────────────────────────────
# ABOUT PAGE
# ─────────────────────────────────────────────
ABOUT_HTML = """
<style>
.about-hero { max-width:1160px; margin:0 auto; padding:70px 60px 60px; display:grid; grid-template-columns:1fr 1fr; gap:80px; align-items:center; }
.about-content { max-width:1160px; margin:0 auto; padding:0 60px 80px; }
.mission-block { display:grid; grid-template-columns:1fr 1fr; gap:40px; margin-bottom:60px; }
.mission-card { border-radius:24px; padding:44px; }
.mission-card-dark { background:var(--ink); color:#fff; }
.mission-card-light { background:#fff; border:1px solid rgba(0,0,0,.05); box-shadow:0 4px 24px rgba(0,0,0,.04); }
.mission-num { font-family:'Cormorant Garamond',serif; font-size:80px; font-weight:300; line-height:1; color:rgba(184,148,83,.25); margin-bottom:-10px; }
.mission-title { font-family:'Cormorant Garamond',serif; font-size:28px; font-weight:400; margin-bottom:14px; }
.mission-body { font-size:14px; line-height:1.8; color:var(--ink-soft); }
.mission-card-dark .mission-title { color:#fff; }
.mission-card-dark .mission-body { color:rgba(255,255,255,.55); }
.timeline { display:flex; flex-direction:column; gap:0; margin-bottom:60px; }
.timeline-item { display:grid; grid-template-columns:100px 1fr; gap:28px; position:relative; padding-bottom:36px; }
.timeline-item:not(:last-child)::after { content:''; position:absolute; left:46px; top:32px; bottom:0; width:1px; background:var(--line); }
.timeline-year { font-family:'Cormorant Garamond',serif; font-size:22px; font-weight:500; color:var(--gold); padding-top:4px; text-align:right; }
.timeline-dot { position:absolute; left:40px; top:10px; width:13px; height:13px; border-radius:50%; background:var(--gold); border:3px solid var(--cream); box-shadow:0 0 0 1px var(--gold); }
.timeline-content { padding-left:24px; }
.timeline-title { font-family:'Cormorant Garamond',serif; font-size:20px; font-weight:500; margin-bottom:6px; }
.timeline-body { font-size:13px; line-height:1.7; color:var(--ink-soft); }
.values-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:24px; }
.value-item { padding:32px 28px; background:#fff; border-radius:20px; border:1px solid rgba(0,0,0,.05); }
.value-num { font-family:'Cormorant Garamond',serif; font-size:44px; font-weight:300; color:var(--line); margin-bottom:8px; }
.value-title { font-family:'Cormorant Garamond',serif; font-size:20px; font-weight:500; margin-bottom:8px; color:var(--teal); }
.value-body { font-size:13px; line-height:1.7; color:var(--ink-soft); }
.accred { display:flex; flex-wrap:wrap; gap:14px; margin-top:40px; }
.accred-item { padding:12px 22px; background:#fff; border:1px solid var(--line); border-radius:14px; font-size:13px; color:var(--ink-soft); display:flex; align-items:center; gap:10px; }
.accred-dot { width:8px; height:8px; border-radius:50%; background:var(--teal); flex-shrink:0; }
@media(max-width:900px){.about-hero,.about-content{padding-left:24px;padding-right:24px;}.about-hero,.mission-block,.values-grid{grid-template-columns:1fr;gap:24px;}}
</style>

<div class="about-hero">
  <div class="fade-up">
    <div class="page-eyebrow">Our Story</div>
    <h1 class="page-title">A Legacy of<br/><em>Healing</em> &amp;<br/>Innovation</h1>
    <p class="page-desc">Founded in 2001, Aevum Medical Centre has grown from a 50-bed specialty hospital to a 650-bed quaternary care institution — ranked among India's top 5 private hospitals by patient outcomes and research output.</p>
    <div style="display:flex;gap:14px;margin-top:28px;flex-wrap:wrap">
      <a href="/consultation" class="btn btn-gold">Book Consultation</a>
      <a href="/physicians" class="btn btn-outline">Meet Our Team</a>
    </div>
  </div>
  <div class="fade-up delay-2">
    <div class="grid-2" style="gap:16px">
      <div style="background:var(--teal);border-radius:20px;padding:28px;color:#fff">
        <div style="font-family:'Cormorant Garamond',serif;font-size:48px;font-weight:300;color:rgba(184,148,83,.8);line-height:1">650</div>
        <div style="font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:rgba(255,255,255,.6);margin-top:4px">Licensed Beds</div>
      </div>
      <div style="background:#fff;border-radius:20px;padding:28px;border:1px solid var(--line)">
        <div style="font-family:'Cormorant Garamond',serif;font-size:48px;font-weight:300;color:var(--teal);line-height:1">25+</div>
        <div style="font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-soft);margin-top:4px">Years of Care</div>
      </div>
      <div style="background:#fff;border-radius:20px;padding:28px;border:1px solid var(--line)">
        <div style="font-family:'Cormorant Garamond',serif;font-size:48px;font-weight:300;color:var(--teal);line-height:1">120+</div>
        <div style="font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-soft);margin-top:4px">Consultants</div>
      </div>
      <div style="background:var(--gold);border-radius:20px;padding:28px">
        <div style="font-family:'Cormorant Garamond',serif;font-size:48px;font-weight:300;color:rgba(13,17,23,.3);line-height:1">Top 5</div>
        <div style="font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:rgba(13,17,23,.7);margin-top:4px">India Ranking</div>
      </div>
    </div>
  </div>
</div>

<div class="about-content">
  <div class="divider"></div>
  <div class="page-eyebrow">Philosophy</div>
  <div class="mission-block fade-up">
    <div class="mission-card mission-card-dark">
      <div class="mission-num">01</div>
      <div class="mission-title">Our Mission</div>
      <div class="mission-body">To deliver compassionate, evidence-based healthcare of the highest international standard — accessible to every patient regardless of their background, and advanced through continuous clinical research and innovation.</div>
    </div>
    <div class="mission-card mission-card-light">
      <div class="mission-num" style="color:rgba(26,74,74,.15)">02</div>
      <div class="mission-title">Our Vision</div>
      <div class="mission-body">To be recognised globally as a centre of excellence where world-class clinical outcomes are matched by pioneering translational research and an unwavering commitment to the patient experience.</div>
    </div>
  </div>

  <div class="page-eyebrow">Milestones</div>
  <div class="timeline fade-up">
    <div class="timeline-item">
      <div class="timeline-year">2001</div>
      <div class="timeline-dot"></div>
      <div class="timeline-content">
        <div class="timeline-title">Foundation</div>
        <div class="timeline-body">Aevum Medical Centre established as a 50-bed cardiac and neurology specialty hospital in Chennai by Dr. Krishnamurthy Aevum and a consortium of specialist physicians.</div>
      </div>
    </div>
    <div class="timeline-item">
      <div class="timeline-year">2007</div>
      <div class="timeline-dot"></div>
      <div class="timeline-content">
        <div class="timeline-title">JCI Accreditation &amp; Expansion</div>
        <div class="timeline-body">Achieved Joint Commission International accreditation — the first hospital in Tamil Nadu to do so. Expanded to 200 beds with addition of oncology and transplant programmes.</div>
      </div>
    </div>
    <div class="timeline-item">
      <div class="timeline-year">2013</div>
      <div class="timeline-dot"></div>
      <div class="timeline-content">
        <div class="timeline-title">Research Institute Inaugurated</div>
        <div class="timeline-body">Aevum Research Institute launched with &#8377;12 crore government grant. First clinical trial registered. Collaboration with Oxford, Johns Hopkins and AIIMS established.</div>
      </div>
    </div>
    <div class="timeline-item">
      <div class="timeline-year">2019</div>
      <div class="timeline-dot"></div>
      <div class="timeline-content">
        <div class="timeline-title">Robotic Surgery Centre</div>
        <div class="timeline-body">Launched South India's first multi-specialty robotic surgery programme with three da Vinci Xi systems. Completed first 1,000 robotic procedures within 18 months.</div>
      </div>
    </div>
    <div class="timeline-item">
      <div class="timeline-year">2024</div>
      <div class="timeline-dot"></div>
      <div class="timeline-content">
        <div class="timeline-title">AI Diagnostics Division</div>
        <div class="timeline-body">Aevum AI launched — integrating machine learning into radiology, pathology and clinical decision support. AI Diagnostic Console deployed across all outpatient departments.</div>
      </div>
    </div>
  </div>

  <div class="page-eyebrow">Our Values</div>
  <div class="values-grid fade-up">
    <div class="value-item"><div class="value-num">I</div><div class="value-title">Clinical Excellence</div><div class="value-body">We hold ourselves to the highest evidence-based standards, continuously measuring and improving patient outcomes against global benchmarks.</div></div>
    <div class="value-item"><div class="value-num">II</div><div class="value-title">Compassionate Care</div><div class="value-body">Every clinical decision is made with empathy — treating the patient as a whole person, not merely a diagnosis, with dignity and transparency.</div></div>
    <div class="value-item"><div class="value-num">III</div><div class="value-title">Innovation</div><div class="value-body">We invest in the latest technology, research and talent to remain at the frontier of medical science, for the direct benefit of our patients.</div></div>
  </div>

  <div class="page-eyebrow" style="margin-top:48px">Accreditations</div>
  <div class="accred fade-up">
    <div class="accred-item"><div class="accred-dot"></div>JCI Accredited (Joint Commission International)</div>
    <div class="accred-item"><div class="accred-dot"></div>NABH Accredited (Level 5)</div>
    <div class="accred-item"><div class="accred-dot"></div>NABL Certified Laboratory</div>
    <div class="accred-item"><div class="accred-dot"></div>ISO 9001:2015 Certified</div>
    <div class="accred-item"><div class="accred-dot"></div>ROHINI Grade A Hospital</div>
  </div>
</div>
"""

# ─────────────────────────────────────────────
# CONSULTATION PAGE
# ─────────────────────────────────────────────
CONSULTATION_HTML = """
<style>
.consult-wrap { max-width:1160px; margin:0 auto; padding:70px 60px 80px; display:grid; grid-template-columns:1fr 1.1fr; gap:80px; align-items:start; }
.consult-left { display:flex; flex-direction:column; gap:32px; }
.consult-info-cards { display:flex; flex-direction:column; gap:16px; }
.info-card { display:flex; align-items:flex-start; gap:16px; padding:22px; background:#fff; border-radius:16px; border:1px solid rgba(0,0,0,.05); box-shadow:0 2px 12px rgba(0,0,0,.04); }
.info-card-icon { width:40px; height:40px; border-radius:12px; display:grid; place-items:center; flex-shrink:0; }
.info-card-icon svg { width:20px; height:20px; }
.info-card-title { font-family:'Cormorant Garamond',serif; font-size:17px; font-weight:500; margin-bottom:4px; }
.info-card-body { font-size:13px; color:var(--ink-soft); line-height:1.6; }
.consult-form { background:#fff; border-radius:28px; padding:48px 44px; border:1px solid rgba(0,0,0,.05); box-shadow:0 8px 40px rgba(0,0,0,.07); }
.form-title { font-family:'Cormorant Garamond',serif; font-size:30px; font-weight:400; margin-bottom:6px; }
.form-subtitle { font-size:13px; color:var(--ink-soft); margin-bottom:32px; }
.form-row { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.form-section-label { font-size:11px; letter-spacing:.15em; text-transform:uppercase; color:var(--gold); margin:24px 0 16px; display:flex; align-items:center; gap:10px; }
.form-section-label::before { content:''; display:block; width:20px; height:1px; background:var(--gold); }
.submit-btn { width:100%; padding:16px; border:none; border-radius:14px; background:linear-gradient(135deg,var(--teal),#2d7070); color:#fff; font-family:'DM Sans',sans-serif; font-size:14px; font-weight:500; letter-spacing:.1em; text-transform:uppercase; cursor:pointer; margin-top:28px; transition:all .25s; display:flex; align-items:center; justify-content:center; gap:10px; }
.submit-btn:hover { transform:translateY(-2px); box-shadow:0 12px 30px rgba(26,74,74,.35); }
.submit-btn:disabled { opacity:.55; cursor:not-allowed; transform:none; }
.success-msg { display:none; margin-top:20px; padding:20px 24px; background:rgba(26,74,74,.08); border:1px solid rgba(26,74,74,.2); border-radius:14px; }
.success-msg-title { font-family:'Cormorant Garamond',serif; font-size:20px; color:var(--teal); margin-bottom:6px; }
.success-msg-body { font-size:13px; color:var(--ink-soft); line-height:1.6; }
@media(max-width:900px){.consult-wrap{grid-template-columns:1fr;padding:50px 24px 60px;gap:40px;}.form-row{grid-template-columns:1fr;}.consult-form{padding:32px 24px;}}
</style>

<div class="consult-wrap">
  <div class="consult-left fade-up">
    <div>
      <div class="page-eyebrow">Get in Touch</div>
      <h1 class="page-title">Book a<br/><em>Consultation</em></h1>
      <p class="page-desc">Complete the form and one of our care coordinators will contact you within 2 business hours to confirm your appointment and answer any questions.</p>
    </div>
    <div class="consult-info-cards">
      <div class="info-card">
        <div class="info-card-icon" style="background:rgba(26,74,74,.1)">
          <svg fill="none" viewBox="0 0 24 24" stroke="var(--teal)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M3 5a2 2 0 012-2h3.28a1 1 0 01.948.684l1.498 4.493a1 1 0 01-.502 1.21l-2.257 1.13a11.042 11.042 0 005.516 5.516l1.13-2.257a1 1 0 011.21-.502l4.493 1.498a1 1 0 01.684.949V19a2 2 0 01-2 2h-1C9.716 21 3 14.284 3 6V5z"/></svg>
        </div>
        <div>
          <div class="info-card-title">Phone</div>
          <div class="info-card-body">+91 44 4567 8900<br/>Available Mon–Sat, 8am–8pm</div>
        </div>
      </div>
      <div class="info-card">
        <div class="info-card-icon" style="background:rgba(184,148,83,.1)">
          <svg fill="none" viewBox="0 0 24 24" stroke="var(--gold)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M3 8l7.89 5.26a2 2 0 002.22 0L21 8M5 19h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"/></svg>
        </div>
        <div>
          <div class="info-card-title">Email</div>
          <div class="info-card-body">appointments@aevummedical.com<br/>Responses within 4 hours</div>
        </div>
      </div>
      <div class="info-card">
        <div class="info-card-icon" style="background:rgba(26,74,74,.1)">
          <svg fill="none" viewBox="0 0 24 24" stroke="var(--teal)" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M17.657 16.657L13.414 20.9a1.998 1.998 0 01-2.827 0l-4.244-4.243a8 8 0 1111.314 0z"/><path stroke-linecap="round" stroke-linejoin="round" d="M15 11a3 3 0 11-6 0 3 3 0 016 0z"/></svg>
        </div>
        <div>
          <div class="info-card-title">Location</div>
          <div class="info-card-body">12 Cenotaph Road, Alwarpet<br/>Chennai, Tamil Nadu 600 018</div>
        </div>
      </div>
    </div>
  </div>

  <div class="consult-form fade-up delay-2">
    <div class="form-title">Request Appointment</div>
    <div class="form-subtitle">All fields marked * are required.</div>

    <div class="form-section-label">Personal Details</div>
    <div class="form-row">
      <div class="form-group"><label class="form-label">First Name *</label><input class="form-input" type="text" id="fname" placeholder="Arjun"/></div>
      <div class="form-group"><label class="form-label">Last Name *</label><input class="form-input" type="text" id="lname" placeholder="Kumar"/></div>
    </div>
    <div class="form-row" style="margin-top:14px">
      <div class="form-group"><label class="form-label">Phone Number *</label><input class="form-input" type="tel" id="phone" placeholder="+91 98765 43210"/></div>
      <div class="form-group"><label class="form-label">Email Address</label><input class="form-input" type="email" id="email" placeholder="arjun@example.com"/></div>
    </div>
    <div class="form-row" style="margin-top:14px">
      <div class="form-group"><label class="form-label">Date of Birth</label><input class="form-input" type="date" id="dob"/></div>
      <div class="form-group"><label class="form-label">Gender</label>
        <select class="form-input" id="gender">
          <option value="">Select…</option>
          <option>Male</option><option>Female</option><option>Other</option><option>Prefer not to say</option>
        </select>
      </div>
    </div>

    <div class="form-section-label">Appointment Details</div>
    <div class="form-row">
      <div class="form-group"><label class="form-label">Department *</label>
        <select class="form-input" id="dept">
          <option value="">Select Department…</option>
          <option>Cardiology</option><option>Neurology</option><option>Oncology</option>
          <option>Orthopaedics</option><option>Gastroenterology</option><option>Obstetrics &amp; Gynaecology</option>
          <option>Pulmonology</option><option>Paediatrics</option><option>Radiology</option><option>General Medicine</option>
        </select>
      </div>
      <div class="form-group"><label class="form-label">Preferred Date *</label><input class="form-input" type="date" id="apptdate"/></div>
    </div>
    <div class="form-row" style="margin-top:14px">
      <div class="form-group"><label class="form-label">Preferred Time</label>
        <select class="form-input" id="time">
          <option value="">Any Time</option>
          <option>Morning (8am–12pm)</option><option>Afternoon (12pm–4pm)</option><option>Evening (4pm–7pm)</option>
        </select>
      </div>
      <div class="form-group"><label class="form-label">Consultation Type</label>
        <select class="form-input" id="type">
          <option>In-Person</option><option>Video Consultation</option>
        </select>
      </div>
    </div>
    <div class="form-group" style="margin-top:14px">
      <label class="form-label">Describe your concern or symptoms</label>
      <textarea class="form-input" id="concern" rows="4" placeholder="Please briefly describe your symptoms or reason for consultation…"></textarea>
    </div>

    <button class="submit-btn" id="submitBtn" onclick="submitForm()">
      <svg fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" width="18"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
      <span id="submitText">Confirm Appointment Request</span>
    </button>
    <div class="success-msg" id="successMsg">
      <div class="success-msg-title">&#10003; Request Received</div>
      <div class="success-msg-body">Thank you. Our care coordination team will contact you within 2 business hours to confirm your appointment details and any pre-consultation instructions.</div>
    </div>
  </div>
</div>

<script>
function submitForm(){
  const fname=document.getElementById('fname').value.trim();
  const phone=document.getElementById('phone').value.trim();
  const dept=document.getElementById('dept').value;
  const apptdate=document.getElementById('apptdate').value;
  if(!fname||!phone||!dept||!apptdate){
    alert('Please fill in all required fields (Name, Phone, Department and Preferred Date).');
    return;
  }
  const btn=document.getElementById('submitBtn');
  btn.disabled=true;
  document.getElementById('submitText').textContent='Submitting…';
  setTimeout(()=>{
    btn.style.display='none';
    const msg=document.getElementById('successMsg');
    msg.style.display='block';
    msg.scrollIntoView({behavior:'smooth',block:'nearest'});
  },1000);
}
// Set min date to today
const today=new Date().toISOString().split('T')[0];
document.getElementById('apptdate').min=today;
</script>
"""

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def home():
    return page("AI Health Predictor", "", HOME_HTML)

@app.route('/specialties')
def specialties():
    return page("Specialties", "specialties", SPECIALTIES_HTML)

@app.route('/physicians')
def physicians():
    return page("Our Physicians", "physicians", PHYSICIANS_HTML)

@app.route('/research')
def research():
    return page("Research", "research", RESEARCH_HTML)

@app.route('/about')
def about():
    return page("About Us", "about", ABOUT_HTML)

@app.route('/consultation')
def consultation():
    return page("Book Consultation", "consultation", CONSULTATION_HTML)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    symptoms = data.get('symptoms', '').strip()
    if not symptoms:
        return jsonify({'error': 'No symptoms provided.'}), 400
    try:
        prediction = predict_disease(symptoms)
        return jsonify({'prediction': prediction})
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=False, threaded=True)
