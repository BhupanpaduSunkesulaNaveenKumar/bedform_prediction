import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import io
import csv
import base64
import tensorflow as tf
import joblib
import xgboost
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
st.set_page_config(page_title="BedForm Predictor", page_icon="🌊", layout="centered")

# CSS  STYLES
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, .stApp { background: #f0f8ff !important; font-family: 'Inter', sans-serif; }
.block-container { padding-top: 0 !important; max-width: 860px !important; }
#MainMenu, footer, header { visibility: hidden; }

/* Animated background */
.wave-bg {
    position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none; z-index: 0;
    background: linear-gradient(135deg, #f0f8ff 0%, #e8f4ff 40%, #ddeeff 100%);
}
.wave-bg::before {
    content: '';
    position: absolute; top: -40%; left: -20%;
    width: 60%; height: 60%;
    background: radial-gradient(circle, rgba(147,210,255,0.35) 0%, transparent 70%);
    animation: drift1 12s ease-in-out infinite alternate;
    border-radius: 50%;
}
.wave-bg::after {
    content: '';
    position: absolute; bottom: -20%; right: -10%;
    width: 50%; height: 55%;
    background: radial-gradient(circle, rgba(180,225,255,0.28) 0%, transparent 70%);
    animation: drift2 16s ease-in-out infinite alternate;
    border-radius: 50%;
}
@keyframes drift1 {
    0%   { transform: translate(0, 0) scale(1); }
    100% { transform: translate(6%, 8%) scale(1.08); }
}
@keyframes drift2 {
    0%   { transform: translate(0, 0) scale(1); }
    100% { transform: translate(-5%, -6%) scale(1.06); }
}
.wave { display: none; }
 
/* Card */
.card {
    background: rgba(255,255,255,0.82);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(100,180,255,0.25);
    border-radius: 20px;
    padding: 32px 36px;
    margin-bottom: 20px;
    position: relative; z-index: 1;
    box-shadow: 0 8px 32px rgba(0,120,220,0.08);
}

/* Title */
.app-title {
    text-align: center; margin-bottom: 6px;
    font-size: 2rem; font-weight: 700;
    color: #0369a1; letter-spacing: 1px;
}
.app-sub {
    text-align: center; font-size: 0.82rem;
    color: #64a8d4; margin-bottom: 28px; letter-spacing: 0.5px;
}

/* Section label */
.slabel {
    font-size: 0.68rem; font-weight: 600; letter-spacing: 2px;
    text-transform: uppercase; color: #0284c7; margin-bottom: 14px;
    padding-bottom: 6px; border-bottom: 1px solid rgba(0,130,199,0.15);
}

/* Input overrides */
div[data-testid="stTextInput"] label {
    font-size: 0.82rem !important; color: #374151 !important; font-weight: 500 !important;
}
input[type="number"], input[type="text"] {
    border: 1px solid #bfdbfe !important; border-radius: 10px !important;
    background: #ffffff !important; color: #1e3a5f !important;
    font-size: 0.9rem !important;
}
input[type="text"]:focus{ border-color: #0284c7 !important; box-shadow: 0 0 0 3px rgba(2,132,199,0.12) !important; }
div[data-testid="stSelectbox"] > div > div {
    border: 1px solid #bfdbfe !important; border-radius: 10px !important;
    background: #ffffff !important; color: #1e3a5f !important;
    font-size: 0.9rem !important;
}
div[data-testid="stSelectbox"] > div > div:focus-within {
    border-color: #0284c7 !important; box-shadow: 0 0 0 3px rgba(2,132,199,0.12) !important;
}
/* Chips */
.chips { display:flex; gap:8px; flex-wrap:wrap; margin:16px 0; }
.chip {
    flex:1; min-width:80px; background:rgba(224,240,255,0.8);
    border:1px solid rgba(0,130,199,0.2); border-radius:12px;
    padding:10px 8px; text-align:center;
}
.chip-lbl { font-size:0.58rem; color:#0284c7; letter-spacing:1px; display:block; margin-bottom:3px; text-transform:uppercase; }
.chip-val { font-size:0.95rem; font-weight:700; color:#1e3a5f; }

/* Button */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #0284c7, #38bdf8) !important;
    color: white !important; font-weight: 600 !important;
    font-size: 0.88rem !important; border: none !important;
    border-radius: 12px !important; padding: 13px 20px !important;
    width: 100% !important; letter-spacing: 1px !important;
    box-shadow: 0 4px 16px rgba(2,132,199,0.3) !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stButton"] > button:hover {
    box-shadow: 0 8px 24px rgba(2,132,199,0.45) !important;
    transform: translateY(-1px) !important;
}
/* Remove + / − buttons from number input */
button[data-baseweb="button"]{
    display:none !important;
}


/* Result card */
.result-card {
    text-align:center; padding:28px;
    background: rgba(255,255,255,0.9);
    border: 1px solid rgba(0,130,199,0.2);
    border-radius: 18px; margin-bottom:20px;
    box-shadow: 0 6px 24px rgba(0,120,200,0.1);
}
.bedform-img{width:120px;height:70px;margin:0 auto 12px auto;border-radius:10px;overflow:hidden;border:2px solid #e2e8f0;box-shadow:0 4px 12px rgba(0,0,0,0.08);}
.bedform-img img{width:100%;height:100%;object-fit:contain;}
.r-emoji { font-size:4rem; display:block; margin-bottom:8px; }
.r-class { font-size:1.5rem; font-weight:700; color:#0369a1; margin-bottom:6px; }
.r-conf  { font-size:2.2rem; font-weight:700; color:#0284c7; }
.r-lbl   { font-size:0.65rem; color:#94a3b8; letter-spacing:2px; text-transform:uppercase; }
.regime-lower { display:inline-block; padding:4px 14px; border-radius:50px; font-size:0.7rem; font-weight:600;
                background:rgba(34,197,94,0.1); border:1px solid rgba(34,197,94,0.3); color:#16a34a; margin-top:8px; }
.regime-upper { display:inline-block; padding:4px 14px; border-radius:50px; font-size:0.7rem; font-weight:600;
                background:rgba(249,115,22,0.1); border:1px solid rgba(249,115,22,0.3); color:#ea580c; margin-top:8px; }

/* History table */
.htable { width:100%; border-collapse:collapse; font-size:0.8rem; }
.htable th { background:rgba(0,130,199,0.08); color:#0284c7; font-size:0.62rem; letter-spacing:1.5px;
             text-transform:uppercase; padding:10px 12px; text-align:left; }
.htable td { padding:9px 12px; border-bottom:1px solid rgba(0,130,199,0.07); color:#374151; }
.htable tr:hover td { background:rgba(0,130,199,0.03); }

</style>

<!-- Wave background -->
<div class="wave-bg">
    <div class="wave"></div>
    <div class="wave"></div>
    <div class="wave"></div>
</div>
""", unsafe_allow_html=True)


# SESSION STATE 

for k, v in [("page","input"), ("history",[]), ("result",None), ("chat_open",False), ("chat_msgs",[])]:
    if k not in st.session_state: st.session_state[k] = v
   
# --  LOAD MODELS & SCALER    

@st.cache_resource
def load_models():

    ann_model = Sequential([
        Dense(128, activation='relu', input_shape=(6,)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(6, activation='softmax')
    ])

    ann_model.load_weights("models/ann_model.weights.h5")

    xgb_model = joblib.load("models/xgb_model.pkl")

    scaler = joblib.load("models/scaler.pkl")

    return ann_model, xgb_model, scaler


ann_model, xgb_model, scaler = load_models()

#  BEDFORM DATA 

BEDFORMS = {
    0: {"name":"Plane Bed ","emoji":"🟦","regime":"lower","acc":83.9,"desc":"Flat sediment bed with nearly uniform flow and minimal bedform development."},
    1: {"name":"Ripples",          "emoji":"〰️","regime":"lower","acc":98.4,"desc":"Small-scale bedforms formed under lower flow velocities."},
    2: {"name":"Dunes",            "emoji":"🌊","regime":"lower","acc":83.8,"desc":"Large asymmetric bedforms migrating downstream under subcritical flow."},
    3: {"name":"Antidunes",       "emoji":"🌀","regime":"upper","acc":63.3,"desc":"Bedforms that move upstream and remain in phase with water surface waves."},
    4: {"name":"Transition",        "emoji":"🔀","regime":"mixed","acc":70.9,"desc":"Intermediate regime between dunes and upper plane bed conditions."},
    5: {"name":"ChutePools",  "emoji":"💨","regime":"upper","acc":100.0,"desc":"Highly energetic flow regime with alternating chutes and hydraulic jumps."},
}
COLORS = ["#0ea5e9","#38bdf8","#0284c7","#7dd3fc","#f97316","#fb923c","#fdba74"]
BEDFORM_IMAGES = {
    0: "images/planes.jpeg",
    1: "images/ripples.jpeg",
    2: "images/dunes.jpeg",
    3: "images/antidunes.jpeg",
    4: "images/transition.jpeg",
    5: "images/chutepools.jpeg"
}
#  COMPUTE FEATURES

def compute_features(Q, B, D, slope, d, G):

    g = 9.81
    nu = 1e-6
    G = 2.65

    V = Q / (B * D + 1e-10)

    Fr = V / (np.sqrt(g * D) + 1e-10)

    tau_b_star = (D * slope) / ((G - 1) * d + 1e-10)

    Y_star = D / (d + 1e-10)

    d_star = d * (((G - 1) * g) / (nu ** 2)) ** (1/3)

    return V, Fr, tau_b_star, Y_star, d_star



def predict_bedform(I, Fr, tau, Y_star, d_star, G):

    data = pd.DataFrame(
        [[I, Fr, tau, Y_star, d_star, G]],
        columns=["I","Fr","tau_b_star","Y_star","d_star","G"]
    )

    scaled = scaler.transform(data)

    ann_prob = ann_model.predict(scaled, verbose = 0)

    xgb_prob = xgb_model.predict_proba(scaled)

    ensemble = 0.4 * ann_prob + 0.6 * xgb_prob

    return ensemble[0]



# PAGE 1 — INPUT

if st.session_state.page == "input":

    st.markdown("""
    <div style="text-align:center; padding:36px 0 10px; position:relative; z-index:1;">
        <div style="font-size:3rem; margin-bottom:8px;">🌊</div>
        <div class="app-title">BEDFORM  PREDICTOR</div>
        <div class="app-sub"></div>
    </div>
    """, unsafe_allow_html=True)

    
    st.markdown('<div class="slabel">Input Parameters</div>', unsafe_allow_html=True)
    stream_type = st.selectbox( "Stream Type", ["Laboratory / Flume Stream","Natural Stream"] )
    I = 1 if stream_type == "Natural Stream" else -1
    
    c1, c2 = st.columns(2)
    with c1:
       Q_str = st.text_input("Discharge Q (m³/s)", value="1.0")
       try: Q = float(Q_str)
       except: 
           st.error("⚠️ Invalid Discharge Q") 
           Q= 1.0 
       B_str = st.text_input("Channel Width B (m)", value="1.0")
       try: B = float(B_str)
       except: 
           st.error("⚠️ Invalid Channel Width B") 
           B= 1.0 
       D_str = st.text_input("Flow Depth D (m)", value="0.5")
       try: D = float(D_str)
       except: 
              st.error("⚠️ Invalid Flow Depth D") 
              D= 0.5


    with c2:
        slope_str = st.text_input("Channel Slope Sf", value="0.001")
        try: slope = float(slope_str)
        except:
          st.error("⚠️ Invalid Channel Slope Sf")
          slope = 0.001
        d_str = st.text_input("Particle Size d (m)", value="0.0005")
        try: d = float(d_str)
        except:
            st.error("⚠️ Invalid Particle Size d")
            d = 0.0005
        G_str = st.text_input("Specific Gravity G", value="2.65")
        try: G = float(G_str)
        except:
            st.error("⚠️ Invalid Specific Gravity G")
            G = 2.65
    V , Fr, shields, Y_star, d_star =compute_features(Q, B, D, slope, d, G)
    flow_color = "#ea580c" if Fr > 1 else "#16a34a"
    flow_label = "⚠️ SUPERCRITICAL" if Fr > 1 else " SUBCRITICAL"

    st.markdown(f"""
    <div class="slabel" style="margin-top:20px;">Computed Dimensionless Parameters</div>
    <div class="chips">
        <div class="chip"><span class="chip-lbl">Flow Velocity(V)</span><span class="chip-val">{V:.3f}</span></div>
        <div class="chip"><span class="chip-lbl">Froude Number(Fr)</span><span class="chip-val">{Fr:.3f}</span></div>
        <div class="chip"><span class="chip-lbl">Shields Parameter(ψb*)</span><span class="chip-val">{shields:.2f}</span></div>
        <div class="chip"><span class="chip-lbl">Relative Roughness(Y*)</span><span class="chip-val">{min(Y_star,99999):.0f}</span></div>
        <div class="chip"><span class="chip-lbl">Dimensionless Particle Size(d*)</span><span class="chip-val">{d_star:.1f}</span></div>
        <div class="chip"><span class="chip-lbl">Specific Gravity(G)</span><span class="chip-val">{G:.2f}</span></div>
    </div>
    <div style="text-align:center;font-size:0.75rem;color:{flow_color};letter-spacing:1px;margin-bottom:8px;">
        {flow_label} — Fr = {Fr:.3f}
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("  PREDICT BEDFORM ", use_container_width=True):
        V, Fr, tau_b_star, Y_star, d_star = compute_features(Q, B, D, slope, d, G)
        probs = predict_bedform(I, Fr, tau_b_star, Y_star, d_star, G)
        idx = int(np.argmax(probs))
        bd = BEDFORMS[idx]
        st.session_state.result = {"idx":idx,"name":bd["name"],"emoji":bd["emoji"],"desc":bd["desc"],"conf":float(probs[idx]),"probs":probs.tolist(),"regime":bd["regime"],"V":V,"Q":Q,"B":B,"D":D,"slope":slope,"d":d,"G":G,"Fr":round(Fr,3),"tau":round(tau_b_star,3),"Y_star":round(Y_star,3),"d_star":round(d_star,3),"time":datetime.now().strftime("%H:%M:%S")}
        st.session_state.history.append({"#":len(st.session_state.history)+1,"Bedform":bd["emoji"]+" "+bd["name"],"Confidence":f"{probs[idx]*100:.1f}%","V (m/s)":round(V,3),"Fr":round(Fr,3),"Shields":round(tau_b_star,3),"Y*":round(Y_star,3),"d*":round(d_star,3),"Regime":"Upper" if bd["regime"]=="upper" else "Lower","Time":datetime.now().strftime("%H:%M:%S")})
        st.session_state.page = "results"
        st.rerun()


# PAGE 2 — RESULTS

elif st.session_state.page == "results":
    r  = st.session_state.result
    bd = BEDFORMS[r["idx"]]
    conf_pct = r["conf"] * 100

    # Nav buttons
    c1, c2, c3 = st.columns([1,1,1])
    with c1:
        if st.button("← Back to Input"): st.session_state.page="input"; st.rerun()
    with c3:
        if st.button(" View History →"): st.session_state.page="history"; st.rerun()
    with open(BEDFORM_IMAGES[r["idx"]], "rb") as f:
        img = base64.b64encode(f.read()).decode()   
    # Result card
    regime_cls = "regime-upper" if r["regime"]=="upper" else "regime-lower"
    regime_lbl = "Upper Regime" if r["regime"]=="upper" else "Lower Regime"
    st.markdown(f"""
    <div class="result-card">
    <div class="bedform-img">
    <img src="data:image/jpeg;base64,{img}">
    </div>
    <div class="r-class">{r['name']}</div>
    <div style="font-size:0.8rem;color:#64748b;margin-bottom:14px;">{r['desc']}</div>
    <span class="{regime_cls}">{regime_lbl}</span>
    <div style="margin-top:14px;font-size:0.75rem;color:#94a3b8;">
        V={r['V']} m/s | Fr={r['Fr']} | τ*={r['tau']} | Y*={r['Y_star']} | d*={r['d_star']}
    </div>
</div>
""", unsafe_allow_html=True)

    # Pie chart
    labels = [BEDFORMS[i]["emoji"]+" "+BEDFORMS[i]["name"] for i in range(6)]
    values = [round(p*100, 2) for p in r["probs"]]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.45,
        marker=dict(colors=COLORS, line=dict(color="white", width=2)),
        textinfo="label+percent",
        textfont=dict(size=11),
        hovertemplate="<b>%{label}</b><br>Probability: %{value:.1f}%<extra></extra>"
    ))
    fig.update_layout(
        title=dict(text="Class Probabilities", x=0.5, font=dict(size=14, color="#0369a1")),
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.0)",
        legend=dict(font=dict(size=10), orientation="v"),
        margin=dict(t=50, b=20, l=20, r=20),
        height=420
    )
    st.plotly_chart(fig, use_container_width=True)


# PAGE 3 — HISTORY

elif st.session_state.page == "history":
    c1, c2 = st.columns([1,4])
    with c1:
        if st.button("← Back"): st.session_state.page="results"; st.rerun()

    
    st.markdown('<div class="slabel">Prediction History</div>', unsafe_allow_html=True)

    if st.session_state.history:
        h    = st.session_state.history
        cols = list(h[0].keys())
        th   = "".join(f"<th>{c}</th>" for c in cols)
        rows = "".join(
            "<tr>"+"".join(f"<td>{row[c]}</td>" for c in cols)+"</tr>"
            for row in reversed(h)
        )
        st.markdown(f"""
        <table class="htable">
            <thead><tr>{th}</tr></thead>
            <tbody>{rows}</tbody>
        </table>
        <div style="margin-top:10px;font-size:0.72rem;color:#94a3b8;">{len(h)} prediction{'s' if len(h)!=1 else ''} this session</div>
        """, unsafe_allow_html=True)

        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=cols)
        w.writeheader(); w.writerows(h)
        st.download_button("Download CSV", out.getvalue(), "bedform_history.csv", "text/csv")
    else:
        st.markdown("""
        <div style="text-align:center;padding:60px;color:#94a3b8;">
            <div style="font-size:2.5rem;margin-bottom:10px;">📭</div>
            <div>No predictions yet. Go to Input page first.</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

