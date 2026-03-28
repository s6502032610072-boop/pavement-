"""
AASHTO 1993 Pavement Design — Flexible + Rigid
ออกแบบผิวทางลาดยาง และ ผิวทางคอนกรีต ตามวิธี AASHTO 1993
กรมทางหลวง - Department of Highways Thailand
"""

import streamlit as st
import numpy as np
import math
import plotly.graph_objects as go
import pandas as pd
from scipy.optimize import brentq

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AASHTO 1993 | ออกแบบผิวทาง",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');
html,body,[class*="css"]{font-family:'Sarabun',sans-serif;}
h1,h2,h3,h4{font-family:'Sarabun',sans-serif;}
.stApp{background:linear-gradient(135deg,#0d1117 0%,#161b22 100%);}

/* ── Mode toggle pills ── */
.mode-flex{
    background:linear-gradient(135deg,#1a3a5c,#0d2137);
    border:2px solid #0d74e7; border-radius:12px;
    padding:24px 28px; margin-bottom:20px;
    box-shadow:0 4px 24px rgba(13,97,166,.35);
}
.mode-flex h1{color:#e6f3ff;font-size:1.7rem;font-weight:700;margin:0 0 4px 0;}
.mode-flex p{color:#7ab3d4;margin:0;font-size:.9rem;}

.mode-rigid{
    background:linear-gradient(135deg,#2a1a3e,#1a0d2e);
    border:2px solid #8a4db8; border-radius:12px;
    padding:24px 28px; margin-bottom:20px;
    box-shadow:0 4px 28px rgba(106,61,138,.35);
}
.mode-rigid h1{color:#f0e6ff;font-size:1.7rem;font-weight:700;margin:0 0 4px 0;}
.mode-rigid p{color:#b07ad4;margin:0;font-size:.9rem;}

/* ── KPI cards ── */
.kpi-flex{background:linear-gradient(135deg,#1a2e1a,#0f1f0f);border:1px solid #2d6b2d;
          border-radius:10px;padding:16px;text-align:center;}
.kpi-flex .lbl{color:#7dd87d;font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;}
.kpi-flex .val{color:#c8f5c8;font-family:'IBM Plex Mono',monospace;font-size:1.7rem;font-weight:700;}
.kpi-flex .unt{color:#7dd87d;font-size:.78rem;}

.kpi-rigid{background:linear-gradient(135deg,#1a1a2e,#0f0f1f);border:1px solid #6a3d8a;
           border-radius:10px;padding:16px;text-align:center;}
.kpi-rigid .lbl{color:#b07ad4;font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;}
.kpi-rigid .val{color:#e8c8ff;font-family:'IBM Plex Mono',monospace;font-size:1.7rem;font-weight:700;}
.kpi-rigid .unt{color:#b07ad4;font-size:.78rem;}

.kpi-blue{background:linear-gradient(135deg,#1a2a3e,#0f1a2d);border:1px solid #2d5a8a;
          border-radius:10px;padding:16px;text-align:center;}
.kpi-blue .lbl{color:#7ab3d4;font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:1px;}
.kpi-blue .val{color:#b3d9f5;font-family:'IBM Plex Mono',monospace;font-size:1.7rem;font-weight:700;}
.kpi-blue .unt{color:#7ab3d4;font-size:.78rem;}

/* ── Section header ── */
.sh-flex{background:linear-gradient(90deg,#1e3a5f,transparent);border-left:4px solid #0d74e7;
         padding:7px 13px;border-radius:0 7px 7px 0;margin:13px 0 9px 0;}
.sh-flex h3{color:#a8d0f0;margin:0;font-size:.92rem;font-weight:600;}
.sh-rigid{background:linear-gradient(90deg,#2a1a3e,transparent);border-left:4px solid #8a4db8;
          padding:7px 13px;border-radius:0 7px 7px 0;margin:13px 0 9px 0;}
.sh-rigid h3{color:#d0a0f0;margin:0;font-size:.92rem;font-weight:600;}

/* ── Layer boxes ── */
.lb{border-radius:6px;padding:10px 14px;margin:5px 0;
    font-family:'IBM Plex Mono',monospace;font-size:.81rem;
    display:flex;justify-content:space-between;align-items:center;}
.lb-wear{background:#1a1505;border:1px solid #c8a020;color:#f0d060;}
.lb-bind{background:#1a1200;border:1px solid #8a7020;color:#d4b84a;}
.lb-base{background:#0d1a0d;border:1px solid #4a7a4a;color:#8ac88a;}
.lb-sub {background:#0f0f1a;border:1px solid #4a4a8a;color:#8a8ac8;}
.lb-sel {background:#1a1015;border:1px solid #7a4a6a;color:#c88ab8;}
.lb-sg  {background:#1a0f0a;border:1px solid #8a5a3a;color:#c8a07a;}
.lb-pcc {background:#1a1a22;border:2px solid #9a8ab8;color:#d8c8f5;}

.formula-box{background:#0a0f1a;border:1px solid #1e3a5f;border-radius:8px;
             padding:14px;font-family:'IBM Plex Mono',monospace;
             font-size:.78rem;color:#7ab3d4;line-height:2.0;}
.formula-box-r{background:#0a0810;border:1px solid #3a1a5e;border-radius:8px;
              padding:14px;font-family:'IBM Plex Mono',monospace;
              font-size:.78rem;color:#b07ad4;line-height:2.0;}
.info-box{background:#111d2e;border:1px solid #1e3a5f;border-radius:8px;
          padding:14px;font-size:.84rem;color:#8aafcc;line-height:1.7;}
.info-box-r{background:#120a1e;border:1px solid #3a1a5e;border-radius:8px;
            padding:14px;font-size:.84rem;color:#b09ac8;line-height:1.7;}

[data-testid="stSidebar"]{background:#0d1117;border-right:1px solid #1e3a5f;}
.stTabs [data-baseweb="tab-list"]{background:#111d2e;border-radius:8px;padding:4px;}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SHARED CONSTANTS & FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
ZR_TABLE = {
    50:-0.000,60:-0.253,70:-0.524,75:-0.674,80:-0.842,
    85:-1.037,90:-1.282,91:-1.341,92:-1.405,93:-1.476,
    94:-1.555,95:-1.645,96:-1.751,97:-1.881,98:-2.054,
    99:-2.327,99.9:-3.090,
}
DRAIN_COEFF = {
    "ดีเยี่ยม (< 2 ชม.)":  {"< 1%":1.40,"1-5%":1.35,"5-25%":1.30,"> 25%":1.20},
    "ดี (2-24 ชม.)":        {"< 1%":1.35,"1-5%":1.25,"5-25%":1.15,"> 25%":1.00},
    "ปานกลาง (1-7 วัน)":   {"< 1%":1.25,"1-5%":1.15,"5-25%":1.05,"> 25%":0.80},
    "แย่ (1-4 สัปดาห์)":   {"< 1%":1.15,"1-5%":1.05,"5-25%":0.80,"> 25%":0.60},
    "แย่มาก (> 1 เดือน)":  {"< 1%":1.05,"1-5%":0.95,"5-25%":0.75,"> 25%":0.40},
}
J_TABLE = {
    "JPCP ไม่มี Dowel / ไม่มี Shoulder ผิวทาง":    3.8,
    "JPCP มี Dowel / ไม่มี Shoulder ผิวทาง":        3.2,
    "JPCP ไม่มี Dowel / มี Tied Concrete Shoulder": 3.2,
    "JPCP มี Dowel / มี Tied Concrete Shoulder":     2.8,
    "JRCP (Jointed Reinforced)":                      3.0,
    "CRCP (Continuously Reinforced)":                 2.9,
    "กำหนดเอง":                                      3.2,
}
CD_TABLE = {
    "ดีเยี่ยม (< 2 ชม.) — Cd=1.25": 1.25,
    "ดี (2-24 ชม.) — Cd=1.20":       1.20,
    "ปานกลาง (1-7 วัน) — Cd=1.00":  1.00,
    "แย่ (1-4 สัปดาห์) — Cd=0.80":  0.80,
    "แย่มาก (> 1 เดือน) — Cd=0.60": 0.60,
}
DRAIN_KEYS = list(DRAIN_COEFF.keys())
SAT_KEYS   = ["< 1%","1-5%","5-25%","> 25%"]

R_PRESETS = {
    "ทางหลวงพิเศษ (R=99%)":99,"ทางหลวงระหว่างเมือง (R=95%)":95,
    "ทางหลวงสายหลัก (R=90%)":90,"ทางหลวงสายรอง (R=85%)":85,
    "ถนนในเมืองสายหลัก (R=95%)":95,"ถนนในเมืองสายรอง (R=80%)":80,"กำหนดเอง":90,
}

def get_ZR(r):
    lv = sorted(ZR_TABLE.keys())
    if r<=lv[0]:  return ZR_TABLE[lv[0]]
    if r>=lv[-1]: return ZR_TABLE[lv[-1]]
    for i in range(len(lv)-1):
        if lv[i]<=r<=lv[i+1]:
            return ZR_TABLE[lv[i]]+(ZR_TABLE[lv[i+1]]-ZR_TABLE[lv[i]])*(r-lv[i])/(lv[i+1]-lv[i])

def cbr_to_MR(c):  return 1500.0*c
def cbr_to_k(c):   return 2.55*(c**0.7)
def MR_to_k(mr):   return mr/19.4

# ── Flexible ──────────────────────────────────────────────────────────────────
def flex_eq(SN, W18, ZR, S0, dpsi, MR):
    try:
        t1 = ZR*S0
        t2 = 9.36*math.log10(SN+1)-0.20
        t3 = math.log10(dpsi/(4.2-1.5))/(0.40+1094/((SN+1)**5.19))
        t4 = 2.32*math.log10(MR)-8.07
        return (t1+t2+t3+t4)-math.log10(W18)
    except: return float('inf')

def solve_SN(W18,ZR,S0,dpsi,MR):
    try:    return brentq(flex_eq,0.01,30,args=(W18,ZR,S0,dpsi,MR),xtol=1e-6,maxiter=300)
    except: return None

# ── Rigid ─────────────────────────────────────────────────────────────────────
def rigid_eq(D, W18, ZR, S0, dpsi, pt, Sc, Cd, J, Ec, k):
    try:
        if D<=0: return -float('inf')
        t1 = ZR*S0
        t2 = 7.35*math.log10(D+1)-0.06
        t3 = math.log10(dpsi/(4.5-1.5))/(1+1.624e7/((D+1)**8.46))
        den2 = D**0.75-18.42/((Ec/k)**0.25)
        if den2<=0: return float('inf')
        num  = Sc*Cd*(D**0.75-1.132)
        den  = 215.63*J*den2
        if num<=0 or den<=0: return float('inf')
        t4 = (4.22-0.32*pt)*math.log10(num/den)
        return (t1+t2+t3+t4)-math.log10(W18)
    except: return float('inf')

def solve_D(W18,ZR,S0,dpsi,pt,Sc,Cd,J,Ec,k):
    try:    return brentq(rigid_eq,4,36,args=(W18,ZR,S0,dpsi,pt,Sc,Cd,J,Ec,k),xtol=1e-5,maxiter=500)
    except: return None

def W18_from_D(D,ZR,S0,dpsi,pt,Sc,Cd,J,Ec,k):
    try:
        t1=ZR*S0; t2=7.35*math.log10(D+1)-0.06
        t3=math.log10(dpsi/(4.5-1.5))/(1+1.624e7/((D+1)**8.46))
        den2=D**0.75-18.42/((Ec/k)**0.25)
        if den2<=0: return 0
        num=Sc*Cd*(D**0.75-1.132); den=215.63*J*den2
        if num<=0 or den<=0: return 0
        t4=(4.22-0.32*pt)*math.log10(num/den)
        return 10**(t1+t2+t3+t4)
    except: return 0

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Mode + Shared Traffic + Reliability
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:10px 0 4px 0;">
        <div style="font-size:2rem;">🛣️</div>
        <div style="font-weight:700;font-size:1rem;letter-spacing:1px;color:#a0c8e8;">AASHTO 1993</div>
        <div style="font-size:.72rem;color:#4a7a9b;">Pavement Design System</div>
    </div><hr style="border-color:#1e3a5f;margin:8px 0;">
    """, unsafe_allow_html=True)

    mode = st.radio("🔀 เลือกประเภทผิวทาง",
                    ["🛣️ ผิวทางลาดยาง (Flexible)", "🏗️ ผิวทางคอนกรีต (Rigid)"],
                    horizontal=False)
    is_flex = mode.startswith("🛣️")

    sh_cls = "sh-flex" if is_flex else "sh-rigid"

    st.markdown(f'<div class="{sh_cls}"><h3>🚛 ปริมาณจราจร (W18)</h3></div>', unsafe_allow_html=True)
    w18_mode = st.radio("วิธีกรอก", ["W18 โดยตรง","คำนวณจาก AADT"], horizontal=True)
    if w18_mode == "W18 โดยตรง":
        W18 = st.number_input("W18 (ESAL)", 1e4, 1e9, 5e6, format="%.2e", step=1e5)
    else:
        AADT  = st.number_input("AADT (คัน/วัน)", 100, 200000, 8000, 500)
        T_pct = st.number_input("% รถบรรทุก", 1.0, 60.0, 15.0, 1.0)
        DL    = st.number_input("อายุออกแบบ (ปี)", 5, 50, 20, 5)
        TF    = st.number_input("Truck Factor", 0.1, 5.0, 0.50, 0.05)
        GR    = st.number_input("Growth Rate (%/ปี)", 0.0, 10.0, 3.0, 0.5)
        GF    = ((1+GR/100)**DL-1)/(GR/100) if GR>0 else float(DL)
        W18   = AADT*(T_pct/100)*365*GF*TF
        st.info(f"W18 = {W18:,.0f} ESAL")

    st.markdown(f'<div class="{sh_cls}"><h3>📊 ความน่าเชื่อถือ</h3></div>', unsafe_allow_html=True)
    R_pre = st.selectbox("ประเภททาง", list(R_PRESETS.keys()))
    if R_pre == "กำหนดเอง":
        reliability = st.slider("Reliability (%)", 50, 99, 90)
    else:
        reliability = R_PRESETS[R_pre]
        st.info(f"R = {reliability}%")
    ZR = get_ZR(reliability)
    s0_def = 0.45 if is_flex else 0.35
    S0 = st.number_input("S₀", 0.25, 0.60, s0_def, 0.01,
                          help="Flexible: 0.40-0.50 | Rigid: 0.30-0.40")

    st.markdown(f'<div class="{sh_cls}"><h3>📉 Serviceability</h3></div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    pi_def = 4.2 if is_flex else 4.5
    pi_val = c1.number_input("pᵢ", 3.5, 5.0, pi_def, 0.1)
    pt_val = c2.number_input("pₜ", 1.5, 3.5, 2.5, 0.1)
    dpsi   = pi_val - pt_val
    st.info(f"ΔPSI = {dpsi:.1f}")

    st.markdown(f'<div class="{sh_cls}"><h3>🏔️ ดินพื้นทาง</h3></div>', unsafe_allow_html=True)
    soil_m = st.radio("กรอก MR/k จาก", ["CBR (%)","MR (psi)","k (pci)"], horizontal=True)
    if soil_m == "CBR (%)":
        CBR_sg = st.number_input("CBR (%)", 1.0, 30.0, 5.0, 0.5)
        MR_sg  = cbr_to_MR(CBR_sg)
        k_sg   = cbr_to_k(CBR_sg)
        st.info(f"MR={MR_sg:,.0f} psi | k≈{k_sg:.1f} pci")
    elif soil_m == "MR (psi)":
        MR_sg  = float(st.number_input("MR (psi)", 1000, 30000, 7500, 250))
        CBR_sg = MR_sg/1500; k_sg = MR_to_k(MR_sg)
        st.info(f"k≈{k_sg:.1f} pci")
    else:
        k_sg   = float(st.number_input("k (pci)", 30, 500, 100, 10))
        MR_sg  = k_sg*19.4; CBR_sg = MR_sg/1500
        st.info(f"MR≈{MR_sg:,.0f} psi")

    # ── Flexible extra ────────────────────────────────────────────────────────
    if is_flex:
        st.markdown(f'<div class="{sh_cls}"><h3>🏗️ วัสดุทั้ง 5 ชั้น</h3></div>', unsafe_allow_html=True)
        LAYER_DEFS = [
            {"no":1,"lbl":"ผิวทางลาดยาง (AC)","css":"lb-wear","em":"🟡",
             "opts":["ผิวทางลาดยาง AC (a=0.40)","Dense Graded AC (a=0.44)","Polymer Modified (a=0.46)","กำหนดเอง"],
             "avals":[0.40,0.44,0.46,0.40],"amin":0.25,"amax":0.55,"mdef":1.1,"Dmin":5,"Dmax":20,"use":True},
            {"no":2,"lbl":"พื้นทางซีเมนต์ CTBAC","css":"lb-bind","em":"🟠",
             "opts":["พื้นทางซีเมนต์ CTBAC (a=0.18)","Cement-treated Base (a=0.20)","Lean Concrete (a=0.23)","กำหนดเอง"],
             "avals":[0.18,0.20,0.23,0.18],"amin":0.10,"amax":0.35,"mdef":1.1,"Dmin":10,"Dmax":40,"use":True},
            {"no":3,"lbl":"พื้นทางหินคลุก 80% AC","css":"lb-base","em":"🟢",
             "opts":["หินคลุก 80% AC (a=0.13)","Crushed Stone (a=0.14)","Dense Graded Gravel (a=0.12)","กำหนดเอง"],
             "avals":[0.13,0.14,0.12,0.13],"amin":0.05,"amax":0.40,"mdef":1.1,"Dmin":10,"Dmax":60,"use":True},
            {"no":4,"lbl":"รองพื้นทางมวลรวม CBR25%","css":"lb-sub","em":"🔵",
             "opts":["วัสดุมวลรวม CBR>=25% (a=0.10)","Natural Gravel (a=0.09)","Sandy Gravel (a=0.08)","กำหนดเอง"],
             "avals":[0.10,0.09,0.08,0.10],"amin":0.04,"amax":0.25,"mdef":1.1,"Dmin":10,"Dmax":60,"use":True},
            {"no":5,"lbl":"วัสดุคัดเลือก","css":"lb-sel","em":"🟣",
             "opts":["วัสดุคัดเลือก (a=0.08)","Lime-stabilized (a=0.10)","Cement-stabilized (a=0.12)","กำหนดเอง"],
             "avals":[0.08,0.10,0.12,0.08],"amin":0.04,"amax":0.20,"mdef":1.1,"Dmin":0,"Dmax":60,"use":True},
        ]
        flex_layers = []
        for ld in LAYER_DEFS:
            n = ld["no"]
            with st.expander(f"{ld['em']} ชั้น {n}: {ld['lbl']}", expanded=(n<=3)):
                ca,cb,cc = st.columns([1.3,0.6,0.45])
                with ca:
                    mat = st.selectbox("วัสดุ", ld["opts"], key=f"fmat_{n}")
                    a_d = float(ld["avals"][ld["opts"].index(mat)])
                with cb:
                    a_v = st.number_input("aᵢ", ld["amin"], ld["amax"], a_d, 0.01, key=f"fa_{n}")
                with cc:
                    use = st.checkbox("ใช้", value=ld["use"], key=f"fu_{n}")
                cd2,ce2 = st.columns(2)
                m_v = cd2.number_input("mᵢ", 0.40, 1.40, ld["mdef"], 0.05, key=f"fm_{n}")
                Dmin_cm = ce2.number_input("Dmin (cm)", 0, ld["Dmax"],
                                            ld["Dmin"] if use else 0, 1, key=f"fd_{n}")
                Dmax_cm = st.number_input("Dmax (cm)", Dmin_cm, 150, ld["Dmax"], 1, key=f"fdx_{n}")
                flex_layers.append({"no":n,"lbl":ld["lbl"],"css":ld["css"],"em":ld["em"],
                                     "mat":mat,"a":a_v,"m":m_v,
                                     "Dmin_in":Dmin_cm/2.54,"Dmax_in":Dmax_cm/2.54,"use":use})

    # ── Rigid extra ───────────────────────────────────────────────────────────
    else:
        st.markdown(f'<div class="{sh_cls}"><h3>🪨 คอนกรีต</h3></div>', unsafe_allow_html=True)
        cgrade = st.selectbox("เกรดคอนกรีต",[
            "C30 — fc'=30 MPa","C35 — fc'=35 MPa",
            "C40 — fc'=40 MPa","C45 — fc'=45 MPa","กำหนดเอง"])
        gmap = {"C30 — fc'=30 MPa":(4.50,27386),"C35 — fc'=35 MPa":(4.80,29580),
                "C40 — fc'=40 MPa":(5.20,31623),"C45 — fc'=45 MPa":(5.50,33541),
                "กำหนดเอง":(4.80,29580)}
        sc_d,ec_d = gmap[cgrade]
        ca,cb = st.columns(2)
        Sc_mpa = ca.number_input("Sc (MPa)", 3.0, 8.0, sc_d, 0.1,
                                  help="Modulus of Rupture")
        Ec_mpa = cb.number_input("Ec (MPa)", 20000, 45000, ec_d, 500,
                                  help="Elastic Modulus")
        Sc_psi = Sc_mpa*145.038; Ec_psi = Ec_mpa*145.038

        st.markdown(f'<div class="{sh_cls}"><h3>🏗️ ชั้น Base + k</h3></div>', unsafe_allow_html=True)
        use_base = st.checkbox("มีชั้น Base", value=True)
        if use_base:
            btype = st.selectbox("วัสดุ Base",[
                "Granular Base (+50 pci)","Cement-treated (+100 pci)",
                "Lean Concrete (+150 pci)","Asphalt Treated (+80 pci)"])
            dk_map = {"Granular Base (+50 pci)":50,"Cement-treated (+100 pci)":100,
                      "Lean Concrete (+150 pci)":150,"Asphalt Treated (+80 pci)":80}
            dk = dk_map[btype]
            base_cm = st.number_input("ความหนา Base (cm)", 10, 50, 15, 5)
        else:
            btype="—"; dk=0; base_cm=0
        k_eff = k_sg + dk
        st.info(f"k effective = {k_eff:.0f} pci")

        st.markdown(f'<div class="{sh_cls}"><h3>🔩 Load Transfer & Drainage</h3></div>', unsafe_allow_html=True)
        jtype = st.selectbox("ประเภทแผ่น (J)", list(J_TABLE.keys()))
        J = J_TABLE[jtype] if jtype!="กำหนดเอง" else st.number_input("J",2.5,4.5,3.2,0.1)
        cdtype = st.selectbox("Drainage (Cd)", list(CD_TABLE.keys()))
        Cd = CD_TABLE[cdtype]
        st.info(f"J = {J:.1f}  |  Cd = {Cd:.2f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SOLVE
# ═══════════════════════════════════════════════════════════════════════════════
if is_flex:
    SN_req = solve_SN(W18, ZR, S0, dpsi, MR_sg)
    SN_cumul = 0.0
    flex_results = []
    for lc in flex_layers:
        if not lc["use"]:
            flex_results.append({**lc,"D_in":0.0,"D_cm":0.0,"SN_c":0.0}); continue
        a,m = lc["a"],lc["m"]
        need = max(0.0, SN_req - SN_cumul)
        D_in = lc["Dmin_in"]
        if a*m>0: D_in = max(D_in, need/(a*m))
        if lc["Dmax_in"]>0: D_in = min(D_in, lc["Dmax_in"])
        D_in = math.ceil(D_in*4)/4
        SN_c = a*m*D_in; SN_cumul += SN_c
        flex_results.append({**lc,"D_in":D_in,"D_cm":D_in*2.54,"SN_c":SN_c})
    SN_prov  = sum(r["SN_c"] for r in flex_results)
    total_cm = sum(r["D_cm"] for r in flex_results)
else:
    D_sol = solve_D(W18, ZR, S0, dpsi, pt_val, Sc_psi, Cd, J, Ec_psi, k_eff)
    if D_sol:
        D_req_cm  = D_sol*2.54
        D_des_cm  = math.ceil(D_req_cm*2)/2
        D_des_in  = D_des_cm/2.54
        W18_cap   = W18_from_D(D_des_in, ZR, S0, dpsi, pt_val, Sc_psi, Cd, J, Ec_psi, k_eff)
    else:
        D_req_cm=D_des_cm=D_des_in=W18_cap=0


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER DIAGRAM FUNCTION (style like reference image)
# ═══════════════════════════════════════════════════════════════════════════════
def make_layer_diagram_flex(results, SN_req, SN_prov, MR_sg):
    """สร้างรูปหน้าตัดผิวทางลาดยาง แบบเดียวกับภาพตัวอย่าง"""
    active = [r for r in results if r["use"] and r["D_cm"] > 0]
    # Add subgrade as last virtual layer
    all_layers = active + [{"lbl":"ดินพื้นทาง (Subgrade)", "D_cm": 20,
                             "fill":"#5a3a1a","line":"#8a5a3a","text_col":"#f5d5a0",
                             "is_sg":True}]
    for r in active:
        r["is_sg"] = False

    # Color map per layer css
    color_map = {
        "lb-wear": {"fill":"#1a1a1a","line":"#888888"},
        "lb-bind": {"fill":"#5a8a9a","line":"#4a7a8a"},
        "lb-base": {"fill":"#7a5a3a","line":"#8a6a4a"},
        "lb-sub":  {"fill":"#d4a020","line":"#b88a10"},
        "lb-sel":  {"fill":"#f0e060","line":"#c8b820"},
    }
    text_colors = {
        "lb-wear":"#ffffff","lb-bind":"#ffffff","lb-base":"#ffffff",
        "lb-sub":"#1a1000","lb-sel":"#1a1800",
    }

    total_h = sum(r["D_cm"] for r in active) + 20  # +20 for subgrade display

    fig = go.Figure()
    # canvas size
    W = 10   # x-axis width (slab occupies 0→6, right annotations 6→10)
    slab_x0, slab_x1 = 1.5, 7.0
    arrow_x = 8.2   # x position of dimension arrows

    y_cur = total_h  # start from top

    shapes = []
    annotations = []
    d_labels = ["D₁","D₂","D₃","D₄","Dₙ","Subgrade"]

    for i, r in enumerate(all_layers):
        h = r["D_cm"]
        y_top = y_cur
        y_bot = y_cur - h

        if r.get("is_sg"):
            fc = "#5a3a1a"; lc = "#8a5a3a"; tc = "#f5d5a0"
            lbl = "ดินพื้นทาง (Subgrade)"
            thick_txt = f"MR={MR_sg:,.0f} psi"
            d_lbl = ""
        else:
            css = r["css"]
            fc  = color_map.get(css, {"fill":"#444","line":"#666"})["fill"]
            lc  = color_map.get(css, {"fill":"#444","line":"#666"})["line"]
            tc  = text_colors.get(css, "#ffffff")
            lbl = r["lbl"]
            thick_txt = f"{r['D_cm']:.1f} cm"
            d_lbl = d_labels[i] if i < len(d_labels) else f"D{i+1}"

        # Layer rectangle
        shapes.append(dict(
            type="rect", x0=slab_x0, x1=slab_x1, y0=y_bot, y1=y_top,
            fillcolor=fc, line=dict(color=lc, width=1.5),
        ))

        y_mid = (y_top + y_bot) / 2

        # Thickness text inside slab (bold, centered)
        annotations.append(dict(
            x=(slab_x0+slab_x1)/2, y=y_mid,
            text=f"<b>{thick_txt}</b>",
            showarrow=False, font=dict(color=tc, size=15, family="Sarabun"),
            xanchor="center", yanchor="middle",
        ))

        # Layer name — LEFT of slab
        annotations.append(dict(
            x=slab_x0 - 0.15, y=y_mid,
            text=lbl, showarrow=False,
            font=dict(color="#e0e0e0", size=12, family="Sarabun"),
            xanchor="right", yanchor="middle",
        ))

        # Dimension arrow + label — RIGHT
        if not r.get("is_sg"):
            # Arrow line from y_top to y_bot
            shapes.append(dict(
                type="line", x0=arrow_x, x1=arrow_x, y0=y_bot, y1=y_top,
                line=dict(color="#333333", width=1.5),
            ))
            # Top tick
            shapes.append(dict(
                type="line", x0=arrow_x-0.15, x1=arrow_x+0.15, y0=y_top, y1=y_top,
                line=dict(color="#333333", width=1.5),
            ))
            # Bottom tick
            shapes.append(dict(
                type="line", x0=arrow_x-0.15, x1=arrow_x+0.15, y0=y_bot, y1=y_bot,
                line=dict(color="#333333", width=1.5),
            ))
            # D label italic
            annotations.append(dict(
                x=arrow_x+0.35, y=y_mid,
                text=f"<i><b>{d_lbl}</b></i>",
                showarrow=False,
                font=dict(color="#111111", size=18, family="serif"),
                xanchor="left", yanchor="middle",
            ))

        y_cur = y_bot  # move down

    # Overall status annotation
    ok = SN_prov >= SN_req
    ok_txt  = f"✅ SN={SN_prov:.3f} ≥ {SN_req:.3f}" if ok else f"❌ SN={SN_prov:.3f} < {SN_req:.3f}"
    ok_col2 = "green" if ok else "red"
    annotations.append(dict(
        x=(slab_x0+slab_x1)/2, y=total_h+3,
        text=f"<b>{ok_txt}</b>",
        showarrow=False, font=dict(color=ok_col2, size=13, family="Sarabun"),
        xanchor="center", yanchor="bottom",
    ))

    fig.update_layout(
        shapes=shapes, annotations=annotations,
        xaxis=dict(range=[0, W], showgrid=False, zeroline=False,
                   showticklabels=False, fixedrange=True),
        yaxis=dict(range=[-3, total_h+6], showgrid=False, zeroline=False,
                   showticklabels=False, fixedrange=True),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=10, t=20, b=10),
        height=max(420, int(total_h * 5.5)),
        showlegend=False,
    )
    return fig


def make_layer_diagram_rigid(D_des_cm, D_des_in, cgrade, Sc_mpa, Ec_mpa,
                              use_base, btype, base_cm, dk,
                              k_sg, k_eff, MR_sg, ratio, W18_cap, W18):
    """สร้างรูปหน้าตัดผิวทางคอนกรีต แบบเดียวกับภาพตัวอย่าง"""
    layers = []
    layers.append({"lbl": f"แผ่นคอนกรีต PCC\n{cgrade.split('—')[0].strip()}",
                   "h": D_des_cm, "fill":"#4a4a5a","line":"#888","tc":"#ffffff",
                   "thick": f"{D_des_cm:.1f} cm  ({D_des_in:.2f}\")",
                   "d":"D"})
    if use_base:
        layers.append({"lbl": btype.split("(")[0].strip(),
                       "h": base_cm, "fill":"#4a7a4a","line":"#6a9a6a","tc":"#ffffff",
                       "thick": f"{base_cm} cm  (+{dk} pci)",
                       "d":"Base"})
    layers.append({"lbl":"ดินพื้นทาง (Subgrade)","h":20,
                   "fill":"#5a3a1a","line":"#8a5a3a","tc":"#f5d5a0",
                   "thick":f"k={k_sg:.0f} pci","d":"","is_sg":True})

    total_h = sum(l["h"] for l in layers)
    W = 10; slab_x0 = 1.5; slab_x1 = 7.0; arrow_x = 8.2

    shapes=[]; annotations=[]
    y_cur = total_h

    for i, ly in enumerate(layers):
        h = ly["h"]
        y_top = y_cur; y_bot = y_cur - h
        y_mid = (y_top + y_bot)/2

        shapes.append(dict(type="rect",x0=slab_x0,x1=slab_x1,y0=y_bot,y1=y_top,
                           fillcolor=ly["fill"],line=dict(color=ly["line"],width=1.5)))

        annotations.append(dict(x=(slab_x0+slab_x1)/2,y=y_mid,
            text=f"<b>{ly['thick']}</b>",showarrow=False,
            font=dict(color=ly["tc"],size=14,family="Sarabun"),
            xanchor="center",yanchor="middle"))

        lbl_lines = ly["lbl"].replace("\n","<br>")
        annotations.append(dict(x=slab_x0-0.15,y=y_mid,
            text=lbl_lines,showarrow=False,
            font=dict(color="#e0e0e0",size=12,family="Sarabun"),
            xanchor="right",yanchor="middle"))

        if not ly.get("is_sg") and ly["d"]:
            d_txt = "<i><b>D</b></i>" if ly["d"]=="D" else f"<i><b>{ly['d']}</b></i>"
            shapes += [
                dict(type="line",x0=arrow_x,x1=arrow_x,y0=y_bot,y1=y_top,
                     line=dict(color="#333",width=1.5)),
                dict(type="line",x0=arrow_x-.15,x1=arrow_x+.15,y0=y_top,y1=y_top,
                     line=dict(color="#333",width=1.5)),
                dict(type="line",x0=arrow_x-.15,x1=arrow_x+.15,y0=y_bot,y1=y_bot,
                     line=dict(color="#333",width=1.5)),
            ]
            annotations.append(dict(x=arrow_x+.35,y=y_mid,text=d_txt,
                showarrow=False,font=dict(color="#111",size=22,family="serif"),
                xanchor="left",yanchor="middle"))

        y_cur = y_bot

    ok = ratio >= 1.0
    ok_txt = f"✅ D={D_des_cm:.0f}cm  Ratio={ratio:.3f}" if ok else f"❌ Ratio={ratio:.3f} < 1.00"
    annotations.append(dict(x=(slab_x0+slab_x1)/2,y=total_h+3,
        text=f"<b>{ok_txt}</b>",showarrow=False,
        font=dict(color="green" if ok else "red",size=13,family="Sarabun"),
        xanchor="center",yanchor="bottom"))

    fig = go.Figure()
    fig.update_layout(
        shapes=shapes,annotations=annotations,
        xaxis=dict(range=[0,W],showgrid=False,zeroline=False,showticklabels=False,fixedrange=True),
        yaxis=dict(range=[-3,total_h+7],showgrid=False,zeroline=False,showticklabels=False,fixedrange=True),
        paper_bgcolor="white",plot_bgcolor="white",
        margin=dict(l=10,r=10,t=20,b=10),
        height=max(380, int(total_h*5.5)),
        showlegend=False,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if is_flex:
    st.markdown("""<div class="mode-flex">
        <h1>🛣️ ออกแบบผิวทางลาดยาง 5 ชั้น — AASHTO 1993</h1>
        <p>กรมทางหลวง · Flexible Pavement · AC / CTBAC / หินคลุก 80%AC / มวลรวม CBR25% / วัสดุคัดเลือก</p>
    </div>""", unsafe_allow_html=True)
else:
    st.markdown("""<div class="mode-rigid">
        <h1>🏗️ ออกแบบผิวทางคอนกรีต — AASHTO 1993</h1>
        <p>กรมทางหลวง · Rigid Pavement · Portland Cement Concrete (PCC)</p>
    </div>""", unsafe_allow_html=True)

tabs = st.tabs(["📐 ผลการออกแบบ", "📊 Sensitivity", "📋 ตารางอ้างอิง", "ℹ️ ทฤษฎีและสูตร"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Results
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:

    # ── KPI ──────────────────────────────────────────────────────────────────
    if is_flex:
        ok_f  = SN_prov >= SN_req
        c1,c2,c3,c4 = st.columns(4)
        c1.markdown(f"""<div class="kpi-flex"><div class="lbl">SN Required</div>
            <div class="val">{SN_req:.3f}</div><div class="unt">Structural Number</div></div>""",
            unsafe_allow_html=True)
        c2.markdown(f"""<div class="{'kpi-flex' if ok_f else 'kpi-rigid'}">
            <div class="lbl">SN Provided</div>
            <div class="val">{SN_prov:.3f}</div>
            <div class="unt">{'✅ ผ่าน' if ok_f else '❌ ไม่ผ่าน'}</div></div>""",
            unsafe_allow_html=True)
        c3.markdown(f"""<div class="kpi-blue"><div class="lbl">รวมความหนา</div>
            <div class="val">{total_cm:.1f}</div><div class="unt">cm</div></div>""",
            unsafe_allow_html=True)
        c4.markdown(f"""<div class="kpi-blue"><div class="lbl">Design ESAL</div>
            <div class="val">{W18:,.0f}</div><div class="unt">W18</div></div>""",
            unsafe_allow_html=True)
    else:
        ok_r  = (W18_cap >= W18) if W18_cap>0 else False
        ratio = W18_cap/W18 if W18>0 and W18_cap>0 else 0
        c1,c2,c3,c4,c5 = st.columns(5)
        c1.markdown(f"""<div class="kpi-rigid"><div class="lbl">D Required</div>
            <div class="val">{D_req_cm:.2f}</div><div class="unt">cm</div></div>""",
            unsafe_allow_html=True)
        c2.markdown(f"""<div class="{'kpi-flex' if ok_r else 'kpi-rigid'}">
            <div class="lbl">D Design</div>
            <div class="val">{D_des_cm:.1f}</div>
            <div class="unt">cm ({'✅' if ok_r else '❌'})</div></div>""",
            unsafe_allow_html=True)
        c3.markdown(f"""<div class="kpi-blue"><div class="lbl">k Effective</div>
            <div class="val">{k_eff:.0f}</div><div class="unt">pci</div></div>""",
            unsafe_allow_html=True)
        c4.markdown(f"""<div class="kpi-blue"><div class="lbl">Sc (MOR)</div>
            <div class="val">{Sc_mpa:.1f}</div><div class="unt">MPa</div></div>""",
            unsafe_allow_html=True)
        c5.markdown(f"""<div class="kpi-blue"><div class="lbl">Design ESAL</div>
            <div class="val">{W18:,.0f}</div><div class="unt">W18</div></div>""",
            unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns([1.1, 0.9])

    # ── Left: Table + Status ──────────────────────────────────────────────────
    with col_l:
        if is_flex:
            st.markdown("### 📊 สรุปผลการออกแบบ (ชั้นทาง)")
            rows = []
            for r in flex_results:
                rows.append({"ชั้นที่":r["no"],"ชั้นทาง":r["lbl"],
                             "aᵢ":f"{r['a']:.3f}","mᵢ":f"{r['m']:.2f}",
                             "ความหนา (cm)":f"{r['D_cm']:.1f}" if r["use"] else "—",
                             "ความหนา (นิ้ว)":f"{r['D_in']:.2f}" if r["use"] else "—",
                             "SN":f"{r['SN_c']:.3f}" if r["use"] else "—",
                             "ใช้":"✅" if r["use"] else "❌"})
            rows.append({"ชั้นที่":"","ชั้นทาง":"รวม","aᵢ":"","mᵢ":"",
                         "ความหนา (cm)":f"{total_cm:.1f}",
                         "ความหนา (นิ้ว)":f"{sum(r['D_in'] for r in flex_results):.2f}",
                         "SN":f"{SN_prov:.3f}","ใช้":""})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            if ok_f:
                st.success(f"✅ SN ที่ได้ {SN_prov:.3f} ≥ SN required {SN_req:.3f}  (เกิน {SN_prov-SN_req:.3f})")
            else:
                st.error(f"❌ SN ไม่เพียงพอ — ขาด {SN_req-SN_prov:.3f} กรุณาเพิ่มความหนา")

        else:
            st.markdown("### 📊 สรุปพารามิเตอร์การออกแบบ")
            pdf = pd.DataFrame({"พารามิเตอร์":[
                "W18 (Design ESAL)","Reliability","ZR","S₀","ΔPSI","pₜ",
                "Sc (Modulus of Rupture)","Ec (Elastic Modulus)",
                "k Subgrade","k Effective","J","Cd","D Required","D Design"],
                "ค่า":[f"{W18:,.0f}",f"{reliability}%",f"{ZR:.4f}",f"{S0:.2f}",
                       f"{dpsi:.1f}",f"{pt_val:.1f}",
                       f"{Sc_mpa:.2f} MPa ({Sc_psi:.0f} psi)",
                       f"{Ec_mpa:,} MPa",
                       f"{k_sg:.1f} pci",f"{k_eff:.1f} pci",
                       f"{J:.1f}",f"{Cd:.2f}",
                       f"{D_req_cm:.2f} cm ({D_req_cm/2.54:.3f}\")",
                       f"{D_des_cm:.1f} cm ({D_des_in:.2f}\")"]})
            st.dataframe(pdf, use_container_width=True, hide_index=True)
            if ok_r:
                st.success(f"✅ D={D_des_cm:.0f} cm รับ W18={W18_cap:,.0f} ≥ {W18:,.0f} ESAL  (Ratio={ratio:.3f})")
            else:
                st.error(f"❌ Capacity ไม่เพียงพอ — Ratio={ratio:.3f} < 1.00")

            # Joint recommendation
            jspace = min(30*D_des_cm/10, 6.0)
            D_mm   = D_des_cm*10
            st.markdown(f"""<div class="info-box-r" style="margin-top:12px;">
            <b style="color:#d0a0f0;">ข้อแนะนำสำหรับ D={D_des_cm:.0f} cm:</b><br>
            📏 Joint Spacing: {jspace:.1f}–{jspace+1:.1f} m &nbsp;|&nbsp;
            🔩 Dowel: ⌀{max(25,int(D_mm*0.125))} mm, L=450 mm, @300 mm<br>
            🪢 Tie Bar: DB12, L=700 mm, @600–900 mm &nbsp;|&nbsp;
            📐 รอยต่อตัดลึก: {D_des_cm/3:.1f}–{D_des_cm/4:.1f} cm
            </div>""", unsafe_allow_html=True)

    # ── Right: Cross-section diagram (style like reference image) ─────────────
    with col_r:
        st.markdown("### 🏗️ หน้าตัดโครงสร้างทาง")

        if is_flex:
            fig_cs = make_layer_diagram_flex(flex_results, SN_req, SN_prov, MR_sg)
            st.plotly_chart(fig_cs, use_container_width=True)

            # SN donut below diagram
            active = [r for r in flex_results if r["use"] and r["SN_c"]>0]
            if active:
                fig_p = go.Figure(go.Pie(
                    labels=[r["lbl"] for r in active],
                    values=[r["SN_c"] for r in active], hole=0.55,
                    marker_colors=["#555555","#5a8a9a","#7a5a3a","#d4a020","#f0e060"][:len(active)],
                    texttemplate="%{label}<br><b>SN=%{value:.3f}</b>",
                    textfont=dict(size=11),
                ))
                fig_p.update_layout(
                    title=dict(text="สัดส่วน SN แต่ละชั้น",
                               font=dict(size=13,color="#555"),x=0.5),
                    paper_bgcolor="white", plot_bgcolor="white",
                    font=dict(family="Sarabun",color="#333"),
                    height=300, showlegend=False,
                    annotations=[dict(text=f"SN<br><b>{SN_prov:.3f}</b>",
                                      x=.5,y=.5,font_size=14,
                                      showarrow=False,font_color="#222")],
                    margin=dict(l=10,r=10,t=40,b=10))
                st.plotly_chart(fig_p, use_container_width=True)

        else:
            fig_cs = make_layer_diagram_rigid(
                D_des_cm, D_des_in, cgrade, Sc_mpa, Ec_mpa,
                use_base, btype, base_cm, dk,
                k_sg, k_eff, MR_sg, ratio, W18_cap, W18)
            st.plotly_chart(fig_cs, use_container_width=True)

            # Gauge below diagram
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=ratio,
                title={"text":"Capacity Ratio (W18_cap / W18_design)",
                       "font":{"color":"#555","size":11}},
                number={"valueformat":".3f","font":{"color":"#222","size":24}},
                gauge={"axis":{"range":[0,2.5],"tickcolor":"#aaa",
                               "tickfont":{"color":"#555"}},
                       "bar":{"color":"#2d8a2d" if ratio>=1 else "#c0392b"},
                       "bgcolor":"#f5f5f5","bordercolor":"#ccc","borderwidth":1,
                       "steps":[{"range":[0,1],"color":"#fde8e8"},
                                 {"range":[1,2.5],"color":"#e8fde8"}],
                       "threshold":{"line":{"color":"#e67e22","width":3},
                                    "thickness":.8,"value":1.0}}
            ))
            fig_g.update_layout(
                paper_bgcolor="white",
                font=dict(family="Sarabun",color="#333"),
                height=230, margin=dict(l=20,r=20,t=50,b=10))
            st.plotly_chart(fig_g, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Sensitivity
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("### 📊 Sensitivity Analysis")
    c1,c2 = st.columns(2)

    # Chart 1: D/SN vs W18
    W18r = np.logspace(4,9,80)
    with c1:
        if is_flex:
            ys = [solve_SN(w,ZR,S0,dpsi,MR_sg) or np.nan for w in W18r]
            lab_y = "SN Required"; col_l2 = "#0d74e7"
            ref_y = SN_req
            ref_lab = f"SN={SN_req:.3f}"
        else:
            ys = [(solve_D(w,ZR,S0,dpsi,pt_val,Sc_psi,Cd,J,Ec_psi,k_eff) or np.nan)*2.54 for w in W18r]
            lab_y = "D Required (cm)"; col_l2 = "#9a6ad4"
            ref_y = D_req_cm; ref_lab = f"D={D_req_cm:.1f}cm"
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=W18r,y=ys,mode='lines',line=dict(color=col_l2,width=2.5)))
        fig1.add_vline(x=W18,line_dash="dash",line_color="#f0d060",
                       annotation_text=f"W18={W18:.1e}",annotation_font_color="#f0d060")
        fig1.add_hline(y=ref_y,line_dash="dash",line_color="#4caf50",
                       annotation_text=ref_lab,annotation_font_color="#4caf50")
        fig1.update_layout(title="vs W18 (ESAL)",xaxis_title="W18",yaxis_title=lab_y,
                            xaxis_type="log",template="plotly_dark",
                            paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                            font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        st.plotly_chart(fig1,use_container_width=True)

    # Chart 2: vs Subgrade (MR or k)
    with c2:
        if is_flex:
            MRr = np.linspace(2000,25000,80)
            ys2 = [solve_SN(W18,ZR,S0,dpsi,mr) or np.nan for mr in MRr]
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=MRr,y=ys2,mode='lines',line=dict(color='#e74c3c',width=2.5)))
            fig2.add_vline(x=MR_sg,line_dash="dash",line_color="#f0d060",
                           annotation_text=f"MR={MR_sg:.0f}",annotation_font_color="#f0d060")
            fig2.update_layout(title="SN vs MR Subgrade",xaxis_title="MR (psi)",yaxis_title="SN Required",
                                template="plotly_dark",paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                                font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        else:
            kr = np.linspace(30,500,80)
            ys2 = [(solve_D(W18,ZR,S0,dpsi,pt_val,Sc_psi,Cd,J,Ec_psi,kk) or np.nan)*2.54 for kk in kr]
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=kr,y=ys2,mode='lines',line=dict(color='#e74c3c',width=2.5)))
            fig2.add_vline(x=k_eff,line_dash="dash",line_color="#f0d060",
                           annotation_text=f"k={k_eff:.0f}",annotation_font_color="#f0d060")
            fig2.update_layout(title="D vs k Effective",xaxis_title="k (pci)",yaxis_title="D (cm)",
                                template="plotly_dark",paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                                font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        st.plotly_chart(fig2,use_container_width=True)

    c3,c4 = st.columns(2)
    Rr = [50,60,70,75,80,85,90,91,92,93,94,95,96,97,98,99]
    with c3:
        if is_flex:
            ysR = [solve_SN(W18,get_ZR(r),S0,dpsi,MR_sg) or np.nan for r in Rr]
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=Rr,y=ysR,mode='lines+markers',
                                       line=dict(color='#9b59b6',width=2.5),marker=dict(size=5)))
            fig3.update_layout(title="SN vs Reliability",xaxis_title="R (%)",yaxis_title="SN",
                                template="plotly_dark",paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                                font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        else:
            ysR = [(solve_D(W18,get_ZR(r),S0,dpsi,pt_val,Sc_psi,Cd,J,Ec_psi,k_eff) or np.nan)*2.54 for r in Rr]
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=Rr,y=ysR,mode='lines+markers',
                                       line=dict(color='#9b59b6',width=2.5),marker=dict(size=5)))
            fig3.update_layout(title="D vs Reliability",xaxis_title="R (%)",yaxis_title="D (cm)",
                                template="plotly_dark",paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                                font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        fig3.add_vline(x=reliability,line_dash="dash",line_color="#f0d060",
                       annotation_text=f"R={reliability}%",annotation_font_color="#f0d060")
        st.plotly_chart(fig3,use_container_width=True)

    with c4:
        DPr = np.linspace(1.0,3.5,60)
        if is_flex:
            ysDP = [solve_SN(W18,ZR,S0,dp,MR_sg) or np.nan for dp in DPr]
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=DPr,y=ysDP,mode='lines',line=dict(color='#1abc9c',width=2.5)))
            fig4.update_layout(title="SN vs ΔPSI",xaxis_title="ΔPSI",yaxis_title="SN",
                                template="plotly_dark",paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                                font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        else:
            ysDP = [(solve_D(W18,ZR,S0,dp,pt_val,Sc_psi,Cd,J,Ec_psi,k_eff) or np.nan)*2.54 for dp in DPr]
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=DPr,y=ysDP,mode='lines',line=dict(color='#1abc9c',width=2.5)))
            fig4.update_layout(title="D vs ΔPSI",xaxis_title="ΔPSI",yaxis_title="D (cm)",
                                template="plotly_dark",paper_bgcolor="#0d1117",plot_bgcolor="#111d2e",
                                font=dict(family="Sarabun",color="#7ab3d4"),height=340)
        fig4.add_vline(x=dpsi,line_dash="dash",line_color="#f0d060",
                       annotation_text=f"ΔPSI={dpsi:.1f}",annotation_font_color="#f0d060")
        st.plotly_chart(fig4,use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Reference Tables
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("### 📋 ตารางค่าอ้างอิง")
    c1,c2 = st.columns(2)
    with c1:
        if is_flex:
            st.markdown("#### Layer Coefficients (aᵢ)")
            st.dataframe(pd.DataFrame({
                "ชั้น":["1","2","3","4","5"],
                "วัสดุ":["ผิวทางลาดยาง AC","พื้นทางซีเมนต์ CTBAC",
                          "พื้นทางหินคลุก 80%AC","รองพื้นทาง CBR>=25%","วัสดุคัดเลือก"],
                "aᵢ (ค่าแนะนำ)":[0.40,0.18,0.13,0.10,0.08],
                "mᵢ (ค่าแนะนำ)":[1.1,1.1,1.1,1.1,1.1],
            }),use_container_width=True,hide_index=True)
        else:
            st.markdown("#### คุณสมบัติคอนกรีต")
            st.dataframe(pd.DataFrame({
                "เกรด":["C30","C35","C40","C45"],
                "fc' (MPa)":[30,35,40,45],
                "Sc (MPa)":[4.50,4.80,5.20,5.50],
                "Ec (MPa)":[27386,29580,31623,33541],
            }),use_container_width=True,hide_index=True)
            st.markdown("#### J — Load Transfer Coefficient")
            st.dataframe(pd.DataFrame({
                "ประเภท":list(J_TABLE.keys()),
                "J":list(J_TABLE.values())
            }),use_container_width=True,hide_index=True)

        st.markdown("#### ZR — Standard Normal Deviate")
        st.dataframe(pd.DataFrame({
            "R (%)":[50,60,70,75,80,85,90,95,98,99],
            "ZR":[round(get_ZR(r),4) for r in [50,60,70,75,80,85,90,95,98,99]]
        }),use_container_width=True,hide_index=True)

    with c2:
        st.markdown("#### k จาก CBR")
        cbr_l = [2,3,4,5,6,8,10,15,20,25]
        st.dataframe(pd.DataFrame({
            "CBR (%)":cbr_l,
            "MR (psi)":[int(cbr_to_MR(c)) for c in cbr_l],
            "k ≈ (pci)":[round(cbr_to_k(c),1) for c in cbr_l],
        }),use_container_width=True,hide_index=True)
        if is_flex:
            st.markdown("#### Drainage m (Flexible)")
            dr=[]
            for q,sd in DRAIN_COEFF.items():
                for s,v in sd.items(): dr.append({"คุณภาพ":q,"% ชื้น":s,"m":v})
            st.dataframe(pd.DataFrame(dr),use_container_width=True,hide_index=True)
        else:
            st.markdown("#### Cd — Drainage Coefficient (Rigid)")
            st.dataframe(pd.DataFrame({
                "คุณภาพ":list(CD_TABLE.keys()),
                "Cd":list(CD_TABLE.values())
            }),use_container_width=True,hide_index=True)
            st.markdown("#### ความหนาทั่วไป (กรมทางหลวง)")
            st.dataframe(pd.DataFrame({
                "ประเภทถนน":["ทางหลวงพิเศษ","ทางหลวงสายหลัก","ทางหลวงสายรอง","ถนนในเมือง"],
                "PCC (cm)":["27–32","24–28","20–24","20–25"],
                "เกรด":["C40–45","C35–40","C30–35","C30–35"],
            }),use_container_width=True,hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Theory
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("### ℹ️ ทฤษฎีและสูตร AASHTO 1993")
    if is_flex:
        st.markdown("""<div class="formula-box">
        <b style="color:#a8d0f0;">Flexible Pavement Design Equation:</b><br><br>
        log(W18) = ZR×S0 + 9.36×log(SN+1) − 0.20<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ log[ΔPSI/(4.2−1.5)] / [0.40 + 1094/(SN+1)⁵·¹⁹]<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ 2.32×log(MR) − 8.07<br><br>
        <b style="color:#a8d0f0;">Structural Number (5 ชั้น):</b><br>
        SN = a1×m1×D1 + a2×m2×D2 + a3×m3×D3 + a4×m4×D4 + a5×m5×D5<br><br>
        <b style="color:#a8d0f0;">ค่าแนะนำกรมทางหลวง:</b><br>
        D1=ผิวทางAC a=0.40 | D2=CTBAC a=0.18 | D3=หินคลุก80%AC a=0.13<br>
        D4=มวลรวมCBR25% a=0.10 | D5=วัสดุคัดเลือก a=0.08 | m=1.10 ทุกชั้น
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="formula-box-r">
        <b style="color:#d0a0f0;">Rigid Pavement Design Equation:</b><br><br>
        log(W18) = ZR×S0 + 7.35×log(D+1) − 0.06<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ log[ΔPSI/(4.5−1.5)] / [1 + 1.624×10⁷/(D+1)⁸·⁴⁶]<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ (4.22 − 0.32×pt) × log[Sc×Cd×(D⁰·⁷⁵−1.132) / (215.63×J×(D⁰·⁷⁵−18.42/(Ec/k)⁰·²⁵))]<br><br>
        <b style="color:#d0a0f0;">ตัวแปร:</b><br>
        D=ความหนาแผ่น(นิ้ว) | Sc=Modulus of Rupture(psi) | Ec=Elastic Modulus(psi)<br>
        k=Modulus of Subgrade Reaction(pci) | J=Load Transfer | Cd=Drainage Coeff.
        </div>""", unsafe_allow_html=True)

    c1,c2 = st.columns(2)
    with c1:
        if is_flex:
            st.markdown("""<div class="info-box">
            <b style="color:#a8d0f0;">5 ชั้นทาง (กรมทางหลวง):</b><br>
            🟡 ผิวทางลาดยาง AC — a=0.40, m=1.1<br>
            🟠 พื้นทางซีเมนต์ CTBAC — a=0.18, m=1.1<br>
            🟢 พื้นทางหินคลุก 80%AC — a=0.13, m=1.1<br>
            🔵 รองพื้นทางมวลรวม CBR25% — a=0.10, m=1.1<br>
            🟣 วัสดุคัดเลือก — a=0.08, m=1.1<br>
            🟤 Subgrade — MR = 1,500×CBR (psi)
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""<div class="info-box-r">
            <b style="color:#d0a0f0;">ประเภทแผ่นพื้นคอนกรีต:</b><br>
            🔲 JPCP — Jointed Plain Concrete (ธรรมดา, มีรอยต่อตัด)<br>
            🔲 JRCP — Jointed Reinforced Concrete (มีเหล็กเสริม)<br>
            🔲 CRCP — Continuously Reinforced (เหล็กเสริมต่อเนื่อง)<br><br>
            <b style="color:#d0a0f0;">การแปลงหน่วย:</b><br>
            1 MPa = 145.038 psi | 1 inch = 2.54 cm | S0(rigid)=0.30–0.40
            </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="{'info-box' if is_flex else 'info-box-r'}">
        <b style="color:{'#a8d0f0' if is_flex else '#d0a0f0'};">ขั้นตอนออกแบบ:</b><br>
        1. กำหนด W18 จากการสำรวจจราจร<br>
        2. เลือก Reliability (R) → หา ZR<br>
        3. กำหนด S0, pi, pt<br>
        {"4. กำหนด aᵢ, mᵢ แต่ละชั้น<br>5. แก้สมการหา SN required<br>6. คำนวณความหนา Dᵢ แต่ละชั้น<br>7. ตรวจสอบ SN provided >= SN required" if is_flex else
         "4. เลือกเกรดคอนกรีต → Sc, Ec<br>5. วัด CBR → k subgrade<br>6. กำหนด Base → k effective<br>7. เลือกประเภทแผ่น → J, Cd<br>8. แก้สมการหา D (ความหนาแผ่น)"}
        </div>""", unsafe_allow_html=True)

    st.markdown("""<div class="info-box" style="margin-top:12px;">
    <b style="color:#a8d0f0;">อ้างอิง:</b>
    AASHTO (1993). Guide for Design of Pavement Structures. Washington D.C. |
    กรมทางหลวง (2566). มาตรฐานการออกแบบโครงสร้างชั้นทาง. |
    Huang, Y.H. (2004). Pavement Analysis and Design, 2nd Ed. Pearson.
    </div>""", unsafe_allow_html=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border-color:#1e3a5f;margin:28px 0 10px 0;">
<div style="text-align:center;color:#2d4a6e;font-size:.76rem;">
    🛣️ กรมทางหลวง — Department of Highways Thailand &nbsp;|&nbsp;
    AASHTO 1993 Pavement Design System (Flexible + Rigid)<br>
    <span style="font-size:.66rem;color:#1e3040;">
    Streamlit + Python | สำหรับการศึกษาและประกอบการออกแบบเบื้องต้นเท่านั้น
    </span>
</div>""", unsafe_allow_html=True)
