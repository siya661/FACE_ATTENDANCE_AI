"""FaceAttend AI - FRONTEND (Streamlit)
Run:  streamlit run app.py"""
import datetime as dt

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import backend as bk

C1, C2, C3, C4, C5, C6 = "#3B1F0E", "#6A2E14", "#A14E22", "#D2693C", "#E8A067", "#FCE9DB"

st.set_page_config(page_title="FaceAttend AI", page_icon="🎯", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&family=Orbitron:wght@600;800&display=swap');
:root{--c1:#3B1F0E;--c2:#6A2E14;--c3:#A14E22;--c4:#D2693C;--c5:#E8A067;--c6:#FCE9DB;}
html,body,.stApp,[class*="css"]{font-family:'Poppins',sans-serif;color:var(--c6);}
.stApp{background:
 radial-gradient(1100px 600px at 88% -10%,rgba(210,105,60,.38),transparent 60%),
 radial-gradient(900px 520px at -10% 110%,rgba(161,78,34,.40),transparent 60%),
 linear-gradient(135deg,#3B1F0E 0%,#26130a 100%);background-attachment:fixed;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2rem;max-width:1250px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#3B1F0E 0%,#6A2E14 160%);border-right:1px solid rgba(232,160,103,.28);}
p,label,span,li,.stMarkdown{color:var(--c6);}
h1,h2,h3{font-family:'Orbitron',sans-serif;color:var(--c6);}

.hero{position:relative;overflow:hidden;padding:34px 38px;border-radius:26px;margin-bottom:24px;
 background:linear-gradient(120deg,#6A2E14 0%,#A14E22 55%,#D2693C 100%);
 box-shadow:0 22px 60px rgba(0,0,0,.5),inset 0 0 0 1px rgba(252,233,219,.16);}
.hero:after{content:"";position:absolute;inset:-60%;pointer-events:none;
 background:conic-gradient(from 0deg,transparent 0,rgba(252,233,219,.20) 12%,transparent 30%);animation:spin 9s linear infinite;}
.hero>*{position:relative;z-index:2;}
.hero-t{font-family:'Orbitron',sans-serif;font-weight:800;font-size:40px;margin:12px 0 4px;color:#FCE9DB;text-shadow:0 4px 26px rgba(0,0,0,.4);}
.hero-s{font-size:15px;color:rgba(252,233,219,.88);margin:0;}
@keyframes spin{to{transform:rotate(360deg)}}
.live{display:inline-flex;gap:8px;align-items:center;background:rgba(59,31,14,.6);padding:5px 14px;border-radius:99px;font-size:11px;letter-spacing:2px;}
.live i{width:8px;height:8px;border-radius:50%;background:#E8A067;animation:pulse 1.6s infinite;}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(232,160,103,.8)}70%{box-shadow:0 0 0 10px rgba(232,160,103,0)}100%{box-shadow:0 0 0 0 rgba(232,160,103,0)}}

.kpi{position:relative;overflow:hidden;background:linear-gradient(145deg,rgba(106,46,20,.85),rgba(59,31,14,.9));
 border:1px solid rgba(232,160,103,.30);border-radius:22px;padding:20px 22px;transition:.3s;backdrop-filter:blur(8px);}
.kpi:before{content:"";position:absolute;top:0;left:-120%;width:60%;height:100%;
 background:linear-gradient(90deg,transparent,rgba(252,233,219,.12),transparent);transition:.7s;}
.kpi:hover:before{left:140%;}
.kpi:hover{transform:translateY(-7px) scale(1.02);border-color:#E8A067;box-shadow:0 18px 44px rgba(210,105,60,.38);}
.kpi-ic{font-size:26px;}
.kpi-v{font-family:'Orbitron',sans-serif;font-weight:800;font-size:34px;line-height:1.2;
 background:linear-gradient(90deg,#E8A067,#FCE9DB);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.kpi-l{color:#E8A067;font-size:12px;text-transform:uppercase;letter-spacing:1.8px;font-weight:600;}
.kpi-s{color:rgba(252,233,219,.6);font-size:12px;margin-top:2px;}

.sec{font-family:'Orbitron',sans-serif;font-size:15px;letter-spacing:2.5px;color:#E8A067;margin:26px 0 6px;
 padding-left:12px;border-left:4px solid #D2693C;text-transform:uppercase;}

.res{display:flex;align-items:center;gap:14px;padding:14px 18px;border-radius:16px;margin:10px 0;
 background:rgba(106,46,20,.6);border:1px solid rgba(232,160,103,.3);animation:pop .4s ease;}
.res.ok{border-left:6px solid #D2693C;} .res.unk{border-left:6px solid #A14E22;opacity:.85;}
.res small{color:rgba(252,233,219,.7);}
.av{width:44px;height:44px;border-radius:50%;display:flex;align-items:center;justify-content:center;
 font-family:'Orbitron',sans-serif;font-weight:800;background:linear-gradient(135deg,#D2693C,#E8A067);color:#3B1F0E;}
.badge{margin-left:auto;padding:4px 12px;border-radius:99px;font-size:11px;font-weight:700;background:#D2693C;color:#FCE9DB;letter-spacing:1px;}
.badge.dim{background:#6A2E14;color:#E8A067;border:1px solid #A14E22;}
@keyframes pop{from{transform:scale(.92);opacity:0}to{transform:scale(1);opacity:1}}

.brand{font-family:'Orbitron',sans-serif;font-weight:800;font-size:22px;letter-spacing:2px;
 background:linear-gradient(90deg,#E8A067,#FCE9DB);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:2px;}
.brand-s{font-size:11px;letter-spacing:3px;color:#E8A067;margin-bottom:18px;}

.stButton>button,.stDownloadButton>button{background:linear-gradient(90deg,#A14E22,#D2693C);color:#FCE9DB;border:0;
 border-radius:14px;padding:.65rem 1.4rem;font-weight:600;box-shadow:0 8px 24px rgba(210,105,60,.35);transition:.25s;}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);filter:brightness(1.12);
 box-shadow:0 12px 32px rgba(232,160,103,.5);color:#fff;border:0;}
button[data-baseweb="tab"]{color:#E8A067;font-weight:600;}
button[data-baseweb="tab"][aria-selected="true"]{color:#FCE9DB;}
div[data-baseweb="tab-highlight"]{background:#D2693C!important;}
div[data-baseweb="tab-border"]{background:rgba(232,160,103,.2)!important;}
.stTextInput input,div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{background:rgba(59,31,14,.85)!important;
 color:#FCE9DB!important;border:1px solid #A14E22!important;border-radius:12px!important;}
[data-testid="stFileUploader"] section{background:rgba(106,46,20,.4);border:2px dashed #D2693C;border-radius:16px;}
[data-testid="stFileUploader"] section *{color:#FCE9DB!important;}
div[role="radiogroup"] label{background:rgba(252,233,219,.05);padding:10px 14px;border-radius:12px;margin-bottom:6px;
 border:1px solid transparent;transition:.2s;width:100%;}
div[role="radiogroup"] label:hover{border-color:#D2693C;background:rgba(210,105,60,.18);transform:translateX(4px);}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#D2693C,#E8A067);}
[data-testid="stAlert"]{background:rgba(106,46,20,.55);border:1px solid #A14E22;border-radius:14px;color:#FCE9DB;}
hr{border-color:rgba(232,160,103,.2);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def hero(title, sub):
    st.markdown(
        f'<div class="hero"><span class="live"><i></i>SYSTEM ONLINE</span>'
        f'<div class="hero-t">{title}</div><p class="hero-s">{sub}</p></div>',
        unsafe_allow_html=True,
    )


def sec(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def kpi(icon, label, value, sub=""):
    return (f'<div class="kpi"><div class="kpi-ic">{icon}</div><div class="kpi-v">{value}</div>'
            f'<div class="kpi-l">{label}</div><div class="kpi-s">{sub}</div></div>')


def style(fig, h=340):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C6, family="Poppins"), margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(232,160,103,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(232,160,103,.12)", zeroline=False)
    return fig


def res_card(r):
    if r["student_id"] is None:
        return (f'<div class="res unk"><div class="av">?</div><div><b>Unknown face</b><br>'
                f'<small>confidence {r["confidence"] * 100:.0f}% (threshold se kam)</small></div></div>')
    badge = '<span class="badge">✔ MARKED PRESENT</span>' if r["new"] else '<span class="badge dim">ALREADY MARKED</span>'
    return (f'<div class="res ok"><div class="av">{r["name"][0]}</div><div><b>{r["name"]}</b><br>'
            f'<small>confidence {r["confidence"] * 100:.0f}%</small></div>{badge}</div>')


def show(out, res, fallback=False):
    c1, c2 = st.columns([1, 1])
    c1.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    with c2:
        if fallback:
            st.warning("Face detect nahi hua, isliye center ka area use kiya gaya.")
        for r in res:
            st.markdown(res_card(r), unsafe_allow_html=True)


def run_training():
    bar = st.progress(0.0, text="Starting...")
    meta = bk.train(lambda p, m: bar.progress(min(max(p, 0.0), 1.0), text=m))
    bar.empty()
    return meta


# ------------------------------------------------------------------ bootstrap (auto-train)
bk.init_db()
bk.ensure_students()
if not bk.model_exists():
    st.markdown('<div class="sec">First run: model khud train ho raha hai</div>', unsafe_allow_html=True)
    run_training()
    st.rerun()

bundle = bk.load_model()

with st.sidebar:
    st.markdown('<div class="brand">FACEATTEND</div><div class="brand-s">AI ATTENDANCE SYSTEM</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "📸 Mark Attendance", "➕ Enroll Student", "🧠 Train Model", "🗂️ Records"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    threshold = st.slider("Recognition threshold", 0.05, 0.90, 0.20, 0.05,
                          help="Kam = zyada faces accept, zyada = strict")
    st.caption(f"Model accuracy: **{bundle['accuracy'] * 100:.1f}%**  \nClasses: {bundle['n_classes']}")


# ================================================================== DASHBOARD
if page == "📊 Dashboard":
    hero("ATTENDANCE COMMAND CENTER", "Live analytics, face recognition aur smart insights - ek hi jagah.")
    df = bk.attendance_df()
    stu = bk.get_students()
    today = dt.date.today().isoformat()
    tdf = df[df["date"] == today] if not df.empty else df
    total = len(stu)
    present = int(tdf["student_id"].nunique()) if not tdf.empty else 0
    absent = total - present
    rate = present / total * 100 if total else 0

    k = st.columns(4)
    k[0].markdown(kpi("👥", "Total Students", total, "enrolled in system"), unsafe_allow_html=True)
    k[1].markdown(kpi("✅", "Present Today", present, today), unsafe_allow_html=True)
    k[2].markdown(kpi("🚫", "Absent Today", absent, "abhi tak mark nahi"), unsafe_allow_html=True)
    k[3].markdown(kpi("⚡", "Attendance Rate", f"{rate:.0f}%", f"model acc {bundle['accuracy'] * 100:.0f}%"),
                  unsafe_allow_html=True)

    if df.empty:
        st.info("Abhi koi attendance data nahi hai. 'Mark Attendance' page par demo capture karo, ya niche button se 30 din ka demo data bharo.")
        if st.button("✨ Seed 30-day demo history"):
            bk.seed_demo_history(30)
            st.rerun()
    else:
        c1, c2 = st.columns([2, 1])
        with c1:
            sec("📈 30-day trend")
            daily = df.groupby("date")["student_id"].nunique().reset_index(name="present").sort_values("date").tail(30)
            fig = px.area(daily, x="date", y="present", line_shape="spline")
            fig.update_traces(fillcolor="rgba(210,105,60,.28)", line=dict(width=3, color=C5))
            st.plotly_chart(style(fig), key="trend")
        with c2:
            sec("🍩 Today")
            fig = go.Figure(go.Pie(labels=["Present", "Absent"], values=[present, max(absent, 0)], hole=0.68,
                                   marker=dict(colors=[C4, C2], line=dict(color=C5, width=2)), textinfo="label+percent"))
            fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig), key="donut")

        c3, c4 = st.columns(2)
        with c3:
            sec("🏆 Top attendance %")
            days_total = max(df["date"].nunique(), 1)
            cnt = df.groupby("name")["date"].nunique().sort_values(ascending=False).head(10).reset_index(name="days")
            cnt["pct"] = cnt["days"] / days_total * 100
            fig = px.bar(cnt.sort_values("pct"), x="pct", y="name", orientation="h", color="pct",
                         color_continuous_scale=[[0, C2], [0.5, C4], [1, C5]])
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style(fig, 380), key="top")
        with c4:
            sec("⏰ Arrival time")
            hr = df.copy()
            hr["hour"] = pd.to_datetime(hr["time"], format="%H:%M:%S").dt.hour
            hh = hr.groupby("hour").size().reset_index(name="count")
            fig = px.bar(hh, x="hour", y="count", color="count", color_continuous_scale=[[0, C3], [1, C5]])
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style(fig, 380), key="hours")

        sec("🔥 Presence heatmap (last 14 days)")
        last = sorted(df["date"].unique())[-14:]
        sub = df[df["date"].isin(last)]
        top = sub.groupby("name")["date"].nunique().sort_values(ascending=False).head(15).index
        piv = (sub[sub["name"].isin(top)].assign(v=1)
               .pivot_table(index="name", columns="date", values="v", aggfunc="max", fill_value=0).reindex(top))
        fig = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns), y=list(piv.index),
                                   colorscale=[[0, C1], [1, C5]], showscale=False, xgap=3, ygap=3))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 460), key="heat")

        sec("🧾 Aaj ka log")
        if tdf.empty:
            st.caption("Aaj abhi koi present nahi.")
        else:
            t = tdf[["time", "name", "confidence", "method"]].copy()
            t["confidence"] = (t["confidence"] * 100).round(1).astype(str) + "%"
            st.dataframe(t, hide_index=True)

# ================================================================== MARK ATTENDANCE
elif page == "📸 Mark Attendance":
    hero("MARK ATTENDANCE", "Camera nahi hai? Demo capture ya photo upload se bhi poora system chalta hai.")
    t1, t2, t3 = st.tabs(["🎲 Demo capture (no camera)", "🖼️ Upload photo", "📷 Webcam"])
    stu = bk.get_students()

    with t1:
        st.caption("Training photo ko noise + rotation + brightness se 'live capture' jaisa banaya jata hai - bina camera ke test karne ke liye.")
        who = st.selectbox("Student chuno", stu["name"].tolist())
        b1, b2 = st.columns(2)
        if b1.button("🎬 Simulate capture & recognize"):
            sid = int(stu.loc[stu["name"] == who, "student_id"].iloc[0])
            out, res, fb = bk.analyze(bk.demo_capture(sid), threshold, detect=False, method="demo")
            show(out, res, fb)
        if b2.button("🚀 Simulate full class (~85% present)"):
            rng = np.random.default_rng()
            prog = st.progress(0.0, text="Class scan ho rahi hai...")
            new, tot = 0, 0
            rows = stu.to_dict("records")
            for i, row in enumerate(rows):
                if rng.random() < 0.85:
                    _, res, _ = bk.analyze(bk.demo_capture(int(row["student_id"])), threshold, detect=False, method="demo")
                    new += sum(1 for r in res if r["new"])
                    tot += 1
                prog.progress((i + 1) / len(rows))
            prog.empty()
            st.success(f"{tot} students scan hue, {new} naye present mark hue. Dashboard dekho!")

    with t2:
        files = st.file_uploader("Class / group photo upload karo", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if files and st.button("🔍 Detect & mark"):
            for f in files:
                out, res, fb = bk.analyze(bk.read_upload(f.getvalue()), threshold, method="upload")
                show(out, res, fb)

    with t3:
        st.caption("Agar laptop/phone me camera chalta hai to yahan se live photo le sakte ho.")
        shot = st.camera_input("Photo lo")
        if shot is not None:
            out, res, fb = bk.analyze(bk.read_upload(shot.getvalue()), threshold, method="webcam")
            show(out, res, fb)

# ================================================================== ENROLL
elif page == "➕ Enroll Student":
    hero("ENROLL NEW STUDENT", "Naye student ki 3-10 clear photos daalo - model automatically dobara train hoga.")
    name = st.text_input("Full name")
    roll = st.text_input("Roll number")
    photos = st.file_uploader("Face photos (alag-alag angle / light)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if st.button("➕ Enroll & retrain"):
        if not name.strip() or not photos:
            st.error("Naam aur kam se kam 1 photo zaruri hai.")
        else:
            faces = []
            for f in photos:
                bgr = bk.read_upload(f.getvalue())
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                boxes = bk.detect_faces(bgr)
                if boxes:
                    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
                    faces.append(gray[y:y + h, x:x + w])
                else:
                    s = min(gray.shape)
                    y0, x0 = (gray.shape[0] - s) // 2, (gray.shape[1] - s) // 2
                    faces.append(gray[y0:y0 + s, x0:x0 + s])
            sid = bk.add_student(name.strip(), roll.strip() or f"NEW{len(bk.get_students())}")
            bk.save_enroll_faces(sid, faces)
            meta = run_training()
            st.success(f"{name} enroll ho gaya ({len(faces)} photos). Naya accuracy: {meta['accuracy'] * 100:.1f}%")

# ================================================================== TRAIN
elif page == "🧠 Train Model":
    hero("MODEL LAB", "PCA eigenfaces + classifier - bina camera ke, code khud dataset se train karta hai.")
    k = st.columns(4)
    k[0].markdown(kpi("🎯", "Test Accuracy", f"{bundle['accuracy'] * 100:.1f}%", "held-out photos"), unsafe_allow_html=True)
    k[1].markdown(kpi("🧬", "Samples", bundle["n_samples"], "with augmentation"), unsafe_allow_html=True)
    k[2].markdown(kpi("🧑‍🤝‍🧑", "People", bundle["n_classes"], "classes"), unsafe_allow_html=True)
    k[3].markdown(kpi("🕒", "Trained", bundle["trained_at"][5:16], bundle["source"][:26]), unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        sec("Accuracy")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=bundle["accuracy"] * 100, number=dict(suffix="%", font=dict(color=C6)),
            gauge=dict(axis=dict(range=[0, 100], tickcolor=C5), bar=dict(color=C4), bgcolor=C1,
                       borderwidth=2, bordercolor=C3, steps=[dict(range=[0, 100], color=C2)])))
        st.plotly_chart(style(fig, 300), key="gauge")
    with c2:
        sec("Dataset preview")
        X, _, _ = bk.base_faces()
        faces = list(X[::10][:24])
        grid = np.vstack([np.hstack(faces[i * 8:(i + 1) * 8]) for i in range(3)])
        tint = cv2.cvtColor(cv2.applyColorMap(grid, cv2.COLORMAP_PINK), cv2.COLOR_BGR2RGB)
        st.image(tint)

    if st.button("🚀 Re-train model"):
        meta = run_training()
        st.success(f"Training complete. Accuracy: {meta['accuracy'] * 100:.1f}%")
        st.rerun()

# ================================================================== RECORDS
else:
    hero("ATTENDANCE RECORDS", "Filter, summary aur CSV export.")
    df = bk.attendance_df()
    if df.empty:
        st.info("Abhi koi record nahi.")
    else:
        df["d"] = pd.to_datetime(df["date"]).dt.date
        c1, c2 = st.columns(2)
        who = c1.selectbox("Student", ["All"] + sorted(df["name"].unique().tolist()))
        rng_ = c2.date_input("Date range", (df["d"].min(), df["d"].max()))
        f = df.copy()
        if who != "All":
            f = f[f["name"] == who]
        if isinstance(rng_, (tuple, list)) and len(rng_) == 2:
            f = f[(f["d"] >= rng_[0]) & (f["d"] <= rng_[1])]
        sec("Records")
        st.dataframe(f.drop(columns=["d", "id"]), hide_index=True)
        st.download_button("⬇️ Download CSV", f.drop(columns=["d", "id"]).to_csv(index=False), "attendance.csv", "text/csv")
        sec("Student summary")
        days_total = max(df["date"].nunique(), 1)
        summ = df.groupby("name")["date"].nunique().reset_index(name="days_present")
        summ["attendance_%"] = (summ["days_present"] / days_total * 100).round(1)
        st.dataframe(summ.sort_values("attendance_%", ascending=False), hide_index=True)

    sec("⚠️ Danger zone")
    sure = st.checkbox("Haan, saara attendance delete karna hai")
    if st.button("🗑️ Clear all attendance") and sure:
        bk.clear_attendance()
        st.rerun()
