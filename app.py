import streamlit as st
import mediapipe as mp
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
import plotly.graph_objects as go
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

from hmm_model import DrowsinessHMM, STATES, extract_events

# ================== 1. PAGE CONFIG ==================
st.set_page_config(page_title="Drowsiness Detection | HMM", page_icon="😴", layout="wide")

# ================== 2. COLOR THEMES ==================
THEMES = {
    "🌊 Ocean Blue": dict(
        bg1="#071426", bg2="#0B1F3A", bg3="#102A43", text="#EAF2FF", muted="#CBD5E1",
        heading="#DBEAFE", card="rgba(20,45,77,0.82)", border="rgba(96,165,250,0.30)",
        accent="#2563EB", accent2="#102A43", glow="#60A5FA", side1="#071426", side2="#102A43",
        card_solid="#FFFFFF", card_text="#475569"),
    "🌿 Emerald Night": dict(
        bg1="#04140F", bg2="#072A20", bg3="#0B3B2E", text="#E8FFF5", muted="#BBE5D3",
        heading="#D1FAE5", card="rgba(10,60,45,0.82)", border="rgba(52,211,153,0.30)",
        accent="#059669", accent2="#064E3B", glow="#34D399", side1="#04140F", side2="#0B3B2E",
        card_solid="#F0FDF4", card_text="#365314"),
    "🌅 Sunset Orange": dict(
        bg1="#1C0F0A", bg2="#33150C", bg3="#4A1D0F", text="#FFF4EC", muted="#FDDCC4",
        heading="#FFEDD5", card="rgba(90,40,20,0.80)", border="rgba(251,146,60,0.35)",
        accent="#EA580C", accent2="#7C2D12", glow="#FB923C", side1="#1C0F0A", side2="#4A1D0F",
        card_solid="#FFF7ED", card_text="#7C2D12"),
    "🔮 Purple Neon": dict(
        bg1="#0E0720", bg2="#1A0B3B", bg3="#2A1060", text="#F3EBFF", muted="#DDD0F5",
        heading="#EDE9FE", card="rgba(50,25,100,0.80)", border="rgba(167,139,250,0.35)",
        accent="#7C3AED", accent2="#3B0764", glow="#A78BFA", side1="#0E0720", side2="#2A1060",
        card_solid="#FAF5FF", card_text="#4C1D95"),
    "☀️ Clean Light": dict(
        bg1="#F8FAFC", bg2="#EEF4FF", bg3="#E0ECFF", text="#0F172A", muted="#334155",
        heading="#1E3A8A", card="rgba(255,255,255,0.95)", border="rgba(37,99,235,0.25)",
        accent="#2563EB", accent2="#1E40AF", glow="#2563EB", side1="#E0ECFF", side2="#F8FAFC",
        card_solid="#FFFFFF", card_text="#334155"),
}
STATE_COLORS = {0: "#16A34A", 1: "#F59E0B", 2: "#DC2626"}

# ================== 3. SESSION STATE ==================
st.session_state.setdefault("analysis_result", None)
st.session_state.setdefault("theme", "🌊 Ocean Blue")
st.session_state.setdefault("animations", True)
st.session_state.setdefault("bg_anim", True)

# ================== 4. SIDEBAR (theme + navigation) ==================
st.sidebar.markdown("## 🎨 Appearance")
st.sidebar.selectbox("Color theme", list(THEMES.keys()), key="theme")
st.sidebar.checkbox("✨ Enable animations", key="animations")
st.sidebar.checkbox("🌌 Animated background", key="bg_anim")
P = THEMES[st.session_state.theme]

# ================== 5. CSS ==================
css = """
<style>
.stApp {
    background:
        radial-gradient(circle at 10% 10%, __GLOW__22, transparent 35%),
        radial-gradient(circle at 90% 85%, __ACCENT__22, transparent 35%),
        linear-gradient(135deg, __BG1__ 0%, __BG2__ 50%, __BG3__ 100%);
    color: __TEXT__;
}
.block-container { max-width: 1450px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, __SIDE1__, __SIDE2__);
    border-right: 1px solid __BORDER__;
}
[data-testid="stSidebar"] * { color: __TEXT__; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 10px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: __ACCENT__1A; border: 1px solid __BORDER__;
    border-radius: 12px; padding: 12px 14px; transition: all 0.25s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: __ACCENT__55; border-color: __GLOW__; transform: translateX(6px);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: __HEADING__; font-weight: 700; }
.stApp p, .stApp li, .stApp label { color: __MUTED__; }
[data-testid="stMetric"] {
    background: __CARD__; border: 1px solid __BORDER__; border-radius: 16px;
    padding: 20px; box-shadow: 0 8px 25px rgba(0,0,0,0.18); transition: all 0.3s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-5px); border-color: __GLOW__;
    box-shadow: 0 14px 32px rgba(0,0,0,0.28); }
[data-testid="stMetricLabel"] { color: __MUTED__ !important; }
[data-testid="stMetricValue"] { color: __HEADING__ !important; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, __ACCENT2__, __ACCENT__);
    color: white; border: 1px solid __GLOW__; border-radius: 11px;
    padding: 10px 20px; font-weight: 600; transition: all 0.25s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px) scale(1.03); box-shadow: 0 8px 20px __GLOW__55; color: white;
}
[data-testid="stFileUploader"] {
    background: __CARD__; border: 2px dashed __GLOW__; border-radius: 15px; padding: 18px;
}
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 10px 18px; transition: all .2s; }
.stTabs [data-baseweb="tab"]:hover { background: __ACCENT__33; }
.stTabs [aria-selected="true"] { background: __ACCENT__44; }
[data-testid="stExpander"] { background: __CARD__; border: 1px solid __BORDER__; border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: __BORDER__; }
footer { visibility: hidden; }
.hover-card { transition: all 0.3s ease; }
.hover-card:hover { transform: translateY(-8px) scale(1.02); box-shadow: 0 16px 36px rgba(0,0,0,0.30); }
"""
if st.session_state.animations:
    css += """
@keyframes fadeUp { from {opacity:0; transform:translateY(18px);} to {opacity:1; transform:translateY(0);} }
@keyframes pulse { 0%,100% {box-shadow:0 0 0 0 __GLOW__66;} 50% {box-shadow:0 0 0 14px transparent;} }
.block-container > div { animation: fadeUp 0.6s ease both; }
.pulse-box { animation: pulse 2.4s infinite; }
"""
if st.session_state.bg_anim:
    css += """
@keyframes bgShift { 0% {background-position: 0 0, 0 0, 0% 50%;} 50% {background-position: 0 0, 0 0, 100% 50%;} 100% {background-position: 0 0, 0 0, 0% 50%;} }
@keyframes orbFloat {
    0%   { transform: translate(0,0) scale(1); }
    50%  { transform: translate(4%,-5%) scale(1.18); }
    100% { transform: translate(-5%,4%) scale(1.05); }
}
@keyframes drift { from { background-position: 0 0; } to { background-position: 0 -400px; } }
.stApp {
    background:
        radial-gradient(circle at 10% 10%, __GLOW__22, transparent 35%),
        radial-gradient(circle at 90% 85%, __ACCENT__22, transparent 35%),
        linear-gradient(135deg, __BG1__, __BG2__, __BG3__, __BG2__, __BG1__);
    background-size: 100% 100%, 100% 100%, 400% 400%;
    animation: bgShift 22s ease infinite;
}
.stApp::before {
    content: ""; position: fixed; inset: -10%; z-index: -1; pointer-events: none;
    background:
        radial-gradient(circle at 20% 30%, __GLOW__44 0, transparent 28%),
        radial-gradient(circle at 80% 70%, __ACCENT__44 0, transparent 30%),
        radial-gradient(circle at 55% 95%, __GLOW__33 0, transparent 25%);
    filter: blur(35px);
    animation: orbFloat 18s ease-in-out infinite alternate;
}
.stApp::after {
    content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none; opacity: 0.45;
    background-image:
        radial-gradient(2px 2px at 20px 30px, __GLOW__, transparent),
        radial-gradient(2px 2px at 120px 90px, __TEXT__, transparent),
        radial-gradient(1.5px 1.5px at 220px 200px, __GLOW__, transparent),
        radial-gradient(2px 2px at 320px 140px, __TEXT__, transparent),
        radial-gradient(1.5px 1.5px at 70px 300px, __GLOW__, transparent),
        radial-gradient(2px 2px at 360px 350px, __GLOW__, transparent);
    background-size: 400px 400px;
    animation: drift 40s linear infinite;
}
.stApp { isolation: isolate; }
@media (prefers-reduced-motion: reduce) {
    .stApp, .stApp::before, .stApp::after { animation: none !important; }
}
"""
css += "</style>"
for key, val in {**P, **{k: v for k, v in P.items()}}.items():
    css = css.replace(f"__{key.upper()}__", val)
st.markdown(css, unsafe_allow_html=True)

# ================== 6. HEADER ==================
st.markdown(f"""
<div class="pulse-box" style="background:linear-gradient(90deg,{P['accent2']},{P['accent']});padding:28px;border-radius:15px;margin-bottom:25px;">
    <h1 style="color:white;margin:0;">😴 Drowsiness & Microsleep Detection</h1>
    <p style="color:#F1F5F9;margin:8px 0 0 0;">Intelligent Driver Safety Monitoring using Hidden Markov Model</p>
</div>
""", unsafe_allow_html=True)

# ================== 7. SIDEBAR NAV ==================
st.sidebar.markdown(f"<h2 style='color:{P['glow']};'>DROWSINESS AI</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.caption("MAIN MENU")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "📹 Upload Video",
        "🎥 Live Webcam",
        "📊 Analysis Reports",
        "🧠 How It Works",
        "📘 About Project",
        "⚙️ Settings"
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.markdown(f"""
<div style="background:{P['accent']}26;padding:15px;border-radius:12px;border:1px solid {P['border']};">
    <p style="color:{P['glow']};font-weight:bold;margin:0;">🛡️ AI Safety Monitor</p>
    <p style="font-size:12px;margin:5px 0 0 0;">Powered by Hidden Markov Model</p>
</div>
""", unsafe_allow_html=True)

# ================== 8. HELPERS ==================
def toast(msg, icon="✅"):
    if hasattr(st, "toast"):
        st.toast(msg, icon=icon)


def calculate_ear(landmarks, width, height):
    left_eye = [33, 160, 158, 133, 153, 144]
    right_eye = [362, 385, 387, 263, 373, 380]

    def eye_ratio(indices):
        p1, p2, p3, p4, p5, p6 = [
            np.array((landmarks[i].x * width, landmarks[i].y * height)) for i in indices
        ]
        horizontal = np.linalg.norm(p1 - p4)
        if horizontal == 0:
            return None
        return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horizontal)

    left_ear, right_ear = eye_ratio(left_eye), eye_ratio(right_eye)
    if left_ear is None or right_ear is None:
        return None
    return float((left_ear + right_ear) / 2.0)


def ear_from_frame(frame, face_mesh):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None
    h, w = frame.shape[:2]
    return calculate_ear(results.multi_face_landmarks[0].landmark, w, h)


def chart_layout(fig, title, height=360):
    fig.update_layout(
        title=title, height=height,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=P["text"]), margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h"),
    )
    fig.update_xaxes(gridcolor=P["border"])
    fig.update_yaxes(gridcolor=P["border"])
    return fig



def timeline_chart(t, ears, path):
    fig = go.Figure()

    # EAR line
    fig.add_trace(go.Scatter(
        x=t,
        y=ears,
        name="Eye Aspect Ratio",
        mode="lines",
        line=dict(color=P["glow"], width=2)
    ))

    # Display all three HMM states
    for s in (0, 1, 2):
        fig.add_trace(go.Scatter(
            x=t,
            y=np.where(path == s, ears, np.nan),
            name=STATES[s],
            mode="markers",
            marker=dict(
                color=STATE_COLORS[s],
                size=7
            )
        ))

    chart_layout(
        fig,
        "Driver Drowsiness Monitoring – HMM Timeline",
        450
    )

    fig.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Eye Aspect Ratio (EAR)",
        xaxis=dict(
            rangeslider=dict(visible=True)
        ),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=-0.25
        )
    )

    return fig




def donut_chart(path):
    counts = [
        int((path == s).sum())
        for s in (0, 1, 2)
    ]

    fig = go.Figure(go.Pie(
        labels=STATES,
        values=counts,
        hole=0.65,
        marker=dict(
            colors=[
                "#22C55E",
                "#F59E0B",
                "#EF4444"
            ]
        ),
        textinfo="label+percent",
        textposition="outside",
        pull=[0, 0.04, 0.08]
    ))

    fig.update_layout(
        annotations=[dict(
            text="HMM<br>STATES",
            x=0.5,
            y=0.5,
            font=dict(size=17, color="white"),
            showarrow=False
        )]
    )

    return chart_layout(fig, "State Distribution", 360)



def gauge_chart(risk):
    if risk < 25:
        level = "LOW RISK"
        color = "#22C55E"
    elif risk < 60:
        level = "MODERATE RISK"
        color = "#F59E0B"
    else:
        level = "HIGH RISK"
        color = "#EF4444"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk,
        number=dict(suffix="%", font=dict(size=35)),
        title=dict(text=level, font=dict(color=color, size=20)),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color=color),
            steps=[
                dict(range=[0, 25], color="#164E63"),
                dict(range=[25, 60], color="#78350F"),
                dict(range=[60, 100], color="#7F1D1D")
            ],
            threshold=dict(
                line=dict(color="white", width=3),
                thickness=0.8,
                value=risk
            )
        )
    ))

    return chart_layout(fig, "Fatigue Risk Assessment", 320)



def risk_score(path):
    return float(min(100.0, (path == 1).mean() * 100 * 0.6 + (path == 2).mean() * 100 * 2.0))


# ================== 9. HMM ANALYSIS ==================
def analysis(ears, fps):
    if len(ears) < 10:
        st.warning("Not enough face frames for HMM analysis.")
        return None
    fps = fps if fps and fps > 0 else 30
    ears = np.asarray(ears, dtype=float)
    hmm = DrowsinessHMM(np.percentile(ears, 90))
    path = np.asarray(hmm.viterbi(ears))
    if len(path) != len(ears):
        st.error("HMM output length does not match the EAR data.")
        return None
    return {"ears": ears, "fps": fps, "path": path, "events": extract_events(path, fps),
            "duration": len(ears) / fps, "time": np.arange(len(ears)) / fps}


# ================== 10. RESULTS ==================

def make_pdf_report(result):
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    # Report title
    story.append(Paragraph(
        "Drowsiness & Microsleep Detection",
        styles["Title"]
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "HMM-Based Driver Safety Analysis Report",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 15))

    # Basic details
    story.append(Paragraph(
        f"Analysis Duration: {result['duration']:.2f} seconds",
        styles["BodyText"]
    ))

    story.append(Paragraph(
        f"Video FPS: {result['fps']:.2f}",
        styles["BodyText"]
    ))

    story.append(Spacer(1, 20))

    # State distribution
    path = np.asarray(result["path"])
    total = max(len(path), 1)

    data = [["HMM State", "Frames", "Percentage"]]

    for state, name in enumerate(STATES):
        count = int(np.sum(path == state))
        percentage = (count / total) * 100

        data.append([
            name,
            str(count),
            f"{percentage:.2f}%"
        ])

    table = Table(data, colWidths=[180, 100, 120])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(Paragraph("HMM State Distribution", styles["Heading2"]))
    story.append(Spacer(1, 10))
    story.append(table)

    story.append(Spacer(1, 20))

    # Microsleep events
    story.append(Paragraph(
        "Detected Microsleep Events",
        styles["Heading2"]
    ))

    events = result["events"]

    event_data = [["Event", "Start (seconds)", "Duration (seconds)"]]

    for i, (start, duration) in enumerate(events, start=1):
        event_data.append([
            str(i),
            f"{start:.2f}",
            f"{duration:.2f}"
        ])

    if not events:
        event_data.append(["No events detected", "-", "-"])

    event_table = Table(
        event_data,
        colWidths=[100, 140, 160]
    )

    event_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(Spacer(1, 10))
    story.append(event_table)

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "Note: This is an experimental academic analysis, "
        "not a certified driver-safety assessment.",
        styles["Italic"]
    ))

    doc.build(story)

    buffer.seek(0)
    return buffer.getvalue()

def render_analysis(result):
    ears, path, events = result["ears"], result["path"], result["events"]
    duration, t = result["duration"], result["time"]

    st.markdown("""
<div style="
    background:linear-gradient(120deg,#102A43,#1D4ED8);
    padding:20px;
    border-radius:15px;
    margin-bottom:20px;
">
    <h2 style="color:white;margin:0;">
        📊 Driver Safety Analysis Report
    </h2>
    <p style="color:#DBEAFE;margin:8px 0 0 0;">
        HMM-based Drowsiness and Microsleep Monitoring
    </p>
</div>
""", unsafe_allow_html=True)

    if events:
        longest = max(d for _, d in events)
        st.error(f"{len(events)} microsleep event(s) detected. Longest: {longest:.1f} seconds.")
    else:
        st.success("No microsleep events detected.")

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Timeline", "🎯 Risk & Distribution",
                                      "📋 Events", "🗂 Data"])
    with tab1:
        st.plotly_chart(timeline_chart(t, ears, path), use_container_width=True)

    with tab2:
        g1, g2 = st.columns(2)
        g1.plotly_chart(gauge_chart(risk_score(path)), use_container_width=True)
        g2.plotly_chart(donut_chart(path), use_container_width=True)
        st.caption("Risk score is a simple summary of drowsy and microsleep time. "
                   "It is for demonstration, not a validated safety metric.")

    with tab3:
        if events:
            df = pd.DataFrame(
                events,
            columns=["Start (seconds)", "Duration (seconds)"]
            )

            st.markdown("### 🔴 Detected Microsleep Events")

            min_dur = st.slider(
            "Show events longer than (seconds)",
            0.0,
            max(0.1, float(df["Duration (seconds)"].max())),
            0.0,
            0.1
            )

            filtered_df = df[
            df["Duration (seconds)"] >= min_dur
            ].round(2)

            st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
            )

            st.download_button(
            "⬇ Download Events CSV",
            data=filtered_df.to_csv(index=False),
            file_name="microsleep_events.csv",
            mime="text/csv"
            )

        else:
            st.info("No microsleep events to list.")


    with tab4:
        timeline_df = pd.DataFrame({
            "Time": t,
            "EAR": ears,
            "State": [STATES[int(s)] for s in path]
        })

        state_filter = st.multiselect(
            "Filter by state",
            STATES,
            default=STATES
        )

        st.dataframe(
            timeline_df[timeline_df["State"].isin(state_filter)],
            use_container_width=True
        )

        st.download_button(
            "⬇ Download Analysis Report (CSV)",
            data=timeline_df.to_csv(index=False),
            file_name="drowsiness_analysis.csv",
            mime="text/csv"
        )
        st.download_button(
         label="📄 Download PDF Report",
         data=make_pdf_report(result),
        file_name="Drowsiness_Analysis_Report.pdf",
        mime="application/pdf",
        use_container_width=True
        )
# ================== 11. DASHBOARD ==================
if page == "🏠 Dashboard":
    st.markdown("## 🏠 Welcome to Drowsiness AI")
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,{P['accent2']},{P['accent']});padding:25px;border-radius:18px;margin-bottom:20px;">
        <h2 style="color:white;">Intelligent Driver Safety Monitoring</h2>
        <p style="color:#F1F5F9;">An HMM-based system that analyses eye movement patterns
        to identify possible drowsiness and microsleep states.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Detection States", "3")
    col2.metric("Core Algorithm", "HMM")
    col3.metric("Input Feature", "EAR")

    st.markdown("### 🚀 Quick Start")
    q1, q2, q3 = st.columns(3)
    for col, icon, title, text in [
        (q1, "📹", "1. Upload", "Choose a video with a clear face."),
        (q2, "🧠", "2. Analyse", "MediaPipe + HMM find the states."),
        (q3, "📊", "3. Review", "Explore charts, events and export CSV."),
    ]:
        col.markdown(f"""
        <div class="hover-card" style="background:{P['card']};border:1px solid {P['border']};padding:20px;border-radius:14px;">
            <h3>{icon} {title}</h3><p>{text}</p>
        </div>""", unsafe_allow_html=True)

    res = st.session_state.analysis_result
    if res:
        st.markdown("### 🕘 Last Analysis")
        d1, d2 = st.columns(2)
        d1.plotly_chart(gauge_chart(risk_score(res["path"])), use_container_width=True)
        d2.plotly_chart(donut_chart(res["path"]), use_container_width=True)
    else:
        st.info("No analysis yet. Open **Upload Video** in the sidebar to start.")

# ================== 12. VIDEO UPLOAD ==================
elif page == "📹 Upload Video":
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,{P['accent2']},{P['accent']});padding:25px;border-radius:18px;margin-bottom:25px;">
        <h2 style="color:white;">📹 Video Analysis Center</h2>
        <p style="color:#F1F5F9;">Upload a recorded video to identify Alert, Drowsy and
        Microsleep patterns using a Hidden Markov Model.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("⚙️ Analysis options"):
        stride = st.slider("Process every Nth frame (higher = faster, less detail)", 1, 5, 1)

    uploaded_file = st.file_uploader("Choose your video", type=["mp4", "avi", "mov", "mkv"],
                                     help="Upload a video with a clearly visible face.")

    if uploaded_file is not None:
        st.video(uploaded_file)

        if st.button("▶ Start Video Analysis", type="primary"):
            suffix = os.path.splitext(uploaded_file.name)[1]
            temp_path, cap = None, None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                    tf.write(uploaded_file.getvalue())
                    temp_path = tf.name

                cap = cv2.VideoCapture(temp_path)
                if not cap.isOpened():
                    st.error("Unable to open the uploaded video.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not fps or fps <= 0:
                        fps = 30
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    ears = []
                    progress = st.progress(0)
                    status = st.empty()

                    with mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5,
                    ) as face_mesh:
                        frame_count = 0
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break
                            if frame_count % stride == 0:
                                ear = ear_from_frame(frame, face_mesh)
                                if ear is not None:
                                    ears.append(ear)
                            frame_count += 1
                            if total_frames > 0 and frame_count % 5 == 0:
                                progress.progress(min(frame_count / total_frames, 1.0))
                            if frame_count % 30 == 0:
                                status.info(f"Processing frame {frame_count}...")

                    cap.release()
                    cap = None
                    progress.progress(1.0)
                    status.success("Video processing completed.")

                    if len(ears) < 10:
                        st.warning("Not enough face frames detected. "
                                   "Try a video with a clearly visible face.")
                    else:
                        result = analysis(ears, fps / stride)
                        if result is not None:
                            st.session_state.analysis_result = result
                            toast("HMM analysis completed!", "🎉")
                            render_analysis(result)
            except Exception as e:
                st.error(f"Video analysis error: {e}")
            finally:
                if cap is not None:
                    cap.release()
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

# ================== 13. LIVE WEBCAM ==================
elif page == "🎥 Live Webcam":
    st.markdown("## 🎥 Webcam Eye Monitoring")
    st.info("This page analyses a webcam snapshot. It is not continuous monitoring. "
            "Use Upload Video for sequential HMM analysis.")

    threshold = st.slider("Eyes-closed threshold (EAR)", 0.10, 0.35, 0.20, 0.01,
                          help="EAR below this value is treated as closed eyes in the snapshot.")
    camera_image = st.camera_input("Take a webcam picture")

    if camera_image is not None:
        frame = cv2.imdecode(np.frombuffer(camera_image.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                                 refine_landmarks=True) as face_mesh:
                ear = ear_from_frame(frame, face_mesh)
            if ear is None:
                st.warning("No face detected. Please try again.")
            else:
                left, right = st.columns([2, 1])
                left.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Captured image")
                right.metric("Eye Aspect Ratio (EAR)", f"{ear:.4f}")
                if ear < threshold:
                    right.error("😴 Eyes appear CLOSED")
                else:
                    right.success("👀 Eyes appear OPEN")
                st.caption("A single image cannot show drowsiness or microsleep, "
                           "which need a sequence of frames.")

# ================== 14. REPORTS ==================
elif page == "📊 Analysis Reports":
    st.markdown("## 📊 Analysis Reports")
    if st.session_state.analysis_result is None:
        st.info("No reports available yet. Upload and analyse a video first.")
    else:
        render_analysis(st.session_state.analysis_result)

# ================== 15. HOW IT WORKS ==================
elif page == "🧠 How It Works":
    st.markdown("## 🧠 How the HMM System Works")
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,{P['accent2']},{P['accent']});padding:22px;border-radius:15px;">
        <h3 style="color:white;">System Pipeline</h3>
        <p style="color:#F1F5F9;">Video Frame → MediaPipe FaceMesh → EAR → Hidden Markov Model → Detection</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🚦 Detection States")
    cols = st.columns(3)
    for col, color, title, text in [
        (cols[0], STATE_COLORS[0], "🟢 Alert", "Eyes appear open and alert."),
        (cols[1], STATE_COLORS[1], "🟠 Drowsy", "Eye closure patterns indicate possible drowsiness."),
        (cols[2], STATE_COLORS[2], "🔴 Microsleep", "A possible microsleep pattern is detected."),
    ]:
        col.markdown(f"""
        <div class="hover-card" style="background:{P['card_solid']};padding:18px;border-radius:12px;border-top:5px solid {color};">
            <h3 style="color:{color};">{title}</h3>
            <p style="color:{P['card_text']};">{text}</p>
        </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🛠 Technologies", "📊 HMM Methodology", "🎯 Objective"])
    with t1:
        st.markdown("- Python\n- Streamlit\n- OpenCV\n- MediaPipe FaceMesh\n"
                    "- NumPy\n- Pandas\n- Plotly\n- Hidden Markov Model")
    with t2:
        st.markdown("""
| Component | Description |
|---|---|
| Hidden States | Alert, Drowsy, Microsleep |
| Observation | Eye Aspect Ratio (EAR) |
| Emission | Gaussian distributions |
| Transition | Probabilistic state changes |
| Video Analysis | Viterbi algorithm |
""")
    with t3:
        st.info("To identify drowsiness and microsleep patterns using eye movement "
                "features and a Hidden Markov Model, supporting driver safety monitoring.")

# ================== 16. SETTINGS ==================
elif page == "⚙️ Settings":
    st.markdown("## ⚙️ Settings")
    st.markdown("### 🎨 Theme Preview")
    cols = st.columns(len(THEMES))
    for col, (name, th) in zip(cols, THEMES.items()):
        col.markdown(f"""
        <div style="background:linear-gradient(135deg,{th['bg1']},{th['accent']});height:70px;border-radius:12px;
                    border:2px solid {th['glow']};"></div>
        <p style="text-align:center;font-size:13px;">{name}</p>""", unsafe_allow_html=True)
    st.caption("Change the theme from the sidebar (Appearance).")

    st.markdown("### Project Information")
    st.write("**Project:** Drowsiness & Microsleep Detection")
    st.write("**Algorithm:** Hidden Markov Model")
    st.write("**Feature:** Eye Aspect Ratio")
    st.write("**Framework:** Streamlit")
    st.write("**Computer Vision:** OpenCV and MediaPipe")

    st.markdown("---")
    st.markdown("### Report Management")
    if st.button("🗑 Clear Previous Analysis"):
        st.session_state.analysis_result = None
        toast("Previous analysis cleared.", "🗑")
        st.success("Previous analysis cleared.")
    st.caption("This system is an academic prototype, not a certified driver-safety device.")

elif page == "📘 About Project":

    st.markdown("## 📘 About Project")

    st.subheader("Project Title")
    st.write("Drowsiness and Microsleep Pattern Detection Using Hidden Markov Model")

    st.subheader("📌 Introduction")
    st.write("""
    This project is designed to identify possible driver drowsiness
    and microsleep patterns by analysing eye movements using
    facial landmarks and a Hidden Markov Model.
    """)

    st.subheader("🎯 Objectives")
    st.markdown("""
    - Detect Alert, Drowsy and Microsleep states.
    - Calculate Eye Aspect Ratio (EAR).
    - Apply a three-state Hidden Markov Model.
    - Identify microsleep events.
    - Generate visual reports and PDF results.
    """)

    st.subheader("🛠️ Technologies Used")
    st.markdown("""
    - Python
    - Streamlit
    - OpenCV
    - MediaPipe
    - NumPy
    - Pandas
    - Plotly
    - Hidden Markov Model
    - ReportLab
    """)

    st.subheader("⚙️ Working Methodology")
    st.markdown("""
    1. Upload a video or capture a webcam image.
    2. Detect facial landmarks.
    3. Calculate EAR values.
    4. Analyse EAR sequences using HMM.
    5. Identify Alert, Drowsy and Microsleep states.
    6. Display analysis results and generate reports.
    """)

    st.subheader("⚠️ Limitations")
    st.write("""
    This is an academic prototype. Accuracy may vary with
    lighting, camera quality and face visibility. It is not
    a certified driver safety system.
    """)
# ================== 17. FOOTER ==================

st.markdown("""
<div style="
    background:linear-gradient(120deg,#102A43,#1D4ED8);
    padding:18px;
    border-radius:12px;
    text-align:center;
    margin-top:35px;
">
    <h4 style="color:white;margin:0;">
        😴 Drowsiness AI
    </h4>
    <p style="color:#DBEAFE;margin:6px 0;">
        Intelligent Driver Safety Monitoring using HMM
    </p>
    <p style="color:#BFDBFE;font-size:12px;margin:0;">
        Academic Project | Powered by Python, MediaPipe & HMM
    </p>
</div>
""", unsafe_allow_html=True)
