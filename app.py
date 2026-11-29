import os
import json
import time
import uuid
import hashlib
import html
import sqlite3
from datetime import datetime, timezone
from datetime import timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DeepFake Sentinel | Forensic Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
PREDICT_URL = f"{API_URL}/predict-video"
DEFAULT_THRESHOLD = 0.78
DB_PATH = os.getenv("CASE_DB_PATH", "data/cases.db")

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://host.docker.internal:5000"
)
MLFLOW_EXPERIMENT_NAME = "DeepFake_Sentinel_Predictions"

os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)

PAGES = {
    "Command Center": ("◈", "Operational overview"),
    "Video Forensics": ("◎", "Video investigation"),
    "Case Registry": ("▤", "Evidence & investigations"),
    "Model Intelligence": ("⌘", "AI architecture"),
    "MLOps Monitoring": ("◉", "Model performance monitoring"),
    "Gemini Chatbot": ("✦", "AI forensic assistant"),
}

st.session_state.setdefault("page", "Command Center")
st.session_state.setdefault("active_case", None)


# ============================================================
# 2. DATABASE
# ============================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def init_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigations (
                id TEXT PRIMARY KEY,
                date TEXT,
                filename TEXT,
                sha256 TEXT,
                duration REAL,
                prediction TEXT,
                fake REAL,
                real REAL,
                threshold REAL,
                low_margin INTEGER,
                result_json TEXT,
                user_id INTEGER
            )
        """)
        # Safe migration: preserve all existing investigation records.
        columns = {row[1] for row in conn.execute("PRAGMA table_info(investigations)").fetchall()}
        if "user_id" not in columns:
            conn.execute("ALTER TABLE investigations ADD COLUMN user_id INTEGER")
        conn.commit()


def save_case(case):
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO investigations
            (id, date, filename, sha256, duration, prediction, fake, real,
             threshold, low_margin, result_json, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            case["id"], case["date"], case["name"], case["sha"],
            case["duration"], case["prediction"], case["fake"],
            case["real"], case["threshold"], int(case["low_margin"]),
            json.dumps(case["result"]), case.get("user_id"),
        ))
        conn.commit()


def load_cases(user=None):
    with get_connection() as conn:
        if user and user.get("role") != "admin":
            rows = conn.execute("""
                SELECT id, date, filename, sha256, duration, prediction,
                       fake, real, threshold, low_margin, result_json, user_id
                FROM investigations WHERE user_id = ?
                ORDER BY date DESC
            """, (user["id"],)).fetchall()
        else:
            rows = conn.execute("""
                SELECT id, date, filename, sha256, duration, prediction,
                       fake, real, threshold, low_margin, result_json, user_id
                FROM investigations ORDER BY date DESC
            """).fetchall()

    cases = []
    for row in rows:
        try:
            result = json.loads(row[10]) if row[10] else {}
        except json.JSONDecodeError:
            result = {}

        cases.append({
            "id": row[0],
            "date": row[1],
            "name": row[2],
            "sha": row[3],
            "duration": row[4] or 0,
            "prediction": row[5],
            "fake": row[6] or 0,
            "real": row[7] or 0,
            "threshold": row[8] or DEFAULT_THRESHOLD * 100,
            "low_margin": bool(row[9]),
            "result": result,
            "user_id": row[11] if len(row) > 11 else None,
        })
    return cases


def delete_all_cases(user=None):
    with get_connection() as conn:
        if user and user.get("role") != "admin":
            conn.execute("DELETE FROM investigations WHERE user_id = ?", (user["id"],))
        else:
            conn.execute("DELETE FROM investigations")
        conn.commit()


init_database()


# ============================================================
# 3. GLOBAL DESIGN SYSTEM — DARK FORENSIC INTELLIGENCE
# ============================================================

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #080D18;
    --surface: #101827;
    --surface-2: #141F31;
    --surface-3: #19263A;
    --line: rgba(145,170,205,.15);
    --text: #EAF2FF;
    --muted: #8B9BB3;
    --cyan: #4DE2D0;
    --blue: #5D8CFF;
    --violet: #A78BFA;
    --red: #FF647C;
    --green: #4ED6A0;
    --amber: #F5BC63;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
      radial-gradient(ellipse at 80% -10%, rgba(44,104,157,.17), transparent 34%),
      radial-gradient(ellipse at 0% 35%, rgba(74,58,140,.10), transparent 28%),
      var(--bg);
    color: var(--text);
}

.block-container {
    max-width: 1580px;
    padding-top: 1.35rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: rgba(8,13,24,.88);
}
[data-testid="stToolbar"], #MainMenu, footer {
    visibility: hidden;
}

[data-testid="stSidebar"] {
    background: #0B1220;
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div {
    padding: 1.35rem 1rem;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--muted);
}

h1, h2, h3, h4, p, label, span, div {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3, h4 {
    color: var(--text) !important;
    letter-spacing: -.45px;
}
p, label {
    color: var(--muted);
}

.stButton > button, .stDownloadButton > button {
    min-height: 42px;
    border-radius: 10px;
    border: 1px solid rgba(135,164,205,.22);
    background: #172337;
    color: #DCE8F8;
    font-size: 12px;
    font-weight: 700;
    transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--cyan);
    color: var(--cyan);
    background: #1B2C42;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #287F9A, #3679D8);
    border: 1px solid rgba(77,226,208,.5);
    color: white;
    box-shadow: 0 7px 22px rgba(39,126,166,.18);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(100deg, #3298A8, #4788ED);
    color: white;
}

[data-testid="stFileUploaderDropzone"] {
    background: #111E30;
    border: 1px dashed rgba(77,226,208,.48);
    border-radius: 15px;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: #15263A;
    border-color: var(--cyan);
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {
    color: #A9BBD2 !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
    background: #111D2D;
    border-color: rgba(135,164,205,.22);
    border-radius: 9px;
    color: var(--text);
}
[data-baseweb="select"] * {
    color: var(--text);
}
[data-testid="stTextInput"] input {
    background: #111D2D;
    color: var(--text);
}
[data-testid="stMetric"] {
    background: #111B2A;
    border: 1px solid var(--line);
    border-radius: 13px;
    padding: 13px 16px;
}
[data-testid="stMetricLabel"] { color: #8FA2BD; }
[data-testid="stMetricValue"] { color: #F0F6FF; }
[data-testid="stMetricDelta"] { color: var(--cyan); }

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
}
[data-testid="stTabs"] button {
    color: #9EB0C8;
    font-weight: 700;
}
hr { border-color: var(--line); }
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #4DE2D0, #5D8CFF);
}
[data-testid="stAlert"] {
    border-radius: 11px;
}
.stCaption, [data-testid="stCaptionContainer"] {
    color: #8496B0;
}

/* video player */
video {
    border: 1px solid var(--line);
    border-radius: 12px;
}

/* scrollbars */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #0B1220; }
::-webkit-scrollbar-thumb { background: #26364D; border-radius: 8px; }
</style>
""")


# ============================================================
# 4. REUSABLE UI HELPERS
# ============================================================

def esc(value):
    return html.escape(str(value))


def ui(content):
    st.html(content)


def panel(content, padding=19, extra=""):
    ui(f"""
    <div style="
        background:linear-gradient(145deg,rgba(19,31,49,.98),rgba(14,23,37,.98));
        border:1px solid rgba(145,170,205,.15);
        border-radius:16px;
        padding:{padding}px;
        box-shadow:0 12px 35px rgba(0,0,0,.12);
        box-sizing:border-box;
        {extra}
    ">{content}</div>
    """)


def section_title(title, subtitle=None, tag=None):
    sub = f'<div style="color:#8295AF;font-size:11px;margin-top:5px">{esc(subtitle)}</div>' if subtitle else ""
    tag_html = f'<span style="font:10px DM Mono;color:#4DE2D0;border:1px solid rgba(77,226,208,.25);padding:5px 8px;border-radius:6px">{esc(tag)}</span>' if tag else ""
    ui(f"""
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin:4px 0 16px">
      <div>
        <div style="color:#EAF2FF;font-size:15px;font-weight:800;letter-spacing:-.2px">{esc(title)}</div>
        {sub}
      </div>
      {tag_html}
    </div>
    """)


def page_header(eyebrow, title, description):
    ui(f"""
    <div style="margin:8px 0 23px">
      <div style="font:10px 'DM Mono',monospace;color:#4DE2D0;letter-spacing:2px;margin-bottom:9px">{esc(eyebrow)}</div>
      <div style="font:700 31px 'Space Grotesk',sans-serif;color:#F1F6FF;letter-spacing:-1.1px">{esc(title)}</div>
      <div style="font-size:12px;color:#8B9BB3;margin-top:7px;line-height:1.7">{esc(description)}</div>
    </div>
    """)


def badge(label, kind="neutral"):
    palette = {
        "success": ("rgba(78,214,160,.12)", "#4ED6A0", "rgba(78,214,160,.28)"),
        "danger": ("rgba(255,100,124,.12)", "#FF7187", "rgba(255,100,124,.28)"),
        "warning": ("rgba(245,188,99,.12)", "#F5BC63", "rgba(245,188,99,.28)"),
        "cyan": ("rgba(77,226,208,.10)", "#4DE2D0", "rgba(77,226,208,.25)"),
        "blue": ("rgba(93,140,255,.12)", "#8EAEFF", "rgba(93,140,255,.28)"),
        "neutral": ("rgba(145,170,205,.10)", "#A9B9CF", "rgba(145,170,205,.2)"),
    }
    bg, fg, border = palette.get(kind, palette["neutral"])
    return f'<span style="display:inline-block;background:{bg};color:{fg};border:1px solid {border};padding:5px 9px;border-radius:6px;font:700 9px DM Mono,monospace;letter-spacing:.6px">{esc(label)}</span>'


def metric_card(icon, label, value, note, accent="#4DE2D0"):
    ui(f"""
    <div style="
      position:relative;overflow:hidden;
      background:linear-gradient(145deg,#142238,#101A2A);
      border:1px solid rgba(145,170,205,.16);
      border-radius:15px;padding:17px 18px;min-height:142px;
      box-shadow:0 10px 25px rgba(0,0,0,.10)
    ">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <div style="width:35px;height:35px;border-radius:10px;background:{accent}18;border:1px solid {accent}35;color:{accent};display:flex;align-items:center;justify-content:center;font-size:17px">{icon}</div>
        <div style="width:5px;height:5px;border-radius:50%;background:{accent};box-shadow:0 0 12px {accent}"></div>
      </div>
      <div style="font:9px 'DM Mono',monospace;color:#8EA2BD;letter-spacing:1.1px;margin-top:17px">{esc(label)}</div>
      <div style="font:700 27px 'Space Grotesk',sans-serif;color:#F1F6FF;margin-top:3px">{esc(value)}</div>
      <div style="font-size:9px;color:#778BA6;margin-top:4px">{esc(note)}</div>
      <div style="position:absolute;width:95px;height:95px;border:1px solid {accent}14;border-radius:50%;right:-38px;bottom:-55px"></div>
    </div>
    """)


def info_row(label, value):
    return f"""
    <div style="display:flex;justify-content:space-between;gap:14px;padding:10px 0;border-bottom:1px solid rgba(145,170,205,.10);font-size:10px">
      <span style="color:#8295AF">{esc(label)}</span>
      <span style="color:#DCE7F7;font-weight:700;text-align:right;overflow-wrap:anywhere">{esc(value)}</span>
    </div>
    """


def chart_layout(height=290):
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#91A4BE", size=10),
        margin=dict(l=12, r=12, t=18, b=12),
        xaxis=dict(showgrid=False, zeroline=False, color="#8295AF"),
        yaxis=dict(showgrid=True, gridcolor="rgba(145,170,205,.12)", zeroline=False, color="#8295AF"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )


# ============================================================
# 4B. AUTHENTICATION UI
# ============================================================

st.session_state.setdefault("auth_token", None)
st.session_state.setdefault("current_user", None)


def auth_request(path, payload=None, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        if path == "/auth/me":
            response = requests.get(
                f"{API_URL}{path}", headers=headers, timeout=12
            )
        else:
            response = requests.post(
                f"{API_URL}{path}", json=payload or {}, headers=headers, timeout=12
            )
        return response
    except requests.exceptions.RequestException as error:
        st.error(f"Impossible de joindre le service d'authentification : {error}")
        return None


def show_auth_screen():
    st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {background: radial-gradient(circle at 15% 15%, #122d42 0, #080d18 43%, #060a12 100%);}
    .auth-shell {max-width:900px;margin:5vh auto 0;padding:28px;border:1px solid rgba(77,226,208,.18);border-radius:24px;background:rgba(16,27,43,.82);box-shadow:0 24px 90px rgba(0,0,0,.35);}
    .auth-kicker {font:10px monospace;letter-spacing:2px;color:#4de2d0;text-align:center;margin-bottom:10px;}
    .auth-title {font:700 34px 'Space Grotesk',sans-serif;color:#eef5ff;text-align:center;}
    .auth-sub {font:13px sans-serif;color:#91a4be;text-align:center;margin:8px 0 24px;}
    </style>
    <div class="auth-shell"><div class="auth-kicker">AI VIDEO INTELLIGENCE / SECURE ACCESS</div>
    <div class="auth-title">DEEPFAKE SENTINEL</div>
    <div class="auth-sub">Secure workspace for video forensic investigations</div></div>
    """, unsafe_allow_html=True)
    left, center, right = st.columns([1, 1.25, 1])
    with center:
        mode = st.radio("Access", ["Login", "Sign Up"], horizontal=True, label_visibility="collapsed")
        if mode == "Login":
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email", placeholder="name@organization.com")
                password = st.text_input("Password", type="password", placeholder="Your password")
                submitted = st.form_submit_button("SIGN IN", use_container_width=True, type="primary")
            if submitted:
                response = auth_request("/auth/login", {"email": email.strip(), "password": password})
                if response is not None:
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.auth_token = data["access_token"]
                        st.session_state.current_user = data["user"]
                        st.session_state.page = "Command Center"
                        st.rerun()
                    else:
                        st.error(response.text[:400])
        else:
            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input("Full name", placeholder="Your name")
                email = st.text_input("Email", placeholder="name@organization.com")
                password = st.text_input("Password", type="password", help="Minimum 10 characters")
                confirm = st.text_input("Confirm password", type="password")
                submitted = st.form_submit_button("CREATE ACCOUNT", use_container_width=True, type="primary")
            if submitted:
                if password != confirm:
                    st.error("Les deux mots de passe ne correspondent pas.")
                else:
                    response = auth_request("/auth/signup", {
                        "full_name": full_name.strip(), "email": email.strip(), "password": password
                    })
                    if response is not None:
                        if response.status_code == 201:
                            data = response.json()
                            st.session_state.auth_token = data["access_token"]
                            st.session_state.current_user = data["user"]
                            st.session_state.page = "Command Center"
                            st.success("Compte créé. Connexion réussie.")
                            st.rerun()
                        else:
                            st.error(response.text[:400])
        st.caption("Les mots de passe sont stockés sous forme de hash sécurisé. Les sessions sont gérées par l'API.")


# ============================================================
# 5. API STATUS + ANALYSIS
# ============================================================

@st.cache_data(ttl=10, show_spinner=False)
def check_api(url):
    try:
        response = requests.get(f"{url}/openapi.json", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


online = check_api(API_URL)


def to_percent(value):
    value = float(value)
    return value * 100 if 0 <= value <= 1 else value


def get_threshold(result):
    return to_percent(result.get("threshold", DEFAULT_THRESHOLD))


# ============================================================
# 5B. MLOPS / MLFLOW DATA ACCESS
# ============================================================

@st.cache_data(ttl=15, show_spinner=False)
def load_mlflow_predictions():
    """Load real video-prediction runs from the MLflow experiment."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

        experiment = client.get_experiment_by_name(
            MLFLOW_EXPERIMENT_NAME
        )

        if experiment is None:
            return pd.DataFrame(), None

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=500,
            order_by=["attributes.start_time DESC"],
        )

        rows = []

        for run in runs:
            params = run.data.params
            metrics = run.data.metrics
            tags = run.data.tags

            start_time = run.info.start_time
            prediction_date = (
                datetime.fromtimestamp(start_time / 1000)
                if start_time else None
            )

            # The API logs these probability metrics as fractions (0 to 1).
            fake_probability = metrics.get("fake_probability", float("nan"))
            real_probability = metrics.get("real_probability", float("nan"))

            rows.append({
                "run_id": run.info.run_id,
                "date": prediction_date,
                "filename": params.get(
                    "filename",
                    tags.get("mlflow.runName", "Unknown")
                ),
                "prediction": params.get("prediction", "UNKNOWN").upper(),
                "fake_probability": fake_probability * 100,
                "real_probability": real_probability * 100,
                "processed_frames": metrics.get("processed_frames", 0),
                "threshold": float(
                    params.get("threshold", DEFAULT_THRESHOLD)
                ) * 100,
                "status": run.info.status,
            })

        dataframe = pd.DataFrame(rows)

        if not dataframe.empty:
            dataframe["date"] = pd.to_datetime(dataframe["date"])
            dataframe = dataframe.sort_values("date", ascending=False)

        return dataframe, None

    except Exception as error:
        return pd.DataFrame(), str(error)


def check_mlflow():
    try:
        response = requests.get(
            f"{MLFLOW_TRACKING_URI}/health",
            timeout=3
        )
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


# Validate the session against FastAPI each time Streamlit reruns.
if st.session_state.auth_token and not st.session_state.current_user:
    me_response = auth_request("/auth/me", token=st.session_state.auth_token)
    if me_response is not None and me_response.status_code == 200:
        st.session_state.current_user = me_response.json()
    else:
        st.session_state.auth_token = None

if st.session_state.auth_token and st.session_state.current_user:
    me_response = auth_request("/auth/me", token=st.session_state.auth_token)
    if me_response is None or me_response.status_code != 200:
        st.session_state.auth_token = None
        st.session_state.current_user = None
    else:
        st.session_state.current_user = me_response.json()

if not st.session_state.auth_token or not st.session_state.current_user:
    show_auth_screen()
    st.stop()

current_user = st.session_state.current_user


def analyze_video(upload):
    try:
        video_bytes = upload.getvalue()
        start = time.perf_counter()

        response = requests.post(
            PREDICT_URL,
            files={"file": (upload.name, video_bytes, upload.type or "video/mp4")},
            headers={"Authorization": f"Bearer {st.session_state.auth_token}"},
            timeout=600,
        )
        duration = time.perf_counter() - start

        if response.status_code != 200:
            st.error(f"API error {response.status_code}: {response.text[:500]}")
            return

        result = response.json()
        required = ("prediction", "fake_probability", "real_probability")
        missing = [field for field in required if field not in result]
        if missing:
            st.error(f"API response missing required fields: {', '.join(missing)}")
            return

        fake = to_percent(result["fake_probability"])
        real = to_percent(result["real_probability"])
        threshold = get_threshold(result)
        now = datetime.now()
        case_id = f"DFS-{now:%y%m%d}-{uuid.uuid4().hex[:6].upper()}"

        case = {
            "id": case_id,
            "date": now.strftime("%Y-%m-%d %H:%M:%S"),
            "name": upload.name,
            "sha": hashlib.sha256(video_bytes).hexdigest(),
            "duration": duration,
            "result": result,
            "fake": fake,
            "real": real,
            "threshold": threshold,
            "prediction": str(result["prediction"]).upper(),
            "low_margin": abs(fake - threshold) <= 10,
            "user_id": current_user["id"],
        }

        save_case(case)
        st.session_state.active_case = case["id"]
        st.success("Forensic analysis completed. Case registered successfully.")
        st.rerun()

    except requests.exceptions.Timeout:
        st.error("Analysis timed out. Try a shorter video.")
    except requests.exceptions.RequestException as error:
        st.error(f"Cannot connect to FastAPI: {error}")
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Unexpected API response: {error}")


# ============================================================
# 6. FORENSIC REPORT
# ============================================================

def show_result(case):
    result = case["result"]
    fake, real, threshold = case["fake"], case["real"], case["threshold"]
    is_fake = case["prediction"] == "FAKE"
    accent = "#FF7187" if is_fake else "#4ED6A0"
    verdict = "POTENTIAL MANIPULATION DETECTED" if is_fake else "NO MANIPULATION SIGNAL DETECTED"
    kind = "danger" if is_fake else "success"

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        panel(
            f"""
            <div style="font:10px DM Mono;color:#8295AF;letter-spacing:1.2px;margin-bottom:13px">MODEL VERDICT</div>
            {badge(case["prediction"], kind)}
            {" " + badge("MANUAL REVIEW", "warning") if case["low_margin"] else ""}
            <div style="font:700 20px 'Space Grotesk';color:{accent};margin-top:17px;line-height:1.25">{verdict}</div>
            <div style="font-size:10px;color:#8B9BB3;line-height:1.8;margin-top:9px">Automated screening result based on the sampled video frames and the configured decision threshold. This result is not definitive proof.</div>
            <div style="margin-top:22px;font-size:10px;color:#A8B8CE;font-weight:700">FAKE PROBABILITY <b style="float:right;color:#FF7187">{fake:.2f}%</b></div>
            <div style="height:7px;background:#26364B;border-radius:10px;margin-top:8px;overflow:hidden"><div style="height:7px;width:{max(0,min(100,fake)):.2f}%;background:linear-gradient(90deg,#C64C72,#FF7187);border-radius:10px"></div></div>
            <div style="margin-top:17px;font-size:10px;color:#A8B8CE;font-weight:700">REAL PROBABILITY <b style="float:right;color:#4ED6A0">{real:.2f}%</b></div>
            <div style="height:7px;background:#26364B;border-radius:10px;margin-top:8px;overflow:hidden"><div style="height:7px;width:{max(0,min(100,real)):.2f}%;background:linear-gradient(90deg,#269D8C,#4ED6A0);border-radius:10px"></div></div>
            <div style="border-top:1px solid rgba(145,170,205,.13);margin-top:22px;padding-top:15px;display:flex;justify-content:space-between">
              <span style="font-size:10px;color:#8295AF">Decision threshold</span>
              <b style="font:700 14px DM Mono;color:#4DE2D0">{threshold:.2f}%</b>
            </div>
            """,
            padding=21,
        )

    with right:
        details = [
            ("Case reference", case["id"]),
            ("File name", case["name"]),
            ("Analysis date", case["date"]),
            ("Processing time", f'{case["duration"]:.2f} seconds'),
            ("Detected faces", result.get("detected_faces", "—")),
            ("Total frames", result.get("total_frames", "—")),
            ("Sampled frames", result.get("sampled_frames", "—")),
            ("Processed frames", result.get("processed_frames", "—")),
            ("Aggregation", result.get("aggregation", "—")),
        ]
        panel(
            '<div style="font-size:14px;font-weight:800;color:#EAF2FF;margin-bottom:5px">Technical evidence</div>'
            '<div style="font-size:10px;color:#8295AF;margin-bottom:12px">Inference metadata returned by the prediction API</div>'
            + "".join(info_row(k, v) for k, v in details),
            padding=21,
        )

    st.write("")
    panel(
        '<div style="font-size:13px;font-weight:800;color:#EAF2FF;margin-bottom:5px">Digital evidence fingerprint</div>'
        '<div style="font-size:10px;color:#8295AF;margin-bottom:10px">SHA-256 file integrity identifier</div>'
        + info_row("Algorithm", "SHA-256")
        + info_row("Fingerprint", case["sha"]),
        padding=18,
    )

    report = {
        "case_id": case["id"],
        "filename": case["name"],
        "sha256": case["sha"],
        "analysis_date": case["date"],
        "processing_time_seconds": case["duration"],
        "prediction": case["prediction"],
        "fake_probability": fake,
        "real_probability": real,
        "threshold": threshold,
        "api_result": result,
    }
    st.write("")
    st.download_button(
        "↓  EXPORT FORENSIC REPORT (JSON)",
        data=json.dumps(report, indent=4),
        file_name=f'{case["id"]}_report.json',
        mime="application/json",
        use_container_width=True,
    )
    st.caption("AI classification is an automated estimate and must be interpreted with human review.")


# ============================================================
# 7. SIDEBAR — NAVIGATION
# ============================================================

with st.sidebar:
    st.caption(f"Signed in: {current_user.get('full_name', current_user.get('email', 'User'))}")
    st.caption(f"Role: {current_user.get('role', 'user').upper()}")
    if st.button("LOG OUT", use_container_width=True):
        auth_request("/auth/logout", token=st.session_state.auth_token)
        st.session_state.auth_token = None
        st.session_state.current_user = None
        st.session_state.active_case = None
        st.rerun()
    ui("""
    <div style="display:flex;align-items:center;gap:11px;padding:7px 3px 27px">
      <div style="width:43px;height:43px;border-radius:13px;background:linear-gradient(145deg,#4DE2D0,#397BE7);display:flex;align-items:center;justify-content:center;color:#071321;font-size:22px;box-shadow:0 0 25px rgba(77,226,208,.18)">⛨</div>
      <div>
        <div style="font:700 13px 'Space Grotesk';color:#F0F6FF;letter-spacing:.3px">DEEPFAKE SENTINEL</div>
        <div style="font:9px DM Mono;color:#7F93AF;letter-spacing:1.3px;margin-top:4px">FORENSIC INTELLIGENCE</div>
      </div>
    </div>
    <div style="font:9px DM Mono;color:#647A98;letter-spacing:1.7px;margin:0 0 11px 4px">CONTROL ROOM</div>
    """)

    for page_name, (symbol, description) in PAGES.items():
        active = st.session_state.page == page_name
        if st.button(
            f"{symbol}   {page_name}",
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if active else "secondary",
        ):
            st.session_state.page = page_name
            st.rerun()

    st.write("")
    ui(f"""
    <div style="height:1px;background:rgba(145,170,205,.13);margin:12px 0 17px"></div>
    <div style="background:#111D2D;border:1px solid rgba(145,170,205,.15);border-radius:12px;padding:13px">
      <div style="font:9px DM Mono;color:#7F93AF;letter-spacing:1.4px">API CONNECTIVITY</div>
      <div style="font-size:11px;font-weight:800;color:{'#4ED6A0' if online else '#FF7187'};margin-top:10px">● {'ONLINE' if online else 'OFFLINE'}</div>
      <div style="font:9px DM Mono;color:#70849F;margin-top:6px">FastAPI · :8000</div>
    </div>
    <div style="font:9px DM Mono;color:#5F7390;line-height:2;margin:22px 4px 0">
      DEEP LEARNING / CV<br>VIDEO FORENSICS<br>LOCAL DEPLOYMENT · V2.0
    </div>
    """)


# ============================================================
# 8. TOP STATUS BAR
# ============================================================

cases = load_cases(current_user)
page = st.session_state.page
status_color = "#4ED6A0" if online else "#FF7187"
status_label = "INFERENCE API ONLINE" if online else "BACKEND DISCONNECTED"

ui(f"""
<div style="
 display:flex;justify-content:space-between;align-items:center;gap:14px;
 background:rgba(16,27,43,.88);border:1px solid rgba(145,170,205,.15);
 border-radius:13px;padding:13px 17px;margin-bottom:23px;
 box-shadow:0 8px 24px rgba(0,0,0,.10)
">
 <div>
  <div style="font-size:12px;font-weight:800;color:#EAF2FF">SECURITY OPERATIONS CENTER</div>
  <div style="font:9px DM Mono;color:#788DA9;margin-top:4px">DEEPFAKE SENTINEL <span style="color:#435A78">/</span> AI VIDEO INTELLIGENCE</div>
 </div>
 <div style="font:9px DM Mono;color:{status_color};border:1px solid {status_color}45;background:{status_color}12;border-radius:7px;padding:8px 11px;white-space:nowrap">● {status_label}</div>
</div>
""")


# ============================================================
# 9. COMMAND CENTER
# ============================================================

if page == "Command Center":
    total = len(cases)
    fake_count = sum(c["prediction"] == "FAKE" for c in cases)
    real_count = sum(c["prediction"] == "REAL" for c in cases)
    avg_time = sum(c["duration"] for c in cases) / total if total else 0
    review_count = sum(c["low_margin"] for c in cases)

    page_header(
        "INTELLIGENCE / COMMAND CENTER",
        "Forensic Operations",
        "A unified operational view of video investigations, model activity and evidence traceability.",
    )

    ui("""
    <div style="position:relative;overflow:hidden;background:linear-gradient(112deg,#10253A 0%,#163B58 48%,#244C78 100%);border:1px solid rgba(77,226,208,.22);border-radius:18px;padding:27px 29px;margin-bottom:19px">
      <div style="position:absolute;right:8%;top:-115px;width:290px;height:290px;border:1px solid rgba(77,226,208,.18);border-radius:50%"></div>
      <div style="position:absolute;right:11%;top:-83px;width:225px;height:225px;border:1px solid rgba(133,170,255,.20);border-radius:50%"></div>
      <div style="position:absolute;right:15%;top:-48px;width:155px;height:155px;border:1px solid rgba(255,255,255,.10);border-radius:50%"></div>
      <div style="font:10px DM Mono;color:#70E8DB;letter-spacing:2px">AI-POWERED VIDEO AUTHENTICITY ANALYSIS</div>
      <div style="font:700 29px 'Space Grotesk';color:#F3F8FF;letter-spacing:-1px;line-height:1.16;margin-top:12px">See beyond the frame.<br>Investigate the signal.</div>
      <div style="font-size:11px;color:#B6CDE2;line-height:1.8;margin-top:12px;max-width:600px">A computer-vision platform for screening manipulated videos using face detection, deep learning inference and traceable investigation records.</div>
      <div style="display:flex;gap:7px;flex-wrap:wrap;margin-top:19px">
        <span style="font:9px DM Mono;color:#D8F9F5;background:rgba(77,226,208,.12);border:1px solid rgba(77,226,208,.2);padding:7px 10px;border-radius:6px">RESNET50</span>
        <span style="font:9px DM Mono;color:#D8F9F5;background:rgba(77,226,208,.12);border:1px solid rgba(77,226,208,.2);padding:7px 10px;border-radius:6px">MTCNN</span>
        <span style="font:9px DM Mono;color:#D8F9F5;background:rgba(77,226,208,.12);border:1px solid rgba(77,226,208,.2);padding:7px 10px;border-radius:6px">FACEFORENSICS++</span>
      </div>
    </div>
    """)

    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("◈", "TOTAL CASES", total, "Registered investigations", "#5D8CFF")
    with cols[1]:
        metric_card("⌁", "FLAGGED FAKE", fake_count, "Potential manipulation signal", "#FF7187")
    with cols[2]:
        metric_card("✓", "CLASSIFIED REAL", real_count, "No strong fake signal", "#4ED6A0")
    with cols[3]:
        metric_card("◷", "AVG. INFERENCE", f"{avg_time:.1f}s" if total else "—", "Per video investigation", "#F5BC63")

    st.write("")
    left, right = st.columns([1.45, 1], gap="large")

    with left:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Detection signal timeline</div><div style="font-size:10px;color:#8295AF;margin:5px 0 10px">Fake-class probability across the latest processed cases</div>', padding=17)
        if cases:
            chart_data = pd.DataFrame([
                {"Case": c["id"], "Fake probability": c["fake"], "Verdict": c["prediction"]}
                for c in reversed(cases[:12])
            ])
            fig = px.area(chart_data, x="Case", y="Fake probability", markers=True)
            fig.update_traces(
                line=dict(color="#4DE2D0", width=2.5),
                fillcolor="rgba(77,226,208,.10)",
                marker=dict(size=7, color="#4DE2D0"),
                hovertemplate="%{x}<br>Fake probability: %{y:.2f}%<extra></extra>",
            )
            layout = chart_layout(275)
            layout["yaxis"]["range"] = [0, 100]
            layout["yaxis"]["ticksuffix"] = "%"
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No investigations yet. Open Video Forensics to submit your first video.")

    with right:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Classification overview</div><div style="font-size:10px;color:#8295AF;margin:5px 0 10px">Distribution of recorded model decisions</div>', padding=17)
        if cases:
            fig = go.Figure(data=[go.Pie(
                labels=["FAKE", "REAL"],
                values=[fake_count, real_count],
                hole=.76,
                marker=dict(colors=["#FF7187", "#4ED6A0"], line=dict(color="#101827", width=4)),
                textinfo="label+percent",
                textfont=dict(size=10, color="#DCE7F7"),
                hovertemplate="%{label}: %{value}<extra></extra>",
            )])
            layout = chart_layout(275)
            layout["showlegend"] = False
            layout["annotations"] = [dict(
                text=f"<b>{total}</b><br><span style='font-size:10px'>CASES</span>",
                x=.5, y=.5, showarrow=False,
                font=dict(size=20, color="#EAF2FF"),
            )]
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Classification statistics will appear after the first analysis.")

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Recent investigations</div><div style="font-size:10px;color:#8295AF;margin:5px 0 13px">Latest entries in the evidence register</div>', padding=17)
        if cases:
            for c in cases[:6]:
                a, b = st.columns([3, 1])
                with a:
                    st.markdown(f"**{c['name']}**")
                    st.caption(f"{c['id']}  ·  {c['date']}")
                with b:
                    st.markdown(badge(c["prediction"], "danger" if c["prediction"] == "FAKE" else "success"), unsafe_allow_html=True)
                    st.caption(f"{c['fake']:.1f}% fake")
                st.markdown("<div style='height:1px;background:rgba(145,170,205,.10);margin:4px 0 9px'></div>", unsafe_allow_html=True)
        else:
            st.caption("The case register is currently empty.")

    with right:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Inference environment</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">Active pipeline configuration</div>' + "".join([
            info_row("Model", "ResNet50"),
            info_row("Face detector", "MTCNN"),
            info_row("Input size", "224 × 224"),
            info_row("Sampled frames", "5"),
            info_row("Aggregation", "Per-frame mean pooling"),
            info_row("Decision threshold", "78%"),
            info_row("API", "FastAPI"),
        ]), padding=17)

    st.write("")
    cols = st.columns(3)
    with cols[0]:
        panel('<div style="font-size:10px;color:#8295AF">API SERVICE</div><div style="font-size:16px;font-weight:800;color:' + ("#4ED6A0" if online else "#FF7187") + ';margin-top:8px">' + ("● OPERATIONAL" if online else "● OFFLINE") + '</div><div style="font-size:9px;color:#7186A1;margin-top:5px">FastAPI connectivity check</div>', padding=15)
    with cols[1]:
        panel(f'<div style="font-size:10px;color:#8295AF">MANUAL REVIEW QUEUE</div><div style="font:700 23px Space Grotesk;color:#F5BC63;margin-top:5px">{review_count}</div><div style="font-size:9px;color:#7186A1;margin-top:4px">Predictions close to threshold</div>', padding=15)
    with cols[2]:
        panel(f'<div style="font-size:10px;color:#8295AF">EVIDENCE FINGERPRINTS</div><div style="font:700 23px Space Grotesk;color:#4DE2D0;margin-top:5px">{total}</div><div style="font-size:9px;color:#7186A1;margin-top:4px">SHA-256 identifiers stored</div>', padding=15)


# ============================================================
# 10. VIDEO FORENSICS
# ============================================================

elif page == "Video Forensics":
    page_header(
        "FORENSIC LAB / VIDEO ANALYSIS",
        "Video Investigation",
        "Submit a video, run the inference pipeline and inspect the resulting evidence report.",
    )

    left, right = st.columns([1.35, .85], gap="large")
    with left:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Evidence intake</div><div style="font-size:10px;color:#8295AF;margin:5px 0 15px">Secure local submission · MP4 / AVI / MOV</div>', padding=19)
        st.markdown("**Upload video evidence**")
        upload = st.file_uploader(
            "Drop a video file here or browse your device",
            type=["mp4", "avi", "mov"],
            key="video_upload",
        )

        if upload:
            st.video(upload)
            st.caption(f"{upload.name}  ·  {upload.size / (1024 * 1024):.2f} MB")
            if st.button(
                "▶  RUN FORENSIC ANALYSIS",
                type="primary",
                use_container_width=True,
                disabled=not online,
            ):
                with st.spinner("Inference engine is processing sampled frames..."):
                    analyze_video(upload)
        else:
            ui("""
            <div style="border:1px dashed rgba(77,226,208,.2);border-radius:12px;padding:17px;margin-top:12px;background:rgba(77,226,208,.025)">
              <div style="font:10px DM Mono;color:#4DE2D0;letter-spacing:1px">SUPPORTED INPUT</div>
              <div style="font-size:10px;color:#8B9BB3;line-height:1.8;margin-top:7px">MP4, AVI and MOV video files. The uploaded file is sent to the local FastAPI service for analysis.</div>
            </div>
            """)

    with right:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Inference sequence</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">Five-stage processing pipeline</div>', padding=19)
        steps = [
            ("01", "VIDEO INGESTION", "Read uploaded video stream"),
            ("02", "FRAME SAMPLING", "Select 5 temporal frames"),
            ("03", "FACE LOCALIZATION", "MTCNN face detection"),
            ("04", "DEEP CLASSIFICATION", "ResNet50 inference"),
            ("05", "DECISION AGGREGATION", "Mean score + threshold"),
        ]
        for i, (num, title, detail) in enumerate(steps):
            ui(f"""
            <div style="display:flex;gap:11px;align-items:center;padding:12px 0;border-bottom:1px solid rgba(145,170,205,.10)">
              <div style="min-width:32px;height:32px;border-radius:9px;background:rgba(77,226,208,.09);border:1px solid rgba(77,226,208,.2);display:flex;align-items:center;justify-content:center;font:10px DM Mono;color:#4DE2D0">{num}</div>
              <div><div style="font:10px DM Mono;color:#DCE7F7;letter-spacing:.4px">{title}</div><div style="font-size:9px;color:#8295AF;margin-top:4px">{detail}</div></div>
            </div>
            """)
        st.write("")
        st.markdown(badge("API ONLINE" if online else "API OFFLINE", "success" if online else "danger"), unsafe_allow_html=True)
        st.caption("Analysis is disabled when the inference API cannot be reached.")

    if not online:
        st.error("FastAPI backend is unavailable. Start the Docker container and verify port 8000.")

    active = next((c for c in cases if c["id"] == st.session_state.active_case), None)
    if active:
        st.write("")
        section_title("Latest forensic assessment", f"Case reference: {active['id']}", "REPORT")
        show_result(active)


# ============================================================
# 11. CASE REGISTRY
# ============================================================

elif page == "Case Registry":
    page_header(
        "EVIDENCE MANAGEMENT / CASE REGISTRY",
        "Investigation Registry",
        "Search, filter, inspect and export all locally stored video investigations.",
    )
    cases = load_cases(current_user)

    if not cases:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">No evidence registered</div><div style="font-size:11px;color:#8295AF;margin-top:7px">Run a video investigation to create the first case record.</div>', padding=22)
    else:
        cols = st.columns(3)
        cols[0].metric("Total cases", len(cases))
        cols[1].metric("FAKE verdicts", sum(c["prediction"] == "FAKE" for c in cases))
        cols[2].metric("REAL verdicts", sum(c["prediction"] == "REAL" for c in cases))

        st.write("")
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Registry filters</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">Filter by classification and search case identifiers or filenames</div>', padding=17)
        c1, c2 = st.columns([1, 2])
        with c1:
            filters = st.multiselect("Classification", ["FAKE", "REAL"], default=["FAKE", "REAL"])
        with c2:
            search = st.text_input("Search", placeholder="Case ID or filename...")
        search_l = search.lower().strip()

        filtered = [
            c for c in cases
            if c["prediction"] in filters
            and (search_l in c["id"].lower() or search_l in c["name"].lower())
        ]

        dataframe = pd.DataFrame([
            {
                "Case ID": c["id"],
                "Date": c["date"],
                "Filename": c["name"],
                "Verdict": c["prediction"],
                "Fake probability (%)": round(c["fake"], 2),
                "Real probability (%)": round(c["real"], 2),
                "Processing time (s)": round(c["duration"], 2),
            }
            for c in filtered
        ])

        st.write("")
        panel(f'<div style="font-size:14px;font-weight:800;color:#EAF2FF">Evidence register</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">{len(filtered)} matching records</div>', padding=16)
        if filtered:
            st.dataframe(dataframe, use_container_width=True, hide_index=True)
            st.download_button(
                "↓  EXPORT REGISTER AS CSV",
                data=dataframe.to_csv(index=False).encode("utf-8"),
                file_name="deepfake_sentinel_cases.csv",
                mime="text/csv",
            )

            st.write("")
            section_title("Case inspection", "Select a record to open its complete forensic report")
            options = {f'{c["id"]} — {c["name"]}': c["id"] for c in filtered}
            selected_label = st.selectbox("Select investigation", list(options.keys()))
            selected_id = options[selected_label]
            selected_case = next(c for c in cases if c["id"] == selected_id)
            show_result(selected_case)
        else:
            st.info("No records match the selected filters.")

        st.write("")
        if current_user.get("role") == "admin":
            with st.expander("Administrative controls"):
                st.warning("Deleting the registry permanently removes all saved investigation records from the local SQLite database.")
                confirm = st.checkbox("I confirm that I want to permanently delete all case records.")
                if st.button("DELETE ALL CASE RECORDS", disabled=not confirm):
                    delete_all_cases(current_user)
                    st.session_state.active_case = None
                    st.success("Case registry cleared.")
                    st.rerun()

# ============================================================
# 12. MODEL INTELLIGENCE
# ============================================================

elif page == "Model Intelligence":
    page_header(
        "MODEL INTELLIGENCE / TECHNICAL SPECIFICATION",
        "AI Engine Architecture",
        "Explore the deep-learning components, inference flow, deployment stack and known limitations.",
    )

    ui("""
    <div style="background:linear-gradient(110deg,#12263A,#183B55,#243C68);border:1px solid rgba(93,140,255,.25);border-radius:17px;padding:25px;margin-bottom:18px">
      <div style="font:10px DM Mono;color:#4DE2D0;letter-spacing:2px">DEEP LEARNING ENGINE / CLASSIFICATION CORE</div>
      <div style="font:700 27px 'Space Grotesk';color:#F1F6FF;margin-top:10px">ResNet50 Video Classifier</div>
      <div style="font-size:11px;color:#B1C5DB;line-height:1.8;margin-top:8px;max-width:720px">Face-based deepfake screening through temporal frame sampling, MTCNN face localization and ResNet50 binary classification. Frame-level scores are aggregated into a video-level estimate.</div>
    </div>
    """)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Inference architecture</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">End-to-end video processing path</div>', padding=18)
        architecture = [
            ("VIDEO INPUT", "MP4 / AVI / MOV"),
            ("TEMPORAL SAMPLING", "5 uniformly sampled frames"),
            ("FACE LOCALIZATION", "MTCNN detector"),
            ("IMAGE PREPROCESSING", "RGB · 224 × 224"),
            ("DEEP CLASSIFICATION", "ResNet50 · REAL / FAKE"),
            ("SCORE AGGREGATION", "Mean probability pooling"),
            ("FINAL DECISION", "Threshold-based verdict"),
        ]
        for i, (name, detail) in enumerate(architecture):
            ui(f"""
            <div style="background:#142238;border:1px solid rgba(145,170,205,.13);border-radius:9px;text-align:center;padding:11px;margin:6px 0">
              <div style="font:9px DM Mono;color:#4DE2D0;letter-spacing:1px">{name}</div>
              <div style="font-size:11px;color:#E0EAF8;font-weight:700;margin-top:5px">{detail}</div>
            </div>
            """)
            if i < len(architecture) - 1:
                ui("<div style='text-align:center;color:#4DE2D0;font-size:13px'>↓</div>")

    with right:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Inference parameters</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">Current application configuration</div>' + "".join([
            info_row("Training dataset", "FaceForensics++ C23"),
            info_row("Classifier", "ResNet50"),
            info_row("Face detector", "MTCNN"),
            info_row("Input resolution", "224 × 224"),
            info_row("Sampled frames", "5"),
            info_row("Aggregation", "Mean pooling"),
            info_row("Decision threshold", "0.78"),
            info_row("Classes", "REAL / FAKE"),
            info_row("Inference API", "FastAPI"),
            info_row("User interface", "Streamlit"),
            info_row("Deployment", "Docker"),
        ]), padding=18)

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        panel('<div style="font-size:14px;font-weight:800;color:#EAF2FF">Technology stack</div><div style="font-size:10px;color:#8295AF;margin:5px 0 12px">Components used by the platform</div>' + "".join([
            info_row("PyTorch", "Deep learning framework"),
            info_row("ResNet50", "Binary image classifier"),
            info_row("MTCNN", "Face localization"),
            info_row("OpenCV", "Video and frame processing"),
            info_row("FastAPI", "REST inference service"),
            info_row("Streamlit", "Interactive dashboard"),
            info_row("Plotly", "Data visualization"),
            info_row("SQLite", "Case persistence"),
            info_row("Docker", "Containerized runtime"),
        ]), padding=18)
    with right:
        panel("""
        <div style="font-size:14px;font-weight:800;color:#EAF2FF">Operational limitations</div>
        <div style="font-size:10px;color:#8295AF;margin:5px 0 12px">Important interpretation constraints</div>
        <div style="font-size:11px;color:#B5C4D8;line-height:1.9">
          • The model is trained on FaceForensics++ C23 and may not generalize to every manipulation method.<br>
          • Sampling only five frames can miss short manipulated segments.<br>
          • Videos without detectable faces may not produce a reliable estimate.<br>
          • Compression, lighting, pose and image quality can affect predictions.<br>
          • A high probability is a model confidence score, not proof of forgery.<br>
          • Human review and independent evidence remain necessary.
        </div>
        """, padding=18)

    st.write("")
    panel("""
    <div style="font:10px DM Mono;color:#4DE2D0;letter-spacing:1.5px">PROJECT PROFILE</div>
    <div style="font:700 17px 'Space Grotesk';color:#EAF2FF;margin-top:8px">DeepFake Sentinel</div>
    <div style="font-size:11px;color:#9AADC5;line-height:1.8;margin-top:7px">An academic Deep Learning and Computer Vision project exploring video manipulation screening through face-based classification. The platform combines a local inference API, an interactive investigation interface and persistent case records.</div>
    """, padding=19)



# ============================================================
# 13. GEMINI CHATBOT
# ============================================================

elif page == "Gemini Chatbot":
    page_header(
        "AI ASSISTANT / GEMINI",
        "Forensic AI Assistant",
        "Ask questions about deepfake detection, the model pipeline or a recorded video assessment."
    )

    st.session_state.setdefault("chat_messages", [])

    # Select a case to provide its limited prediction metadata as context.
    case_options = {"No case context": None}
    for c in cases:
        case_options[f'{c["id"]} — {c["name"]} ({c["prediction"]})'] = c

    selected_case_label = st.selectbox(
        "Optional: discuss a recorded investigation",
        list(case_options.keys()),
        key="chat_case_context"
    )
    selected_chat_case = case_options[selected_case_label]

    if selected_chat_case:
        chat_case = selected_chat_case
        context = {
            "filename": chat_case.get("name"),
            "prediction": chat_case.get("prediction"),
            "fake_probability": chat_case.get("fake"),
            "real_probability": chat_case.get("real"),
            "threshold": chat_case.get("threshold"),
            "sampled_frames": chat_case.get("result", {}).get("sampled_frames"),
            "processed_frames": chat_case.get("result", {}).get("processed_frames"),
            "aggregation": chat_case.get("result", {}).get("aggregation"),
            "message": "Metadata from a saved video analysis. Explain it cautiously; do not claim to view the video."
        }
        st.caption(
            f"Context selected: {chat_case['id']} · "
            f"{chat_case['prediction']} · "
            f"{chat_case['fake']:.1f}% fake score"
        )
    else:
        context = {}

    chat_col1, chat_col2 = st.columns([5, 1])
    with chat_col1:
        st.caption("The assistant receives your question and, if selected, the case's prediction metadata only.")
    with chat_col2:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Pose ta question sur DeepFake Sentinel…")
    if question:
        st.session_state.chat_messages.append({
            "role": "user",
            "content": question
        })
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Gemini prépare une réponse…"):
                try:
                    chat_response = requests.post(
                        f"{API_URL}/chat",
                        json={"question": question, "context": context},
                        headers={
                            "Authorization": f"Bearer {st.session_state.auth_token}"
                        },
                        timeout=90
                    )

                    if chat_response.status_code == 200:
                        response_data = chat_response.json()
                        answer = response_data.get(
                            "answer",
                            "L'API a répondu, mais aucun texte de réponse n'a été fourni."
                        )
                    elif chat_response.status_code == 401:
                        answer = (
                            "Session expirée. Déconnecte-toi puis reconnecte-toi "
                            "à DeepFake Sentinel."
                        )
                    else:
                        answer = (
                            f"Erreur chatbot (HTTP {chat_response.status_code}). "
                            "Vérifie que l'endpoint POST /chat est disponible "
                            "dans FastAPI et que la clé Gemini est configurée."
                        )
                        st.caption(chat_response.text[:500])

                except requests.exceptions.Timeout:
                    answer = "Gemini met trop de temps à répondre. Réessaie avec une question plus courte."
                except requests.exceptions.RequestException as error:
                    answer = f"Impossible de joindre l'API FastAPI : {error}"

            st.markdown(answer)

        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": answer
        })

    st.write("")
    st.caption(
        "Limite importante : Gemini explique les métadonnées fournies, "
        "mais ne regarde pas la vidéo et ne confirme pas à lui seul son authenticité."
    )


# ============================================================
# 13. MLOPS MONITORING
# ============================================================

elif page == "MLOps Monitoring":

    page_header(
        "MLOPS / MODEL OBSERVABILITY",
        "MLOps Monitoring",
        "Monitor model predictions, confidence distributions, inference activity "
        "and experiment tracking through MLflow."
    )

    with st.spinner("Retrieving MLflow prediction data..."):
        mlflow_df, mlflow_error = load_mlflow_predictions()

    mlflow_online = check_mlflow()

    status_col1, status_col2 = st.columns(2)

    with status_col1:
        panel(
            f"""
            <div style="font-size:10px;color:#8295AF">MLFLOW TRACKING SERVER</div>
            <div style="font-size:17px;font-weight:800;color:{'#4ED6A0' if mlflow_online else '#FF7187'};margin-top:9px">
                {'● CONNECTED' if mlflow_online else '● DISCONNECTED'}
            </div>
            <div style="font-size:10px;color:#8295AF;margin-top:7px">{esc(MLFLOW_TRACKING_URI)}</div>
            """,
            padding=17
        )

    with status_col2:
        panel(
            f"""
            <div style="font-size:10px;color:#8295AF">TRACKED EXPERIMENT</div>
            <div style="font-size:15px;font-weight:800;color:#4DE2D0;margin-top:9px">
                {esc(MLFLOW_EXPERIMENT_NAME)}
            </div>
            <div style="font-size:10px;color:#8295AF;margin-top:7px">Video prediction monitoring</div>
            """,
            padding=17
        )

    st.write("")

    if mlflow_error:
        st.error("Unable to retrieve MLflow runs: " + mlflow_error)

    elif mlflow_df.empty:
        panel(
            """
            <div style="font-size:15px;font-weight:800;color:#EAF2FF">No prediction data available</div>
            <div style="font-size:11px;color:#8295AF;margin-top:8px">
                Run a video analysis through Video Forensics. Once the API records
                a prediction in MLflow, monitoring statistics will appear here.
            </div>
            """,
            padding=22
        )

    else:
        section_title(
            "Monitoring filters",
            "Select the period and classification to inspect."
        )

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            selected_predictions = st.multiselect(
                "Prediction",
                ["REAL", "FAKE"],
                default=["REAL", "FAKE"],
                key="mlops_prediction_filter"
            )

        with filter_col2:
            period = st.selectbox(
                "Time range",
                ["All time", "Last 24 hours", "Last 7 days", "Last 30 days"],
                key="mlops_period_filter"
            )

        filtered_df = mlflow_df[
            mlflow_df["prediction"].isin(selected_predictions)
        ].copy()

        now = pd.Timestamp.now()

        if period == "Last 24 hours":
            filtered_df = filtered_df[
                filtered_df["date"] >= now - pd.Timedelta(hours=24)
            ]
        elif period == "Last 7 days":
            filtered_df = filtered_df[
                filtered_df["date"] >= now - pd.Timedelta(days=7)
            ]
        elif period == "Last 30 days":
            filtered_df = filtered_df[
                filtered_df["date"] >= now - pd.Timedelta(days=30)
            ]

        total_predictions = len(filtered_df)
        fake_predictions = int((filtered_df["prediction"] == "FAKE").sum())
        real_predictions = int((filtered_df["prediction"] == "REAL").sum())

        avg_fake_probability = (
            filtered_df["fake_probability"].mean()
            if total_predictions else 0
        )

        st.write("")
        section_title(
            "Operational metrics",
            "Aggregated from actual MLflow prediction runs.",
            "LIVE TRACKING"
        )

        k1, k2, k3, k4 = st.columns(4)

        with k1:
            metric_card("◈", "TOTAL PREDICTIONS", total_predictions,
                        "Tracked MLflow runs", "#5D8CFF")
        with k2:
            metric_card("⌁", "FAKE PREDICTIONS", fake_predictions,
                        "Model classifications", "#FF7187")
        with k3:
            metric_card("✓", "REAL PREDICTIONS", real_predictions,
                        "Model classifications", "#4ED6A0")
        with k4:
            metric_card("◉", "AVG. FAKE SCORE",
                        f"{avg_fake_probability:.2f}%",
                        "Average fake probability", "#A78BFA")

        st.write("")
        section_title(
            "Prediction analytics",
            "Classification distribution and confidence monitoring."
        )

        chart_col1, chart_col2 = st.columns(2, gap="large")

        with chart_col1:
            panel(
                '<div style="font-size:14px;font-weight:800;color:#EAF2FF">Classification distribution</div>'
                '<div style="font-size:10px;color:#8295AF;margin-top:5px">REAL versus FAKE predictions</div>',
                padding=17
            )

            fig = go.Figure(data=[go.Pie(
                labels=["FAKE", "REAL"],
                values=[fake_predictions, real_predictions],
                hole=0.72,
                marker=dict(
                    colors=["#FF7187", "#4ED6A0"],
                    line=dict(color="#101827", width=4)
                ),
                textinfo="label+percent",
                textfont=dict(color="#EAF2FF", size=11),
                hovertemplate="%{label}: %{value}<extra></extra>"
            )])

            layout = chart_layout(300)
            layout["showlegend"] = False
            layout["annotations"] = [dict(
                text=f"<b>{total_predictions}</b><br><span style='font-size:10px'>PREDICTIONS</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=19, color="#EAF2FF")
            )]
            fig.update_layout(**layout)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        with chart_col2:
            panel(
                '<div style="font-size:14px;font-weight:800;color:#EAF2FF">Confidence distribution</div>'
                '<div style="font-size:10px;color:#8295AF;margin-top:5px">Distribution of fake-class probabilities</div>',
                padding=17
            )

            fig = px.histogram(
                filtered_df,
                x="fake_probability",
                nbins=15,
                color_discrete_sequence=["#5D8CFF"],
                labels={
                    "fake_probability": "Fake probability (%)",
                    "count": "Predictions"
                }
            )
            fig.update_layout(**chart_layout(300), bargap=0.08)
            fig.update_traces(
                marker_line_width=0,
                hovertemplate="Fake probability: %{x:.1f}%<br>Predictions: %{y}<extra></extra>"
            )
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        st.write("")
        section_title(
            "Prediction activity",
            "Evolution of model inference activity over time."
        )

        timeline = filtered_df.dropna(subset=["date"]).copy()

        if not timeline.empty:
            timeline["date_label"] = timeline["date"].dt.floor("h")
            timeline_data = (
                timeline.groupby(["date_label", "prediction"])
                .size()
                .reset_index(name="predictions")
            )

            fig = px.line(
                timeline_data,
                x="date_label",
                y="predictions",
                color="prediction",
                markers=True,
                color_discrete_map={
                    "FAKE": "#FF7187",
                    "REAL": "#4ED6A0"
                },
                labels={
                    "date_label": "Time",
                    "predictions": "Number of predictions",
                    "prediction": "Classification"
                }
            )
            fig.update_traces(line=dict(width=2.5), marker=dict(size=7))
            fig.update_layout(**chart_layout(310))
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})
        else:
            st.info("No timeline data available.")

        st.write("")
        section_title(
            "Model confidence monitoring",
            "Monitoring the evolution of prediction scores."
        )

        confidence_col1, confidence_col2 = st.columns(2)

        with confidence_col1:
            panel(
                '<div style="font-size:13px;font-weight:800;color:#EAF2FF">Fake probability over time</div>'
                '<div style="font-size:10px;color:#8295AF;margin-top:5px">Each point represents one tracked prediction.</div>',
                padding=17
            )

            confidence_df = filtered_df.dropna(
                subset=["date", "fake_probability"]
            ).sort_values("date")

            fig = px.scatter(
                confidence_df,
                x="date",
                y="fake_probability",
                color="prediction",
                hover_data=["filename", "run_id"],
                color_discrete_map={
                    "FAKE": "#FF7187",
                    "REAL": "#4ED6A0"
                },
                labels={
                    "date": "Prediction date",
                    "fake_probability": "Fake probability (%)"
                }
            )
            fig.update_layout(**chart_layout(290))
            fig.update_yaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        with confidence_col2:
            panel(
                '<div style="font-size:13px;font-weight:800;color:#EAF2FF">Inference workload</div>'
                '<div style="font-size:10px;color:#8295AF;margin-top:5px">Number of processed frames per prediction.</div>',
                padding=17
            )

            workload_df = filtered_df.copy()
            workload_df["processed_frames"] = pd.to_numeric(
                workload_df["processed_frames"], errors="coerce"
            )
            fig = px.bar(
                workload_df.head(20).sort_values("date"),
                x="filename",
                y="processed_frames",
                color="prediction",
                color_discrete_map={
                    "FAKE": "#FF7187",
                    "REAL": "#4ED6A0"
                },
                labels={
                    "filename": "Video",
                    "processed_frames": "Processed frames"
                }
            )
            fig.update_layout(**chart_layout(290))
            fig.update_xaxes(tickangle=-35, showticklabels=False)
            st.plotly_chart(fig, use_container_width=True,
                            config={"displayModeBar": False})

        # This is an exploratory score comparison, not a formal drift detector.
        st.write("")
        section_title(
            "Score distribution shift",
            "Exploratory comparison of recent and earlier prediction scores."
        )

        if len(filtered_df) >= 4:
            chronological = filtered_df.sort_values("date")
            midpoint = len(chronological) // 2
            earlier = chronological.iloc[:midpoint]
            recent = chronological.iloc[midpoint:]

            earlier_mean = earlier["fake_probability"].mean()
            recent_mean = recent["fake_probability"].mean()
            score_shift = recent_mean - earlier_mean

            shift_col1, shift_col2, shift_col3 = st.columns(3)
            shift_col1.metric("Earlier average fake score",
                              f"{earlier_mean:.2f}%")
            shift_col2.metric("Recent average fake score",
                              f"{recent_mean:.2f}%")
            shift_col3.metric("Score difference",
                              f"{score_shift:+.2f} percentage points")

            if abs(score_shift) >= 15:
                st.warning(
                    "A notable change in prediction-score distribution was observed. "
                    "Investigate changes in video content, compression or input quality."
                )
            else:
                st.success(
                    "No major score shift was observed in this exploratory comparison."
                )

            st.caption(
                "This is a score-distribution comparison, not a formal data-drift test. "
                "A validated drift detector requires a reference dataset and input-feature statistics."
            )
        else:
            st.info(
                "At least four predictions are needed for an exploratory comparison "
                "of earlier and recent scores."
            )

        st.write("")
        section_title(
            "MLflow prediction registry",
            "Real inference runs recorded by the FastAPI backend.",
            "EXPERIMENT TRACKING"
        )

        if not filtered_df.empty:
            display_df = filtered_df[
                [
                    "date", "filename", "prediction",
                    "fake_probability", "real_probability",
                    "processed_frames", "threshold", "status", "run_id"
                ]
            ].copy()

            display_df.columns = [
                "Date", "Video", "Prediction", "Fake (%)", "Real (%)",
                "Processed frames", "Threshold (%)", "Run status", "MLflow Run ID"
            ]

            display_df["Fake (%)"] = display_df["Fake (%)"].round(2)
            display_df["Real (%)"] = display_df["Real (%)"].round(2)

            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.download_button(
                "↓ EXPORT MLOPS DATA AS CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name="deepfake_sentinel_mlops.csv",
                mime="text/csv"
            )
        else:
            st.info("No runs match the selected filters.")

        st.write("")
        panel(
            """
            <div style="font:10px DM Mono;color:#4DE2D0;letter-spacing:1.5px">
                MLOPS OBSERVABILITY SUMMARY
            </div>
            <div style="font-size:13px;font-weight:800;color:#EAF2FF;margin-top:10px">
                Model prediction tracking
            </div>
            <div style="font-size:10px;color:#9AADC5;line-height:1.9;margin-top:9px">
                • Prediction runs are retrieved from the MLflow experiment.<br>
                • REAL and FAKE classifications are monitored.<br>
                • Fake and real probability scores are analyzed.<br>
                • Inference workload is monitored through processed-frame metrics.<br>
                • Historical prediction runs are available for inspection.<br>
                • Score changes are exploratory indicators, not proof of data drift.
            </div>
            """,
            padding=19
        )


# ============================================================
# 14. FOOTER
# ============================================================

st.write("")
ui("""
<div style="border-top:1px solid rgba(145,170,205,.13);padding-top:16px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">
  <div style="font:9px DM Mono;color:#7388A4;letter-spacing:1px">DEEPFAKE SENTINEL <span style="color:#4DE2D0">/</span> FORENSIC INTELLIGENCE</div>
  <div style="font:9px DM Mono;color:#586E8B">DEEP LEARNING · COMPUTER VISION · VIDEO FORENSICS</div>
</div>
""")
