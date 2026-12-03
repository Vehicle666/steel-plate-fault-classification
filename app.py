from __future__ import annotations

import html
import io

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    LABEL_COLS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ROOT,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data import load_dataset, split_dataset
from src.models import build_models


INCOMING_DIR = ROOT / "data" / "incoming"
LABEL_COLUMN_NAMES = {
    "nhan_thuc_te",
    "nhãn_thực_tế",
    "nhan",
    "label",
    "true_label",
    "actual",
    "target",
    "class",
}

CLASS_PALETTE = ["#007a99", "#c45112", "#16834b", "#7046a8", "#a46b00", "#b8325c", "#247b83"]

st.set_page_config(page_title="REAL STEEL // Fault Intelligence", page_icon="⚙️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&display=swap');

    :root {
        color-scheme: light;
        --bg: #f5f8fb;
        --panel: #ffffff;
        --panel-2: #edf3f7;
        --line: #d5e0e8;
        --cyan: #006b85;
        --cyan-dim: #177f96;
        --orange: #c45112;
        --green: #087a4d;
        --red: #c62846;
        --text: #1c2b36;
        --muted: #5d6e7c;
    }

    /* ===== Global canvas ===== */
    .stApp {
        font-family: 'Rajdhani', 'Segoe UI', sans-serif;
        color: var(--text);
        background-color: var(--bg);
        background-image:
            linear-gradient(rgba(0, 107, 133, 0.025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 107, 133, 0.025) 1px, transparent 1px),
            radial-gradient(ellipse 80% 50% at 50% -10%, rgba(0, 107, 133, 0.07), transparent 70%),
            radial-gradient(ellipse 60% 40% at 100% 100%, rgba(196, 81, 18, 0.035), transparent 70%);
        background-size: 46px 46px, 46px 46px, 100% 100%, 100% 100%;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.92) !important;
        backdrop-filter: blur(14px);
        border-bottom: 1px solid var(--line);
    }
    .block-container { max-width: 1240px; padding-top: 1.6rem; padding-bottom: 4rem; }
    h1, h2, h3 { font-family: 'Rajdhani', sans-serif; font-weight: 700; color: var(--text); }
    h2 {
        font-size: 1.28rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: var(--cyan);
        border-left: 3px solid var(--orange);
        padding-left: 12px;
        margin-top: 1.4rem;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.78rem;
        color: var(--muted) !important;
    }
    [data-testid="stDivider"] hr { border-color: var(--line) !important; }
    p, li { color: var(--text); }

    /* ===== Hero ===== */
    .hero {
        position: relative;
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: linear-gradient(120deg, rgba(0, 229, 255, 0.07), rgba(255, 107, 26, 0.035)), var(--panel);
        padding: 2rem 2.2rem 1.8rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 32px rgba(24, 49, 63, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.8);
        animation: heroIn 0.7s ease-out both;
    }
    .hero::after {
        content: "";
        position: absolute;
        left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, var(--cyan), transparent);
        opacity: 0.45;
        animation: scan 5s linear infinite;
        pointer-events: none;
    }
    .hero-corner { position: absolute; width: 20px; height: 20px; border-color: var(--cyan); opacity: 0.65; }
    .hero-corner.tl { top: 9px; left: 9px; border-top: 2px solid; border-left: 2px solid; }
    .hero-corner.tr { top: 9px; right: 9px; border-top: 2px solid; border-right: 2px solid; }
    .hero-corner.bl { bottom: 9px; left: 9px; border-bottom: 2px solid; border-left: 2px solid; }
    .hero-corner.br { bottom: 9px; right: 9px; border-bottom: 2px solid; border-right: 2px solid; }
    .hero-badge {
        display: inline-flex; align-items: center;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.72rem; letter-spacing: 2px;
        color: var(--cyan); border: 1px solid rgba(0, 229, 255, 0.32);
        background: rgba(0, 229, 255, 0.06);
        border-radius: 2px; padding: 5px 11px;
    }
    .hero-title {
        font-family: 'Orbitron', sans-serif;
        font-weight: 900;
        font-size: clamp(2.4rem, 6vw, 4.1rem);
        letter-spacing: 5px;
        line-height: 1.05;
        margin: 0.55rem 0 0.3rem;
        color: #18313f;
        text-shadow: 0 0 18px rgba(0, 107, 133, 0.16), 0 0 46px rgba(0, 107, 133, 0.08);
    }
    .hero-title span { color: var(--orange); text-shadow: 0 0 20px rgba(255, 107, 26, 0.6); }
    .hero-sub {
        font-family: 'Share Tech Mono', monospace;
        color: var(--muted); letter-spacing: 1.6px; font-size: 0.88rem;
    }
    .hero-sub b { color: var(--orange); }
    .hero-line {
        height: 1px;
        background: linear-gradient(90deg, var(--cyan), rgba(255, 107, 26, 0.55), transparent);
        margin: 1.1rem 0;
    }
    .hero-tags { display: flex; gap: 0.6rem; flex-wrap: wrap; }
    .hero-tag {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.72rem; color: var(--muted);
        background: rgba(24, 49, 63, 0.025);
        border: 1px solid var(--line);
        border-radius: 2px; padding: 6px 10px;
    }
    .hero-tag b { color: var(--green); font-weight: 400; }

    .dot {
        display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        background: var(--green); box-shadow: 0 0 10px var(--green);
        animation: pulse 1.6s infinite; margin-right: 8px;
    }

    /* ===== Metrics ===== */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, var(--panel-2), var(--panel));
        border: 1px solid var(--line);
        border-top: 2px solid var(--cyan);
        border-radius: 6px;
        padding: 14px 16px;
        box-shadow: 0 5px 16px rgba(24, 49, 63, 0.07);
        transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-top-color: var(--orange);
        box-shadow: 0 12px 30px rgba(0, 229, 255, 0.13);
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.7rem !important; letter-spacing: 1.6px;
        text-transform: uppercase; color: var(--muted) !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif !important;
        font-size: 1.45rem !important; color: #18313f !important;
        text-shadow: 0 0 14px rgba(0, 107, 133, 0.12);
    }

    /* ===== Tabs ===== */
    [data-testid="stTabs"] [role="tablist"] { gap: 8px; border-bottom: 1px solid var(--line); }
    [data-testid="stTabs"] [role="tab"] {
        font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 1rem;
        letter-spacing: 0.6px; color: var(--muted) !important;
        padding: 10px 18px !important;
        border: 1px solid transparent !important;
        border-radius: 4px 4px 0 0 !important;
        background: transparent !important;
        transition: all 0.2s;
    }
    [data-testid="stTabs"] [role="tab"]:hover { color: var(--cyan) !important; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: var(--cyan) !important;
        border-color: var(--line) !important; border-bottom-color: transparent !important;
        background: linear-gradient(180deg, rgba(0, 229, 255, 0.11), transparent) !important;
        box-shadow: inset 0 2px 0 var(--cyan);
    }

    /* ===== Controls ===== */
    [data-testid="stFileUploader"] section {
        background: rgba(0, 229, 255, 0.03) !important;
        border: 1px dashed rgba(0, 229, 255, 0.38) !important;
        border-radius: 6px !important;
        transition: all 0.2s;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--cyan) !important;
        background: rgba(0, 229, 255, 0.07) !important;
    }
    .stButton > button, [data-testid="stDownloadButton"] > button {
        font-family: 'Rajdhani', sans-serif; font-weight: 700; letter-spacing: 0.6px;
        border: 1px solid var(--cyan) !important;
        color: var(--cyan) !important;
        background: rgba(0, 229, 255, 0.06) !important;
        border-radius: 4px !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {
        background: var(--cyan) !important;
        color: #ffffff !important;
        box-shadow: 0 0 16px rgba(0, 107, 133, 0.2) !important;
    }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
    [data-testid="stExpander"] {
        border: 1px solid var(--line) !important;
        border-radius: 6px !important;
        background: var(--panel) !important;
    }
    [data-testid="stExpander"] summary {
        font-family: 'Rajdhani', sans-serif; font-weight: 700;
        color: var(--cyan) !important;
    }
    [data-testid="stAlert"] {
        border: 1px solid var(--line) !important;
        border-radius: 5px !important;
        font-family: 'Rajdhani', sans-serif;
    }
    [data-testid="stSelectbox"] > div > div { border-color: var(--line) !important; }

    /* ===== Result banners ===== */
    .result-good, .result-bad {
        padding: 0.9rem 1.2rem;
        border-radius: 5px;
        font-size: 1.08rem;
        font-weight: 700;
        font-family: 'Rajdhani', sans-serif;
        letter-spacing: 0.4px;
    }
    .result-good {
        background: rgba(0, 255, 156, 0.09);
        border: 1px solid rgba(0, 255, 156, 0.45);
        border-left: 4px solid var(--green);
        color: var(--green);
        box-shadow: 0 0 24px rgba(0, 255, 156, 0.10);
    }
    .result-bad {
        background: rgba(255, 107, 26, 0.09);
        border: 1px solid rgba(255, 107, 26, 0.45);
        border-left: 4px solid var(--orange);
        color: var(--orange);
        box-shadow: 0 0 24px rgba(255, 107, 26, 0.10);
    }

    /* ===== Confidence meter ===== */
    .conf-wrap { margin: 0.7rem 0 0.4rem; }
    .conf-head {
        display: flex; justify-content: space-between;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.72rem; letter-spacing: 1.2px;
        color: var(--muted); margin-bottom: 7px;
    }
    .conf-head span:last-child {
        color: #18313f; font-family: 'Orbitron', sans-serif; font-size: 1rem;
    }
    .conf-track {
        height: 11px; background: rgba(24, 49, 63, 0.08);
        border: 1px solid var(--line); border-radius: 2px; overflow: hidden;
    }
    .conf-fill { height: 100%; border-radius: 2px; transition: width 0.9s ease-out; }

    /* ===== Probability bars ===== */
    .prob-panel { display: flex; flex-direction: column; gap: 10px; margin-top: 0.6rem; }
    .prob-row {
        display: grid; grid-template-columns: 112px 1fr 56px;
        align-items: center; gap: 10px;
    }
    .prob-label { font-family: 'Share Tech Mono', monospace; font-size: 0.76rem; color: var(--text); }
    .prob-track {
        height: 9px; background: rgba(24, 49, 63, 0.08);
        border: 1px solid var(--line); border-radius: 2px; overflow: hidden;
    }
    .prob-fill {
        height: 100%; border-radius: 2px;
        background: linear-gradient(90deg, var(--cyan-dim), var(--cyan));
        box-shadow: 0 0 12px rgba(0, 229, 255, 0.45);
        transition: width 0.9s ease-out;
    }
    .prob-val {
        font-family: 'Share Tech Mono', monospace; font-size: 0.76rem;
        color: var(--cyan); text-align: right;
    }
    .prob-row.top .prob-label { color: #18313f; font-weight: 700; }
    .prob-row.top .prob-fill {
        background: linear-gradient(90deg, #a34a00, var(--orange));
        box-shadow: 0 0 14px rgba(255, 107, 26, 0.65);
    }
    .prob-row.top .prob-val { color: var(--orange); }

    /* ===== Sidebar ===== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff, #f3f7fa) !important;
        border-right: 1px solid var(--line);
    }
    .side-logo {
        font-family: 'Orbitron', sans-serif; font-weight: 900;
        font-size: 1.12rem; color: #18313f; letter-spacing: 1px;
    }
    .side-logo span {
        display: block; font-family: 'Share Tech Mono', monospace;
        font-size: 0.58rem; color: var(--cyan); letter-spacing: 2px; margin-top: 2px;
    }
    .side-status {
        font-family: 'Share Tech Mono', monospace; font-size: 0.72rem;
        color: var(--green); letter-spacing: 1.6px; margin-top: 1rem;
    }
    .side-label {
        font-family: 'Share Tech Mono', monospace; font-size: 0.62rem;
        color: var(--muted); letter-spacing: 2px; margin: 1rem 0 2px;
    }
    .side-value { font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 1.05rem; color: var(--cyan); }
    .class-row {
        font-family: 'Share Tech Mono', monospace; font-size: 0.74rem;
        color: var(--text); display: flex; align-items: center; gap: 9px; padding: 2px 0;
    }
    .class-dot { width: 7px; height: 7px; border-radius: 2px; display: inline-block; }

    /* ===== Footer ===== */
    .footer {
        margin-top: 2.5rem; padding-top: 1rem;
        border-top: 1px solid var(--line);
        display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.68rem; letter-spacing: 1.4px; color: var(--muted);
    }
    .footer b { color: var(--cyan); font-weight: 400; }

    /* ===== Animations ===== */
    @keyframes pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 10px var(--green); }
        50% { opacity: 0.4; box-shadow: 0 0 2px var(--green); }
    }
    @keyframes heroIn {
        from { opacity: 0; transform: translateY(16px); }
        to { opacity: 1; transform: none; }
    }
    @keyframes scan {
        0% { top: -8%; }
        100% { top: 108%; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_artifact():
    return joblib.load(MODELS_DIR / "best_model.joblib")


@st.cache_data
def load_test_data(test_size: float, validation_size: float, random_state: int):
    dataset = load_dataset()
    _, _, X_test, _, _, y_test = split_dataset(
        dataset,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_state,
    )
    return dataset.feature_names, X_test, y_test


@st.cache_data
def load_validation_scores() -> pd.DataFrame:
    results_path = REPORTS_DIR / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(f"Không tìm thấy bảng kết quả mô hình: {results_path}")
    results = pd.read_csv(results_path)
    required_columns = {"model", "validation_f1_macro"}
    if not required_columns.issubset(results.columns):
        raise ValueError(
            "reports/results.csv cần có cột model và validation_f1_macro."
        )
    return results[["model", "validation_f1_macro"]].dropna(
        subset=["validation_f1_macro"]
    )


@st.cache_resource
def load_candidate_model(
    model_name: str, test_size: float, validation_size: float, random_state: int
):
    dataset = load_dataset()
    X_train, X_validation, _, y_train, y_validation, _ = split_dataset(
        dataset,
        test_size=test_size,
        validation_size=validation_size,
        random_state=random_state,
    )
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", build_models(random_state)[model_name]),
        ]
    )
    pipeline.fit(
        pd.concat([X_train, X_validation]),
        pd.concat([y_train, y_validation]),
    )
    return pipeline


def read_csv_bytes(raw: bytes, header: int | None) -> pd.DataFrame:
    """Đọc CSV với dấu phân tách tự động (phẩy, chấm phẩy hoặc tab)."""
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", header=header)


def parse_uploaded_file(raw: bytes, feature_names: list[str]) -> tuple[pd.DataFrame, pd.Series | None]:
    """Chuẩn hoá file người dùng tải lên thành X (27 đặc trưng) và nhãn thật (nếu có).

    Hỗ trợ:
    - CSV có header, đủ 27 cột đặc trưng (thứ tự bất kỳ).
    - CSV có thêm cột nhãn thật như Nhan_thuc_te, label, actual...
    - CSV không header với 27, 28 hoặc 34 cột.
    - File gốc 34 cột (27 đặc trưng + 7 cột one-hot) của bộ UCI.
    """
    attempts: list[pd.DataFrame] = []
    for header in (0, None):
        try:
            attempts.append(read_csv_bytes(raw, header=header))
        except Exception:
            continue

    for frame in attempts:
        frame = frame.copy()
        frame.columns = [str(column).strip().lstrip("\ufeff") for column in frame.columns]
        if set(feature_names).issubset(frame.columns):
            return extract_features(frame, feature_names)

    for frame in attempts:
        frame = frame.copy()
        if frame.shape[1] == 34:
            frame.columns = feature_names + LABEL_COLS
            return extract_features(frame, feature_names)
        if frame.shape[1] == 28:
            frame.columns = feature_names + ["Nhan_thuc_te"]
            return extract_features(frame, feature_names)
        if frame.shape[1] == 27:
            frame.columns = feature_names
            return extract_features(frame, feature_names)

    raise ValueError(
        "Không tìm thấy đủ 27 cột đặc trưng. "
        f"Các cột hiện có: {', '.join(map(str, attempts[0].columns)) if attempts else 'không đọc được'}"
    )


def extract_features(frame: pd.DataFrame, feature_names: list[str]) -> tuple[pd.DataFrame, pd.Series | None]:
    """Tách 27 đặc trưng và nhãn thật tuỳ chọn khỏi DataFrame."""
    frame = frame.copy()
    frame.columns = [str(column).strip().lstrip("\ufeff") for column in frame.columns]

    actual: pd.Series | None = None

    if all(column in frame.columns for column in LABEL_COLS):
        one_hot = frame[LABEL_COLS].apply(pd.to_numeric, errors="coerce")
        if (one_hot.sum(axis=1) == 1).all():
            actual = one_hot.idxmax(axis=1).rename("Nhãn thực tế")

    if actual is None:
        label_column = next(
            (
                column
                for column in frame.columns
                if column.strip().lower().replace(" ", "_") in LABEL_COLUMN_NAMES
            ),
            None,
        )
        if label_column is not None:
            actual = frame[label_column].astype(str).str.strip().rename("Nhãn thực tế")

    missing = [column for column in feature_names if column not in frame.columns]
    if missing:
        raise ValueError("Thiếu các cột đặc trưng: " + ", ".join(missing))

    X = frame[feature_names].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad_rows = X.isna().any(axis=1).to_numpy().nonzero()[0] + 1
        raise ValueError(
            "Có giá trị thiếu hoặc không phải số ở các dòng: "
            + ", ".join(map(str, bad_rows[:10]))
        )
    if len(X) == 0:
        raise ValueError("File không có dòng dữ liệu nào.")

    if actual is not None:
        actual = actual.reset_index(drop=True)
    return X.reset_index(drop=True), actual


def predict_rows(model, X: pd.DataFrame):
    """Trả về nhãn dự đoán và xác suất (nếu mô hình hỗ trợ)."""
    predictions = model.predict(X)
    probabilities = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(X)
        except Exception:
            probabilities = None
    return predictions, probabilities


def confidence_bar(value: float) -> str:
    """Đồng hồ độ tin cậy dạng HUD."""
    pct = max(0.0, min(1.0, float(value))) * 100
    color = "#00ff9c" if pct >= 80 else ("#00e5ff" if pct >= 50 else "#ff6b1a")
    return (
        '<div class="conf-wrap">'
        '<div class="conf-head"><span>MODEL CONFIDENCE</span>'
        f"<span>{pct:.1f}%</span></div>"
        '<div class="conf-track">'
        f'<div class="conf-fill" style="width:{pct:.1f}%;background:{color};box-shadow:0 0 14px {color};"></div>'
        "</div></div>"
    )


def probability_bars(series: pd.Series) -> str:
    """Thanh xác suất theo lớp, lớp cao nhất được nhấn mạnh."""
    rows = []
    for index, (label, value) in enumerate(series.items()):
        pct = float(value) * 100
        top = " top" if index == 0 else ""
        rows.append(
            f'<div class="prob-row{top}">'
            f'<div class="prob-label">{html.escape(str(label))}</div>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{pct:.2f}%"></div></div>'
            f'<div class="prob-val">{pct:.1f}%</div>'
            "</div>"
        )
    return '<div class="prob-panel">' + "".join(rows) + "</div>"


# ===== HERO =====
st.markdown(
    """
    <div class="hero">
        <div class="hero-corner tl"></div><div class="hero-corner tr"></div>
        <div class="hero-corner bl"></div><div class="hero-corner br"></div>
        <div class="hero-badge"><span class="dot"></span>FACTORY AI · QUALITY CONTROL TERMINAL</div>
        <div class="hero-title">REAL<span>STEEL</span></div>
        <div class="hero-sub">SURFACE FAULT CLASSIFICATION SYSTEM <b>//</b> 27 FEATURES · 07 CLASSES · ONE-VS-REST</div>
        <div class="hero-line"></div>
        <div class="hero-tags">
            <div class="hero-tag">ENGINE <b>CLASSICAL ML PIPELINE</b></div>
            <div class="hero-tag">STATUS <b>OPERATIONAL</b></div>
            <div class="hero-tag">MODE <b>INFERENCE + EVALUATION</b></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

artifact_path = MODELS_DIR / "best_model.joblib"
if not artifact_path.exists():
    st.error("Chưa có model. Hãy chạy `python -m src.train` trước.")
    st.stop()

artifact = load_model_artifact()
split_config = artifact.get("split_config")
expected_split = {
    "test_size": TEST_SIZE,
    "validation_size": VALIDATION_SIZE,
    "random_state": RANDOM_STATE,
}
if split_config != expected_split:
    st.error("Model chưa được train với split 70/15/15 hiện tại. Hãy chạy lại `python -m src.train`.")
    st.stop()

feature_names, X_test, y_test = load_test_data(**split_config)
if artifact.get("features") != feature_names:
    st.error("Danh sách đặc trưng trong model không khớp với dataset.")
    st.stop()

best_model = artifact["model"]
best_model_name = str(artifact.get("model_name", "Model"))
model_options = list(build_models(split_config["random_state"]))
validation_results = load_validation_scores()
validation_scores = dict(
    zip(
        validation_results["model"].astype(str),
        validation_results["validation_f1_macro"].astype(float),
    )
)
if not validation_scores:
    st.error("Chưa có điểm validation để xếp hạng các mô hình.")
    st.stop()
top_models = validation_results.sort_values(
    "validation_f1_macro", ascending=False
).head(3).reset_index(drop=True)
top_validation_model = str(top_models.loc[0, "model"])
top_validation_score = float(top_models.loc[0, "validation_f1_macro"])
selected_model_name = st.selectbox(
    "Chọn mô hình dự đoán",
    model_options,
    index=model_options.index(best_model_name) if best_model_name in model_options else 0,
    format_func=lambda name: (
        f"{name} · Validation Macro-F1: {validation_scores[name]:.4f}"
        if name in validation_scores
        else name
    ),
    help="Các mô hình khác sẽ được huấn luyện trên train + validation khi chọn.",
)
st.subheader("Top 3 mô hình tốt nhất")
top_model_columns = st.columns(3)
for rank, row in top_models.iterrows():
    top_model_columns[rank].metric(
        f"#{rank + 1} {row['model']}",
        f"{row['validation_f1_macro']:.4f}",
    )
    top_model_columns[rank].caption("Validation Macro-F1")
st.success(
    f"Model tốt nhất hiện tại: **{top_validation_model}** "
    f"— Validation Macro-F1: **{top_validation_score:.4f}**"
)
with st.expander("Xem điểm Validation của các mô hình"):
    leaderboard = validation_results.sort_values("validation_f1_macro", ascending=False).reset_index(drop=True)
    leaderboard.insert(0, "Hạng", range(1, len(leaderboard) + 1))
    leaderboard = leaderboard.rename(
        columns={
            "model": "Mô hình",
            "validation_f1_macro": "Validation Macro-F1",
        }
    )
    leaderboard["Validation Macro-F1"] = leaderboard["Validation Macro-F1"].map(
        lambda score: f"{score:.4f}"
    )
    st.dataframe(leaderboard, width="stretch", hide_index=True)
model = (
    best_model
    if selected_model_name == best_model_name
    else load_candidate_model(selected_model_name, **split_config)
)
labels = artifact.get("labels", sorted(y_test.unique()))
test_predictions = best_model.predict(X_test)
test_macro_f1 = f1_score(y_test, test_predictions, average="macro", zero_division=0)
model_name = selected_model_name

left_metric, middle_metric, right_metric = st.columns(3)
left_metric.metric("Mô hình", model_name)
middle_metric.metric("Mẫu test", f"{len(X_test):,}")
right_metric.metric("Best-model Test Macro-F1", f"{test_macro_f1:.3f}")

# ===== SIDEBAR =====
with st.sidebar:
    st.markdown(
        '<div class="side-logo">◈ REAL STEEL<span>FAULT INTELLIGENCE</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-status"><span class="dot"></span>SYSTEM ONLINE</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="side-label">ACTIVE MODEL</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="side-value">{html.escape(model_name)}</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">BEST-MODEL TEST MACRO-F1</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="side-value">{test_macro_f1:.4f}</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-label">DATASET</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-value">1.941 samples · 27 dims</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown('<div class="side-label">FAULT CLASSES</div>', unsafe_allow_html=True)
    for index, label in enumerate(labels):
        color = CLASS_PALETTE[index % len(CLASS_PALETTE)]
        st.markdown(
            f'<div class="class-row"><span class="class-dot" '
            f'style="background:{color};box-shadow:0 0 8px {color};"></span>'
            f"{html.escape(str(label))}</div>",
            unsafe_allow_html=True,
        )
    st.divider()
    st.caption("STRATEGY: ONE-VS-REST · SPLIT 70/15/15")

st.divider()

predict_tab, test_tab = st.tabs(["▶ Dự đoán dữ liệu mới", "◉ Đánh giá trên tập test"])

with predict_tab:
    st.subheader("Dự đoán từ file dữ liệu bên ngoài")
    st.write(
        "Chọn một file CSV bất kỳ (ví dụ file bạn vừa lấy từ nơi khác). "
        "Model sẽ đọc 27 đặc trưng, dự đoán loại lỗi và hiển thị độ tin cậy."
    )

    uploaded_file = st.file_uploader(
        "Chọn file dữ liệu",
        type=["csv", "txt"],
        accept_multiple_files=False,
        help=(
            "Bấm Browse files, mở thư mục data/incoming và chọn một file CSV mẫu. "
            "File cần có 27 cột đặc trưng; cột nhãn thật là tuỳ chọn."
        ),
    )
    st.caption(f"Thư mục dữ liệu mẫu: `{INCOMING_DIR}`")

    with st.expander("Định dạng file và file mẫu"):
        st.markdown(
            """
            - File CSV có header, phân tách bằng dấu phẩy, chấm phẩy hoặc tab.
            - Cần đủ **27 cột đặc trưng** (`X_Minimum`, `X_Maximum`, ..., `SigmoidOfAreas`).
            - Có thể thêm cột nhãn thật tên `Nhan_thuc_te` (tuỳ chọn) để đối chiếu kết quả.
            - File không header cũng được hỗ trợ nếu có đúng 27, 28 hoặc 34 cột.
            - Các file mẫu nằm trong `data/incoming/`.
            """
        )
        template = pd.DataFrame(columns=feature_names)
        st.download_button(
            "Tải file CSV mẫu (chỉ có header)",
            template.to_csv(index=False).encode("utf-8-sig"),
            "mau_du_lieu.csv",
            "text/csv",
        )

    if uploaded_file is not None:
        try:
            X_new, actual = parse_uploaded_file(uploaded_file.getvalue(), feature_names)
            predictions, probabilities = predict_rows(model, X_new)
        except ValueError as error:
            st.error(f"Không đọc được file: {error}")
        else:
            model_classes = list(getattr(model, "classes_", labels))
            result = pd.DataFrame({"Dự đoán": predictions})
            if probabilities is not None:
                result["Độ tin cậy"] = probabilities.max(axis=1)
            if actual is not None:
                result.insert(0, "Nhãn thực tế", actual)
                result["Đúng"] = (
                    result["Nhãn thực tế"].astype(str).str.strip()
                    == result["Dự đoán"].astype(str).str.strip()
                )
            result.insert(0, "STT", range(1, len(result) + 1))

            st.success(f"Đã đọc {len(X_new)} mẫu từ `{uploaded_file.name}`.")

            if len(X_new) == 1:
                metric_columns = st.columns(2)
                metric_columns[0].metric("Mẫu", "1")
                metric_columns[1].metric("Dự đoán", predictions[0])
                if probabilities is not None:
                    st.markdown(confidence_bar(probabilities.max(axis=1)[0]), unsafe_allow_html=True)
                else:
                    st.info("Mô hình hiện tại không cung cấp xác suất dự đoán.")

                if actual is not None:
                    if bool(result.loc[0, "Đúng"]):
                        st.markdown(
                            '<div class="result-good">✓ DỰ ĐOÁN KHỚP VỚI NHÃN THỰC TẾ</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="result-bad">✕ CHƯA KHỚP · NHÃN THỰC TẾ: '
                            f'{html.escape(str(actual.iloc[0]))}</div>',
                            unsafe_allow_html=True,
                        )
            else:
                summary_columns = st.columns(3)
                summary_columns[0].metric("Số mẫu", len(X_new))
                summary_columns[1].metric("Số lớp dự đoán", result["Dự đoán"].nunique())
                if actual is not None:
                    summary_columns[2].metric("Dự đoán đúng", f"{result['Đúng'].sum()}/{len(result)}")
                else:
                    summary_columns[2].metric("Có nhãn thực tế", "Không")

            st.subheader("Kết quả dự đoán")
            display_result = result.copy()
            if "Độ tin cậy" in display_result.columns:
                display_result["Độ tin cậy"] = display_result["Độ tin cậy"].map(
                    lambda value: f"{value:.1%}"
                )
            st.dataframe(display_result, width="stretch", hide_index=True)

            detail_position = 0
            if len(X_new) > 1:
                detail_position = st.selectbox(
                    "Xem chi tiết một dòng",
                    options=list(range(len(X_new))),
                    format_func=lambda position: (
                        f"Dòng {position + 1} · dự đoán: {predictions[position]}"
                    ),
                )

            detail_column, probability_column = st.columns([1, 1.2], gap="large")
            with detail_column:
                st.subheader("27 đặc trưng đầu vào")
                sample = X_new.iloc[[detail_position]]
                st.dataframe(
                    sample.T.rename(columns={sample.index[0]: "Giá trị"}),
                    width="stretch",
                    height=430,
                )

            with probability_column:
                st.subheader("Xác suất theo lớp")
                if probabilities is not None:
                    probability_series = pd.Series(
                        probabilities[detail_position],
                        index=model_classes,
                        name="Xác suất",
                    ).sort_values(ascending=False)
                    st.markdown(probability_bars(probability_series), unsafe_allow_html=True)
                    st.caption(
                        "TOP 3 // "
                        + " · ".join(
                            f"{label}: {value:.1%}"
                            for label, value in probability_series.head(3).items()
                        )
                    )
                else:
                    st.info("Mô hình hiện tại không cung cấp xác suất dự đoán.")

            export_frame = pd.concat(
                [X_new.reset_index(drop=True), result.drop(columns=["STT"]).reset_index(drop=True)],
                axis=1,
            )
            st.download_button(
                "Tải kết quả dự đoán (CSV)",
                export_frame.to_csv(index=False).encode("utf-8-sig"),
                "ket_qua_du_doan.csv",
                "text/csv",
            )

    with st.expander("Hoặc nhập thông số tấm thép trực tiếp", expanded=False):
        st.caption(
            "Nhập 27 đặc trưng vào các ô bên dưới. Mỗi ô giới hạn trong khoảng giá trị "
            "quan sát được của bộ dữ liệu; giá trị mặc định là trung vị."
        )
        input_dataset = load_dataset()
        manual_values: dict[str, int | float] = {}
        with st.form("manual_prediction_form"):
            input_columns = st.columns(3)
            for index, feature in enumerate(feature_names):
                values = input_dataset.X[feature]
                minimum = float(values.min())
                maximum = float(values.max())
                default = float(values.median())
                column = input_columns[index % len(input_columns)]

                if values.eq(values.round()).all():
                    low, high, initial = int(minimum), int(maximum), int(round(default))
                    manual_values[feature] = column.number_input(
                        feature,
                        min_value=low,
                        max_value=high,
                        value=initial,
                        step=1,
                        key=f"manual_feature_{index}",
                    )
                else:
                    manual_values[feature] = column.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=0.0001,
                        format="%.4f",
                        key=f"manual_feature_{index}",
                    )

            submitted = st.form_submit_button("Phân loại tấm thép", type="primary")

        if submitted:
            X_manual = pd.DataFrame([manual_values], columns=feature_names)
            manual_predictions, manual_probabilities = predict_rows(model, X_manual)
            result_columns = st.columns(2)
            result_columns[0].metric("Dự đoán", str(manual_predictions[0]))
            if manual_probabilities is not None:
                confidence = float(manual_probabilities[0].max())
                result_columns[1].metric("Độ tin cậy", f"{confidence:.1%}")
                probability_series = pd.Series(
                    manual_probabilities[0],
                    index=getattr(model, "classes_", labels),
                ).sort_values(ascending=False)
                st.markdown(probability_bars(probability_series), unsafe_allow_html=True)
            else:
                result_columns[1].metric("Độ tin cậy", "Không khả dụng")

            manual_result = X_manual.copy()
            manual_result.insert(0, "Dự đoán", manual_predictions)
            st.download_button(
                "Tải dữ liệu và kết quả (CSV)",
                manual_result.to_csv(index=False).encode("utf-8-sig"),
                "du_doan_nhap_truc_tiep.csv",
                "text/csv",
                key="download_manual_prediction",
            )

with test_tab:
    st.subheader("Đánh giá trên tập test")
    st.write(
        f"Tập test gồm **{len(X_test):,} mẫu**, chỉ dùng để đánh giá mô hình sau khi đã chọn "
        f"bằng validation macro-F1 (**{best_model_name}**). Điểm test này không thay đổi "
        "khi chọn mô hình khác cho dự đoán; mô hình khác chỉ được fit trên train + validation."
    )

    test_accuracy = accuracy_score(y_test, test_predictions)
    test_balanced_accuracy = balanced_accuracy_score(y_test, test_predictions)
    test_f1_weighted = f1_score(y_test, test_predictions, average="weighted", zero_division=0)

    metric_columns = st.columns(4)
    metric_columns[0].metric("Accuracy", f"{test_accuracy:.4f}")
    metric_columns[1].metric("Balanced accuracy", f"{test_balanced_accuracy:.4f}")
    metric_columns[2].metric("F1-macro", f"{test_macro_f1:.4f}")
    metric_columns[3].metric("F1-weighted", f"{test_f1_weighted:.4f}")

    st.subheader("Confusion matrix · toàn bộ tập test")
    matrix = confusion_matrix(y_test, test_predictions, labels=labels, normalize="true")
    figure, axis = plt.subplots(figsize=(10, 6))
    figure.patch.set_facecolor("#ffffff")
    axis.set_facecolor("#ffffff")
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="magma",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="#ffffff",
        cbar_kws={"shrink": 0.8},
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set_xlabel("Dự đoán", color="#1c2b36")
    axis.set_ylabel("Nhãn thật", color="#1c2b36")
    axis.tick_params(axis="both", colors="#5d6e7c", labelcolor="#5d6e7c")
    colorbar = axis.collections[0].colorbar
    colorbar.ax.yaxis.set_tick_params(color="#5d6e7c", labelcolor="#5d6e7c")
    colorbar.outline.set_edgecolor("#d5e0e8")
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    with st.expander("Báo cáo precision / recall / F1 theo lớp"):
        report = classification_report(
            y_test,
            test_predictions,
            output_dict=True,
            zero_division=0,
        )
        report_frame = pd.DataFrame(report).T
        st.dataframe(report_frame.style.format("{:.4f}"), width="stretch")

st.markdown(
    f"""
    <div class="footer">
        <span>REAL STEEL <b>//</b> FAULT INTELLIGENCE SYSTEM</span>
        <span>ENGINE <b>{html.escape(model_name)}</b> · MACRO-F1 <b>{test_macro_f1:.4f}</b> · OVR</span>
    </div>
    """,
    unsafe_allow_html=True,
)
