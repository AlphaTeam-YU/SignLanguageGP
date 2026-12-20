
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ArSL — Data, Audit & GUI Explorer",
    page_icon="🤟",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"

# LTR styling and consistent theme
st.markdown(
    """
    <style>
        .stApp {
            direction: ltr;
            text-align: left;
            background-color: #f7f9fc;
            color: #132238;
        }
        [data-testid="stSidebar"] {
            direction: ltr;
            text-align: left;
            background-color: #eef3f8;
        }
        .brand-card {
            background: #ffffff;
            border-left: 5px solid #0f5c6e;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 14px;
        }
        .placeholder-box {
            border: 1.5px dashed #7a8fa6;
            border-radius: 10px;
            padding: 18px;
            background: #ffffff;
            text-align: center;
            color: #425466;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_clean_data(data_dir: Path):
    train_df = pd.read_csv(data_dir / "train_clean.csv")
    test_df = pd.read_csv(data_dir / "test_clean.csv")
    eda_df = pd.read_csv(data_dir / "eda_metadata_clean.csv")
    return train_df, test_df, eda_df


def find_audit_file(data_dir: Path, keyword: str):
    matches = sorted(data_dir.glob(f"*{keyword}*.csv"))
    return matches[0] if matches else None


@st.cache_data
def load_audit_data(data_dir: Path):
    dup_path = find_audit_file(data_dir, "duplicates")
    exc_path = find_audit_file(data_dir, "exclude")
    dup_df = pd.read_csv(dup_path) if dup_path else pd.DataFrame()
    exc_df = pd.read_csv(exc_path) if exc_path else pd.DataFrame()
    return (
        dup_df,
        exc_df,
        dup_path.name if dup_path else None,
        exc_path.name if exc_path else None,
    )


def find_visual_comparison(assets_dir: Path):
    direct = assets_dir / "visual_frames_comparison.png"
    if direct.exists():
        return direct
    matches = sorted(assets_dir.glob("visual_frames_com*"))
    return matches[0] if matches else None


# Sidebar Navigation
with st.sidebar:
    logo_path = ASSETS_DIR / "logo.png"
    if logo_path.exists():
        st.image(str(logo_path), width="stretch")
    else:
        st.markdown("### 🤟 ArSL Project")
    st.caption("GUI & Data Pages — Student 1")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Dataset & Cleaning",
            "Model Performance",
            "Live Demo",
            "Power BI Dashboard",
        ],
    )

st.markdown(
    """
    <div class="brand-card">
        <h2 style="margin:0;">Arabic Sign Language (ArSL) — GUI &amp; Audit Explorer</h2>
        <p style="margin:4px 0 0 0;">Unified workspace for clean KArSL-502 metrics, independent 0027_0028 audit records, model placeholders, and Power BI integration.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1) Home
if page == "Home":
    st.subheader("Project Overview")
    st.write(
        "This application presents the Arabic Sign Language (ArSL) recognition project built on KArSL-502 "
        "after deduplication, clean train/test partitioning, and independent audit separation."
    )

    c1, c2, c3 = st.columns(3)
    c1.info("**Goal 1:** Preserve clean dataset integrity and leakage-free splits.")
    c2.info("**Goal 2:** Connect official Power BI analytics with the project GUI.")
    c3.info("**Goal 3:** Provide a clean integration slot for Student 2's live inference.")

    st.subheader("How to Use")
    st.markdown(
        "1. Review dataset counts and `visual_frames_comparison.png` under **Dataset & Cleaning**.\n"
        "2. Check placeholder evaluation cards under **Model Performance** until final training finishes.\n"
        "3. Open **Power BI Dashboard** for full comparative visuals.\n"
        "4. Use **Live Demo** once Student 2 wires `inference.py`."
    )

# 2) Dataset & Cleaning
elif page == "Dataset & Cleaning":
    if not DATA_DIR.exists():
        st.error(f"Data directory not found: `{DATA_DIR}`")
        st.stop()

    try:
        train_df, test_df, eda_df = load_clean_data(DATA_DIR)
        dup_df, exc_df, dup_name, exc_name = load_audit_data(DATA_DIR)
    except Exception as exc:
        st.error(f"Failed to load CSV files: {exc}")
        st.stop()

    st.subheader("Clean Dataset Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Samples (EDA)", f"{len(eda_df):,}")
    m2.metric("Train Clean Rows", f"{len(train_df):,}")
    m3.metric("Test Clean Rows", f"{len(test_df):,}")
    m4.metric(
        "Unique Signs",
        f"{eda_df['sign_id'].nunique():,}" if "sign_id" in eda_df.columns else "N/A",
    )

    st.divider()
    st.subheader("Visual Frames Comparison")
    vis_path = find_visual_comparison(ASSETS_DIR)
    if vis_path:
        st.image(str(vis_path), caption=vis_path.name, width="stretch")
    else:
        st.markdown(
            '<div class="placeholder-box">Place <b>visual_frames_comparison.png</b> inside <b>assets/</b> to display it here.</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Data Explorer")
    view_df = eda_df.copy()
    f1, f2 = st.columns(2)
    if "split" in view_df.columns:
        splits = ["All"] + sorted(view_df["split"].dropna().astype(str).unique().tolist())
        chosen_split = f1.selectbox("Filter by split", splits)
        if chosen_split != "All":
            view_df = view_df[view_df["split"].astype(str) == chosen_split]

    if "sign_id" in view_df.columns:
        signs = ["All"] + sorted(view_df["sign_id"].dropna().astype(str).unique().tolist())
        chosen_sign = f2.selectbox("Filter by sign_id", signs)
        if chosen_sign != "All":
            view_df = view_df[view_df["sign_id"].astype(str) == chosen_sign]

    st.caption(f"Filtered rows: {len(view_df):,}")
    st.dataframe(view_df.head(50), width="stretch")

    st.divider()
    st.subheader("Independent Audit Case Study (0027 & 0028)")
    a1, a2 = st.columns(2)
    a1.metric("Duplicates Report Rows", f"{len(dup_df):,}")
    a2.metric("Exclude List Rows", f"{len(exc_df):,}")
    if not dup_df.empty:
        st.caption(f"File: {dup_name}")
        st.dataframe(dup_df.head(30), width="stretch")
    if not exc_df.empty:
        st.caption(f"File: {exc_name}")
        st.dataframe(exc_df.head(30), width="stretch")

# 3) Model Performance (Placeholder)
elif page == "Model Performance":
    st.subheader("Model Performance (Placeholder)")
    st.warning("Metrics and charts below are temporary placeholders until final training results are ready.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy (Temp)", "—")
    k2.metric("Macro F1-Score (Temp)", "—")
    k3.metric("Precision (Temp)", "—")
    k4.metric("Recall (Temp)", "—")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Confusion Matrix")
        st.markdown(
            '<div class="placeholder-box">Reserved slot for final Confusion Matrix image or chart.</div>',
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown("#### Training Curves")
        st.markdown(
            '<div class="placeholder-box">Reserved slot for Loss and Accuracy curves across epochs.</div>',
            unsafe_allow_html=True,
        )

# 4) Live Demo (Student 2 Slot)
elif page == "Live Demo":
    st.subheader("Live Prediction Demo")
    st.info(
        "Integration slot for Student 2: connect `inference.py` here to return "
        "`(predicted_class, confidence, top_3)` from an uploaded video or image."
    )
    st.markdown(
        '<div class="placeholder-box">Reserved for st.file_uploader, Predict button, and top-3 predictions.</div>',
        unsafe_allow_html=True,
    )

# 5) Power BI Dashboard
elif page == "Power BI Dashboard":
    st.subheader("Power BI Analytical Dashboard")
    pbi_url = st.text_input(
        "Published Power BI Service URL (optional)",
        placeholder="https://app.powerbi.com/view?r=...",
    )
    if pbi_url.strip():
        st.components.v1.iframe(pbi_url.strip(), height=620, scrolling=True)
        st.link_button("Open in New Tab", pbi_url.strip())
    else:
        st.caption("Until a public embed URL is ready, organized screenshots from assets/powerbi_shots/ appear below.")
        shots_dir = ASSETS_DIR / "powerbi_shots"
        shots = sorted(shots_dir.glob("*.png")) if shots_dir.exists() else []
        if shots:
            for shot in shots:
                st.image(str(shot), caption=shot.stem, width="stretch")
        else:
            st.markdown(
                '<div class="placeholder-box">Add Power BI screenshots under <b>assets/powerbi_shots/</b> or paste the report URL above.</div>',
                unsafe_allow_html=True,
            )