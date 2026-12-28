
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

try:
    from bridge_inference import (
        RONFS,
        predict_letter_rgb,
        predict_word_video,
        reset_letter_session,
    )
    BRIDGE_AVAILABLE = True
except ModuleNotFoundError:
    BRIDGE_AVAILABLE = False
    RONFS = []

    def predict_letter_rgb(*args, **kwargs):
        return None, "Cloud demo mode: letter weights are not bundled."

    def predict_word_video(*args, **kwargs):
        return None, "Cloud demo mode: word weights are not bundled."

    def reset_letter_session(*args, **kwargs):
        return None

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
WEBSITE_PKG_DIR = BASE_DIR / "website_package"
WORDS_WEIGHTS = BASE_DIR / "words_numbers_kit" / "words_numbers_model.pt"
WORDS_LABELS = BASE_DIR / "words_numbers_kit" / "KARSL-502_Labels.xlsx"

st.set_page_config(
    page_title="HandLens — Arabic Sign Language Recognition",
    layout="wide",
)

# Unified warm cream & slate-navy theme matching HandLens visual identity
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;600;700&display=swap');

    :root {
        --brand-ink: #3D3488;
        --brand-coral: #E07A5F;
        --brand-cream: #F4F1DE;
        --brand-card: #FFFDF9;
        --brand-border: #E2D9C8;
        --brand-muted: #5A527A;
        --brand-sage: #5B8A72;
    }

    html, body, [class*="css"], .stApp, [data-testid="stSidebar"] {
        font-family: 'Cairo', 'Inter', sans-serif !important;
        color: var(--brand-ink) !important;
    }

    .stApp {
        background-color: #F6F2E9 !important;
    }

    /* دمج الشريط الجانبي مع خلفية اللوغو */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background-color: #FDF8E3 !important;
        border-right: 1px solid #E2D9C8 !important;
    }

    [data-testid="stSidebar"] [data-testid="stImage"],
    [data-testid="stSidebar"] [data-testid="stImage"] > div {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        overflow: visible !important;
    }

    [data-testid="stSidebar"] img {
        background: var(--brand-cream) !important;
        background-color: var(--brand-cream) !important;
        mix-blend-mode: normal !important;
        border: 2px solid #E07A5F !important;
        border-radius: 12px !important;
        box-shadow: 0 3px 10px rgba(61, 52, 136, 0.08) !important;
        padding: 4px !important;
        overflow: hidden !important;
    }
    }

    /* توحيد لون الخط الرئيسي والعناوين مع كلمة Hand */
    h1, h2, h3, h4, p, label, .stMarkdown, .stCaption,
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {
        color: var(--brand-ink) !important;
        font-family: 'Cairo', 'Inter', sans-serif !important;
    }

    .handlens-hero {
        background-color: var(--brand-card) !important;
        border: 1px solid var(--brand-border) !important;
        border-left: 6px solid var(--brand-coral) !important;
        border-radius: 12px !important;
        padding: 20px 26px !important;
        margin-bottom: 22px !important;
        box-shadow: 0 3px 12px rgba(61, 52, 136, 0.06) !important;
    }

    .handlens-hero h1 {
        margin: 0 !important;
        font-size: 2rem !important;
        color: var(--brand-ink) !important;
        font-weight: 700 !important;
    }

    .handlens-hero p {
        margin: 6px 0 0 !important;
        color: var(--brand-muted) !important;
        font-size: 0.98rem !important;
    }

    .section-card {
        background-color: var(--brand-card) !important;
        border: 1px solid var(--brand-border) !important;
        border-top: 3px solid var(--brand-ink) !important;
        border-radius: 12px !important;
        padding: 18px 22px !important;
        margin-bottom: 16px !important;
        box-shadow: 0 2px 10px rgba(61, 52, 136, 0.05) !important;
    }

    /* كاردز Project Overview الثلاثة بنفس ألوان وخط الثيم */
    .overview-card {
        background-color: var(--brand-cream) !important;
        border: 1px solid var(--brand-border) !important;
        border-radius: 12px !important;
        padding: 16px 18px !important;
        color: var(--brand-ink) !important;
        font-family: 'Cairo', 'Inter', sans-serif !important;
        line-height: 1.55 !important;
        box-shadow: 0 2px 8px rgba(61, 52, 136, 0.05) !important;
    }

    .overview-card.alphabets {
        border-top: 4px solid var(--brand-ink) !important;
    }

    .overview-card.words {
        border-top: 4px solid var(--brand-coral) !important;
    }

    .overview-card.powerbi {
        border-top: 4px solid var(--brand-sage) !important;
    }

    [data-testid="stAlert"] {
        background-color: var(--brand-cream) !important;
        color: var(--brand-ink) !important;
        border: 1px solid var(--brand-border) !important;
        border-left: 4px solid var(--brand-ink) !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] span {
        color: var(--brand-ink) !important;
        font-family: 'Cairo', 'Inter', sans-serif !important;
    }

    .arabic-sign-box {
        direction: rtl;
        background-color: var(--brand-cream) !important;
        border: 1px solid var(--brand-border) !important;
        border-radius: 12px !important;
        padding: 14px 18px !important;
        text-align: center !important;
        font-size: 46px !important;
        font-weight: 700 !important;
        color: var(--brand-ink) !important;
        line-height: 1.2 !important;
    }

    .placeholder-box {
        background-color: var(--brand-cream) !important;
        border: 1px dashed var(--brand-coral) !important;
        border-radius: 10px !important;
        padding: 28px !important;
        text-align: center !important;
        color: var(--brand-muted) !important;
    }

    .stButton > button[kind="primary"],
    .stButton > button {
        background-color: var(--brand-coral) !important;
        color: #FFFDF9 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.45rem 1.2rem !important;
    }

    .stButton > button:hover {
        background-color: var(--brand-ink) !important;
        color: #FFFDF9 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar branding & navigation (4 active sections only)
logo_candidates = [
    ASSETS_DIR / "handlens_logo.png",
    ASSETS_DIR / "dashboard" / "handlens_logo.png",
]
logo_path = next((p for p in logo_candidates if p.exists()), None)
if logo_path is not None:
    st.sidebar.image(str(logo_path), width="stretch")
else:
    st.sidebar.markdown("### HandLens")

st.sidebar.markdown("**Arabic Sign Language Recognition**")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Alphabets (Live Demo)",
        "Words & Numbers (Video Upload)",
        "Power BI Dashboard",
    ],
)

# Hero header
st.markdown(
    """
    <div class="handlens-hero">
        <h1>HandLens — Arabic Sign Language Recognition</h1>
        <p>
            Live camera recognition for static signs (31 classes) &bull;
            Video upload for isolated words &amp; numbers (KArSL-502) &bull;
            Power BI dashboard snapshots.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


def draw_skeleton(rgb: np.ndarray, landmarks) -> Image.Image:
    img = Image.fromarray(rgb.copy())
    if not landmarks:
        return img
    draw = ImageDraw.Draw(img)
    w, h = img.size
    pts = [(float(x) * w, float(y) * h) for x, y in landmarks]
    for a, b in BONES:
        if a < len(pts) and b < len(pts):
            draw.line([pts[a], pts[b]], fill="#3D3488", width=3)
    for x, y in pts:
        r = 4
        draw.ellipse([x - r, y - r, x + r, y + r], fill="#E07A5F")
    return img


# 1) Home
if page == "Home":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Project Overview")
    st.write(
        "HandLens separates static sign recognition from dynamic word and number videos so each "
        "pipeline runs with its validated preprocessing and weights."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        '<div class="overview-card alphabets"><strong>Alphabets (Live Demo):</strong> '
        '31 static sign classes via live camera (Hybrid: Landmarks MLP + CNN crop).</div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="overview-card words"><strong>Words &amp; Numbers (Video Upload):</strong> '
        '463 KArSL-502 classes (0001–0031 numbers, 0071–0502 words).</div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="overview-card powerbi"><strong>Power BI Dashboard:</strong> '
        'Ordered snapshot tabs from <code>assets/dashboard/</code>.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# 2) Alphabets (Live Demo)
elif page == "Alphabets (Live Demo)":
    st.subheader("Live Prediction Demo — Alphabets (Camera)")
    st.caption(
        "Static signs only (31 classes). Works best with one hand, well lit, hand clearly visible. "
        "No camera frames or predictions are stored."
    )

    if not WEBSITE_PKG_DIR.exists():
        st.warning(
            f"Missing `website_package` folder at `{WEBSITE_PKG_DIR}`. "
            "Place the exported letters package there to enable live inference."
        )
        st.stop()

    ctrl_l, ctrl_r = st.columns([3, 1])
    with ctrl_l:
        mirror_preview = st.checkbox("Mirror preview only (sent unmirrored to model)", value=False)
        show_per_model = st.checkbox("Show per-model breakdown (CNN / Landmarks)", value=True)
    with ctrl_r:
        if st.button("Reset Smoothing"):
            reset_letter_session(str(WEBSITE_PKG_DIR))
            st.toast("Smoothing state reset.")

    camera_frame = st.camera_input("Capture sign frame (unmirrored input recommended)")
    if camera_frame is not None:
        rgb_for_model = np.asarray(Image.open(camera_frame).convert("RGB"), dtype=np.uint8)
        try:
            res = predict_letter_rgb(str(WEBSITE_PKG_DIR), rgb_for_model, top=3)
        except Exception as exc:
            import traceback
            msg = str(exc)
            tb = traceback.format_exc()
            traceback.print_exc()
            st.error(f"Letters inference failed: {msg}")
            st.code(tb)
            st.stop()
        display_img = draw_skeleton(rgb_for_model, res.get("landmarks"))
        if mirror_preview:
            display_img = display_img.transpose(Image.FLIP_LEFT_RIGHT)

        left, right = st.columns([2, 1])
        with left:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.image(display_img, caption="Processed Frame", width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            if not res.get("hand_found"):
                st.warning("No hand detected — keep one hand clearly visible inside the frame.")
            else:
                top_list = res.get("top", [])
                if top_list:
                    best = top_list[0]
                    st.markdown(
                        f'<div class="arabic-sign-box">{best["arabic"]}</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Confidence: {best['prob'] * 100:.1f}%  |  Source: {res.get('source')}")
                    if best["prob"] < 0.5:
                        st.info("Uncertain prediction (below 50% threshold).")

                    st.markdown("**Top-3 Signs**")
                    for item in top_list:
                        st.write(f"- **{item['arabic']}** (`{item['label']}`): {item['prob'] * 100:.1f}%")

                if show_per_model and res.get("per_model"):
                    st.markdown("**Per-Model Breakdown**")
                    for m_name, m_info in res["per_model"].items():
                        st.write(f"- {m_name}: **{m_info['arabic']}** ({m_info['prob'] * 100:.1f}%)")
            st.markdown("</div>", unsafe_allow_html=True)

# 3) Words & Numbers (Video Upload)
elif page == "Words & Numbers (Video Upload)":
    st.subheader("Words & Numbers — Video Upload")
    st.caption(
        "One isolated word or number per video (463 KArSL-502 classes; no letters, no sentences). "
        "Film facing the camera with upper body and both hands visible; do not mirror."
    )

    if not WORDS_WEIGHTS.exists():
        st.warning(
            f"Missing weights file: `{WORDS_WEIGHTS}`. "
            "Export `words_numbers_model.pt` via `export_model.py` and place it inside `words_numbers_kit/`."
        )
        st.stop()

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    uploaded_video = st.file_uploader(
        "Upload a short sign video",
        type=["mp4", "mov", "avi", "webm"],
    )
    if uploaded_video is not None:
        st.video(uploaded_video)
        if st.button("Run Word / Number Recognition", type="primary"):
            with st.spinner("Extracting holistic landmarks and running SignNet (CPU may take a moment)..."):
                try:
                    preds = predict_word_video(uploaded_video, WORDS_WEIGHTS, WORDS_LABELS, k=5)
                except ValueError as exc:
                    st.warning(str(exc))
                    st.stop()
                except Exception as exc:
                    st.error(f"Video inference failed: {exc}")
                    st.stop()

            top1 = preds[0]
            st.success(
                f"Predicted **{top1['type']}**: **{top1['name']}** "
                f"(ID: `{top1['id']}`, score: {top1['score']:.3f})"
            )
            st.markdown("**Top-5 Predictions**")
            for row in preds:
                st.write(f"- `{row['id']}` | **{row['type']}** | {row['name']} — `{row['score']:.3f}`")
    st.markdown("</div>", unsafe_allow_html=True)

# 4) Power BI Dashboard
elif page == "Power BI Dashboard":
    st.subheader("Power BI Analytical Dashboard")
    st.caption("Organized dashboard snapshots from assets/dashboard.")

    shots_dir = ASSETS_DIR / "dashboard"
    ordered_pages = [
        ("1. Dataset Overview", shots_dir / "Dataset_Overview.png"),
        ("2. Data Quality", shots_dir / "Data_Quality.png"),
        ("3. Metadata & Audit Log", shots_dir / "Metadata & Audit Log.png"),
    ]

    available_pages = [(title, path) for title, path in ordered_pages if path.exists()]
    if available_pages:
        tabs = st.tabs([title for title, _ in available_pages])
        for tab, (title, path) in zip(tabs, available_pages):
            with tab:
                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.image(str(path), caption=title, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="placeholder-box">Add Power BI screenshots under <b>assets/dashboard/</b>.</div>',
            unsafe_allow_html=True,
        )
