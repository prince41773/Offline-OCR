"""
=================================================================================
Part B: Offline OCR — Streamlit Visualization App
=================================================================================

A simple single-page Streamlit application to:
    • Upload images of industrial / military boxes
    • Run the offline OCR pipeline (EasyOCR + multi-variant preprocessing)
    • Display annotated results with bounding boxes and confidence scores
    • Show structured extracted text in a table
    • Download results as JSON

Launch:
    streamlit run app.py

=================================================================================
"""

import os
import sys
import json
import tempfile
import time
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Ensure the project root is on sys.path so we can import main.py ──
PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR))

from main import (
    initialize_ocr_models,
    StenciledTextOCR,
    ImagePreprocessor,
    OUTPUTS_DIR,
    DATASETS_DIR,
    create_demo_image,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Offline OCR — Stenciled Text Reader",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #2E4A1E;
        text-align: center;
        padding: 0.5rem 0 0.2rem 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B8E23;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .result-box {
        background-color: #f0f4e8;
        border-left: 4px solid #6B8E23;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .confidence-high   { color: #228B22; font-weight: bold; }
    .confidence-medium { color: #DAA520; font-weight: bold; }
    .confidence-low    { color: #DC143C; font-weight: bold; }
    .metric-card {
        background: linear-gradient(135deg, #2E4A1E 0%, #4A7A2E 100%);
        color: white;
        padding: 1.2rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.3rem;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; opacity: 0.9; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL CACHING  (loaded once per session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading OCR models (first run downloads ~50 MB) …")
def load_models():
    """Load and cache EasyOCR reader across Streamlit reruns."""
    reader = initialize_ocr_models()
    return reader


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL Image (RGB) → OpenCV ndarray (BGR)."""
    arr = np.array(pil_img)
    if len(arr.shape) == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv_img: np.ndarray) -> Image.Image:
    """Convert OpenCV ndarray (BGR) → PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def confidence_badge(conf: float) -> str:
    """Return an HTML badge colored by confidence level."""
    if conf > 0.7:
        cls, emoji = "confidence-high", "🟢"
    elif conf > 0.4:
        cls, emoji = "confidence-medium", "🟡"
    else:
        cls, emoji = "confidence-low", "🔴"
    return f'{emoji} <span class="{cls}">{conf:.2f}</span>'


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ───────────────────────────────────────────────────────────
    st.markdown('<div class="main-header">🔍 Offline OCR for Stenciled / Industrial Text</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub-header">'
                'Extract text from military & industrial boxes — '
                '100 % offline, no cloud APIs'
                '</div>', unsafe_allow_html=True)

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")

        st.subheader("Input Source")
        input_mode = st.radio(
            "Choose input mode:",
            ["Upload Image", "Use Sample / Demo Image", "Select from datasets/"],
            index=0,
        )

        st.subheader("OCR Parameters")
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.0, max_value=1.0, value=0.15, step=0.05,
            help="Detections below this confidence are discarded.",
        )

        show_variants = st.checkbox(
            "Show preprocessing variants",
            value=False,
            help="Display all 6 preprocessing variants alongside the result.",
        )

        st.markdown("---")
        st.markdown(
            "**How it works**\n"
            "1. Image is preprocessed in 6 different ways\n"
            "2. EasyOCR (CRAFT + CRNN) runs on each variant\n"
            "3. Results are aggregated & deduplicated\n"
            "4. Highest-confidence detections are kept"
        )
        st.markdown("---")
        st.caption("100 % Offline — No internet required after first model download.")

    # ── Load models ──────────────────────────────────────────────────────
    reader = load_models()
    ocr = StenciledTextOCR(reader)

    # ── Input handling ───────────────────────────────────────────────────
    input_image = None
    image_name = "uploaded"

    if input_mode == "Upload Image":
        uploaded = st.file_uploader(
            "Upload an image of a military / industrial box",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        )
        if uploaded is not None:
            input_image = Image.open(uploaded).convert("RGB")
            image_name = uploaded.name

    elif input_mode == "Use Sample / Demo Image":
        demo_path = DATASETS_DIR / "demo_stencil_box.jpg"
        if not demo_path.exists():
            with st.spinner("Generating synthetic demo image …"):
                create_demo_image()
        input_image = Image.open(str(demo_path)).convert("RGB")
        image_name = "demo_stencil_box.jpg"

    elif input_mode == "Select from datasets/":
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        if DATASETS_DIR.exists():
            files = sorted(
                f.name for f in DATASETS_DIR.iterdir()
                if f.suffix.lower() in exts
            )
        else:
            files = []
        if not files:
            st.warning("No images found in `datasets/` folder. "
                       "Please add images or use the Upload option.")
        else:
            chosen = st.selectbox("Select an image:", files)
            if chosen:
                input_image = Image.open(
                    str(DATASETS_DIR / chosen)).convert("RGB")
                image_name = chosen

    # ── Processing ───────────────────────────────────────────────────────
    if input_image is not None:
        col_in, col_out = st.columns(2)

        with col_in:
            st.subheader("📷 Input Image")
            st.image(input_image, use_column_width=True)

        # Run OCR
        with st.spinner("Running OCR pipeline …"):
            cv_img = pil_to_cv2(input_image)

            start_time = time.time()
            original = cv_img.copy()

            preprocessor = ImagePreprocessor()
            variants = preprocessor.get_all_variants(cv_img)

            all_dets = []
            for vname, var_img in variants.items():
                dets = ocr.run_easyocr(var_img, variant_name=vname)
                # Apply user-defined threshold
                dets = [d for d in dets if d["confidence"] >= conf_threshold]
                all_dets.extend(dets)

            final = ocr.aggregate_results(all_dets)
            annotated = ocr.draw_annotations(original, final)
            elapsed = round(time.time() - start_time, 2)

        # ── Output ───────────────────────────────────────────────────────
        with col_out:
            st.subheader("✅ OCR Result")
            st.image(cv2_to_pil(annotated), use_column_width=True)

        # ── Metrics row ──────────────────────────────────────────────────
        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{len(final)}</div>'
                f'<div class="metric-label">Text Regions</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            avg_conf = (sum(d["confidence"] for d in final) / len(final)
                        if final else 0)
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{avg_conf:.2f}</div>'
                f'<div class="metric-label">Avg Confidence</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{elapsed}s</div>'
                f'<div class="metric-label">Processing Time</div></div>',
                unsafe_allow_html=True,
            )
        with m4:
            full_text = " | ".join(d["text"] for d in final)
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{len(full_text)}</div>'
                f'<div class="metric-label">Characters Extracted</div></div>',
                unsafe_allow_html=True,
            )

        # ── Extracted text table ─────────────────────────────────────────
        st.markdown("---")
        st.subheader("📝 Extracted Text")

        if final:
            for i, det in enumerate(final, 1):
                badge = confidence_badge(det["confidence"])
                st.markdown(
                    f'<div class="result-box">'
                    f'<strong>#{i}</strong> &nbsp; {badge} &nbsp; '
                    f'<code style="font-size:1.1rem">{det["text"]}</code>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Combined text
            st.markdown("**Combined text (reading order):**")
            st.code(full_text, language=None)
        else:
            st.info("No text detected. Try lowering the confidence threshold "
                    "in the sidebar.")

        # ── Preprocessing variants ───────────────────────────────────────
        if show_variants:
            st.markdown("---")
            st.subheader("🔬 Preprocessing Variants")
            cols = st.columns(3)
            for idx, (vname, var_img) in enumerate(variants.items()):
                with cols[idx % 3]:
                    st.caption(vname.replace("_", " ").title())
                    st.image(cv2_to_pil(var_img), use_column_width=True)

        # ── JSON download ────────────────────────────────────────────────
        st.markdown("---")
        result_json = {
            "input_image": image_name,
            "processing_time_seconds": elapsed,
            "num_text_regions": len(final),
            "confidence_threshold": conf_threshold,
            "extracted_text": [
                {
                    "text": d["text"],
                    "confidence": d["confidence"],
                    "bounding_box": d["bbox"],
                    "source": d["source"],
                }
                for d in final
            ],
            "full_text": full_text,
        }

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="📥 Download Results (JSON)",
                data=json.dumps(result_json, indent=2),
                file_name=f"{Path(image_name).stem}_ocr_results.json",
                mime="application/json",
            )
        with col_dl2:
            # Annotated image download
            buf = BytesIO()
            cv2_to_pil(annotated).save(buf, format="JPEG", quality=95)
            st.download_button(
                label="🖼️ Download Annotated Image",
                data=buf.getvalue(),
                file_name=f"{Path(image_name).stem}_annotated.jpg",
                mime="image/jpeg",
            )

        # ── Save to outputs/ automatically ───────────────────────────────
        stem = Path(image_name).stem
        out_img = OUTPUTS_DIR / f"{stem}_annotated.jpg"
        out_json = OUTPUTS_DIR / f"{stem}_results.json"
        cv2.imwrite(str(out_img), annotated)
        with open(str(out_json), 'w', encoding='utf-8') as fp:
            json.dump(result_json, fp, indent=2, ensure_ascii=False)

    else:
        # ── Placeholder when no image is loaded ──────────────────────────
        st.markdown("---")
        st.info(
            "👆 **Get started:** Upload an image using the sidebar, "
            "select a sample image, or place your test images in the "
            "`datasets/` folder."
        )
        st.markdown(
            "**Supported formats:** JPG, JPEG, PNG, BMP, TIFF, WebP\n\n"
            "**Example images:** Military ammo crates, supply containers, "
            "equipment boxes with stenciled or painted text markings."
        )

        # Show example of what the system can do
        with st.expander("ℹ️ About This System"):
            st.markdown("""
            ### How It Works

            This system is designed to read **stenciled and painted text**
            from industrial and military-style boxes.  It is **100% offline**
            — no cloud APIs or internet connection is needed (after the
            initial one-time model download).

            #### Pipeline Overview

            1. **Multi-Variant Preprocessing** — Six different image
               enhancement techniques are applied to handle faded paint,
               low contrast, surface damage, and non-uniform lighting.

            2. **Text Detection** — The CRAFT (Character Region Awareness
               for Text) detector locates text regions in the image.

            3. **Text Recognition** — A CRNN (Convolutional Recurrent
               Neural Network) reads characters in each detected region.

            4. **Ensemble Aggregation** — Results from all preprocessing
               variants are combined, deduplicated by text similarity
               and spatial overlap, keeping the highest-confidence
               detections.

            #### Colour-Coded Confidence

            - 🟢 **Green** (> 0.70) — High confidence
            - 🟡 **Yellow** (0.40 – 0.70) — Medium confidence
            - 🔴 **Red** (< 0.40) — Low confidence (may need review)
            """)


if __name__ == "__main__":
    main()
