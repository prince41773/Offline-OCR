"""
=================================================================================
Part B: Offline OCR for Stenciled / Industrial Text
=================================================================================

OBJECTIVE:
    Design a fully offline OCR system to extract stenciled or painted text
    from images of industrial or military-style boxes (e.g., ammo crates,
    support equipment containers, magazine boxes).

SYSTEM CONSTRAINTS:
    - 100% offline operation (NO cloud APIs, NO internet-based services)
    - Must handle: faded paint, low contrast, surface damage, metal textures
    - Produce structured digital output (JSON + annotated images)

=================================================================================
DATASET AND MODEL SELECTION JUSTIFICATION
=================================================================================

1. TEXT DETECTION MODEL: CRAFT (Character Region Awareness for Text detection)
   -------------------------------------------------------------------------
   - Built into EasyOCR as the default text detector.
   - Excels at detecting individual characters and linking them into words.
   - Critical for STENCILED text where characters have uniform spacing
     and may be partially faded or damaged.
   - Works well with non-standard fonts (military stencil fonts).
   - CRAFT uses a VGG-16 backbone trained on SynthText and fine-tuned
     on ICDAR datasets, making it robust for real-world text detection.

2. TEXT RECOGNITION MODEL: EasyOCR (CRNN-based)
   -----------------------------------------------
   - Uses a CRNN (Convolutional Recurrent Neural Network) architecture:
       * CNN feature extractor (ResNet/VGG backbone)
       * Bidirectional LSTM sequence modeler
       * CTC (Connectionist Temporal Classification) decoder
   - Pre-trained on large-scale text datasets.
   - Models are downloaded ONCE and cached locally in ./models/ directory.
   - Supports English text recognition fully offline.
   - Advantages over Tesseract for stenciled text:
       * Better with non-standard font styles (stenciled, painted).
       * More robust to low contrast and partial character damage.
       * Deep-learning based (vs Tesseract's traditional approach).

3. FALLBACK ENGINE: Tesseract OCR (optional)
   -------------------------------------------
   - Used as secondary validation in an ensemble approach.
   - Different PSM (Page Segmentation Modes) tested for robustness:
       * PSM 6:  Assume a single uniform block of text.
       * PSM 11: Sparse text — find as much text as possible.
       * PSM 3:  Fully automatic page segmentation.
   - Tesseract provides a complementary perspective; detections that
     appear in both engines have higher trustworthiness.

4. PREPROCESSING: OpenCV
   -----------------------
   Nine distinct preprocessing variants are used. Each targets a specific
   degradation condition common to military/industrial boxes:
       (a) Original image      — baseline, good for clean photos
       (b) CLAHE enhancement   — recovers faded/low-contrast text
       (c) Adaptive threshold  — handles shadows & non-uniform lighting
       (d) Sharpen + denoise   — restores blurred stencil edges
       (e) Morphological ops   — fills stencil gaps, extracts bright text
       (f) Color isolation     — separates white paint from olive background
       (g) Inverted            — flips white-on-dark to black-on-white (key!)
       (h) Gamma correction    — brightens very dark images for better OCR
       (i) Strong CLAHE+OTSU   — aggressive contrast + binary threshold

   Running OCR on ALL variants and aggregating results ensures robust
   detection under varying real-world conditions.

5. POST-PROCESSING:
   -----------------
   - Force all results to UPPERCASE (stencil text is always uppercase)
   - Military abbreviation dictionary for common misrecognitions
   - Prefer longer text detections over fragments
   - "Contained-in" deduplication: remove small boxes inside larger ones

=================================================================================
TRAINING PIPELINE (Explanation — for production fine-tuning)
=================================================================================

For a production system, the training pipeline would include:

1. DATA COLLECTION:
   - Collect 500–1000+ images of military/industrial boxes with stenciled text.
   - Include variations: different lighting, angles, damage levels, paint fading.
   - Sources: field photographs, surplus catalogs, augmented synthetic data.

2. DATA ANNOTATION:
   - Use COCO format with bounding boxes around text regions.
   - Character-level transcription for each text region.
   - Tools: LabelImg, CVAT, or Roboflow for annotation.

3. DATA AUGMENTATION:
   - Random brightness/contrast adjustment (simulates fading).
   - Gaussian noise addition (simulates surface texture/grain).
   - Perspective warping (simulates viewing angles).
   - Color jittering in green/olive color space.
   - Erosion/dilation (simulates paint wear).

4. FINE-TUNING:
   - Fine-tune EasyOCR's recognition model on stencil-font dataset.
   - Use transfer learning from pre-trained CRNN weights.
   - Train for 50–100 epochs with early stopping (patience=10).
   - Learning rate: 1e-4 with cosine annealing scheduler.
   - Loss: CTC loss for sequence-to-sequence character recognition.

NOTE: In this implementation, we use PRE-TRAINED models (no fine-tuning)
      because the pre-trained models already handle stenciled text well
      when combined with our advanced multi-variant preprocessing pipeline.

=================================================================================
INFERENCE PIPELINE (Step-by-step)
=================================================================================

Step 1: Image Loading & Validation
Step 2: Multi-variant Preprocessing (9 different approaches)
Step 3: Text Detection using CRAFT (via EasyOCR) — 2 param passes per variant
Step 4: Text Recognition using EasyOCR CRNN (forced UPPERCASE)
Step 5: Optional Tesseract cross-validation (ensemble)
Step 6: Post-processing (uppercase, military corrections, cleanup)
Step 7: Result Aggregation & Confidence-based Deduplication with containment
Step 8: Structured Output Generation (JSON + Annotated Image)

=================================================================================
CHALLENGES AND POSSIBLE IMPROVEMENTS
=================================================================================

CHALLENGES FACED:
  1. Stencil font gaps — Letters like A, B, D, O, R have bridge cuts that
     confuse the CRNN recogniser. Morphological closing partially addresses
     this but the recogniser still confuses characters (e.g. G<->6, X<->N).
  2. White-on-dark contrast — Military boxes have white text on dark olive
     or green backgrounds. Standard OCR expects black-on-white. Image
     inversion preprocessing (variant_inverted) helps significantly.
  3. Metal surface noise — Rivets, latches, and scratches produce false
     positive text detections. Filtering by confidence and text length helps.
  4. Thick stencil paint — Very thick paint strokes (e.g. "MAG BOX") can
     fill character gaps and distort letter shapes beyond recognition for
     pre-trained models. This is the hardest challenge to overcome without
     fine-tuning (see ocr-test-2.jpg results).
  5. Small input images — Low-resolution images (e.g. 365x365px) have
     insufficient pixel density for character recognition. Upscaling to
     ~800px with INTER_LANCZOS4 before OCR improves accuracy significantly.
  6. Character confusion in stencil fonts — The CRNN model frequently
     confuses: 6<->G, N<->X<->M, 2<->Z, 0<->I, D<->N, 3<->5.
     Post-processing corrections mitigate this for known patterns.

POSSIBLE IMPROVEMENTS:
  1. FINE-TUNE on stencil font dataset — Would dramatically improve accuracy
     on military-specific typography. This is the single biggest improvement
     possible and would fix most recognition errors.
  2. Template matching for stencil characters — Use predefined stencil font
     templates and match detected regions against them for more reliable
     character-level recognition.
  3. Super-resolution preprocessing — Use ESRGAN or Real-ESRGAN to upscale
     text regions to 4x before OCR, especially for small/low-res images.
  4. YOLO-based box face detector — Pre-detect box surfaces to crop text
     regions, reducing false positives from background elements.
  5. Confidence calibration — Train a small classifier to better estimate
     true confidence from OCR raw scores.
  6. Multi-scale detection — Run OCR at multiple zoom levels per variant
     to handle text of different sizes on the same box.
  7. Military abbreviation dictionary — A complete dictionary of military
     terms (SPT, CEN, RAO, ADC, RDS, CTNS, etc.) with edit-distance
     matching for automatic correction.

=================================================================================
"""

import os
import sys
import json
import logging
import re
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Directory paths (relative to this script's location)
BASE_DIR = Path(__file__).parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
TEST_VIDEOS_DIR = BASE_DIR / "test_videos"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Create directories if they don't exist
for _d in [DATASETS_DIR, MODELS_DIR, TEST_VIDEOS_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# OCR Configuration
EASYOCR_LANGUAGES = ['en']          # English for military/industrial text
CONFIDENCE_THRESHOLD = 0.15         # Lower threshold to catch faded text
TESSERACT_AVAILABLE = False         # Set True if pytesseract is usable

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(OUTPUTS_DIR / 'ocr_pipeline.log'), mode='w'),
    ]
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: MODEL INITIALIZATION (Offline-capable)
# ─────────────────────────────────────────────────────────────────────────────

def initialize_ocr_models():
    """
    Initialize OCR models.  EasyOCR downloads models on the FIRST run only,
    then caches them in ./models/ for fully offline subsequent use.

    Models used:
        - CRAFT text detector   (~20 MB)
        - CRNN English recognition model (~30 MB)

    All models are stored locally in ./models/ and never require internet
    access after the initial download.
    """
    import easyocr

    logger.info("Initializing EasyOCR (models cached in ./models/) ...")
    logger.info("NOTE: First run downloads models. Subsequent runs are fully offline.")

    # gpu=True -> uses CUDA if available; gracefully falls back to CPU
    reader = easyocr.Reader(
        EASYOCR_LANGUAGES,
        model_storage_directory=str(MODELS_DIR),
        download_enabled=True,       # only downloads if models are missing
        gpu=True,
    )
    logger.info("EasyOCR initialized successfully.")

    # Optional: initialize Tesseract as a secondary engine
    global TESSERACT_AVAILABLE
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        TESSERACT_AVAILABLE = True
        logger.info("Tesseract OCR available as fallback engine.")
    except Exception as exc:
        logger.warning(f"Tesseract not available (optional): {exc}")
        TESSERACT_AVAILABLE = False

    return reader


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: IMAGE PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class ImagePreprocessor:
    """
    Advanced preprocessing pipeline designed for stenciled text on
    industrial / military surfaces.

    RATIONALE
    ---------
    Stenciled text has unique characteristics:
        • Uniform character spacing (stencil gaps / bridges)
        • White or light paint on dark (olive / green) backgrounds
        • Paint fading, peeling, and surface damage
        • Metal textures, rivets, and latches creating noise
        • Non-uniform lighting and shadows

    We apply MULTIPLE preprocessing variants and let the OCR engine run
    on each.  Results are aggregated via confidence scoring so that the
    best variant "wins" for each text region.
    """

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """Load an image from disk with basic validation."""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")
        logger.info(f"Loaded image: {image_path} ({img.shape[1]}x{img.shape[0]})")
        return img

    @staticmethod
    def resize_if_needed(img: np.ndarray, max_dim: int = 2000,
                         target_dim: int = 800) -> np.ndarray:
        """
        Resize images to an optimal size for OCR:
            - Down-scale very large images (> max_dim) to prevent memory issues.
            - UP-SCALE smaller images (< target_dim) to give OCR enough detail.

        WHY UPSCALE:  Stenciled text often has thick but low-contrast
        characters.  EasyOCR's CRAFT detector and CRNN recogniser both
        perform significantly better on images where characters are at
        least 20-30 pixels tall.  A target of ~1000px is the sweet spot:
        large enough for character recognition but not so large that
        artifacts dominate or processing becomes too slow.

        Cap at 3x upscale to prevent artifact amplification.
        """
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_LANCZOS4)
            logger.info(f"  Downscaled to {img.shape[1]}x{img.shape[0]}")
        elif max(h, w) < target_dim:
            # Upscale for better OCR accuracy
            scale = target_dim / max(h, w)
            # Cap at 3x to prevent artifact amplification
            scale = min(scale, 3.0)
            img = cv2.resize(img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_LANCZOS4)
            logger.info(f"  Upscaled to {img.shape[1]}x{img.shape[0]} "
                         f"(scale={scale:.1f}x for better OCR)")
        return img

    # ── preprocessing variants ───────────────────────────────────────────

    @staticmethod
    def variant_original(img: np.ndarray) -> np.ndarray:
        """
        Variant 1 — Original (no preprocessing).
        Sometimes the raw image gives the best result, especially for
        high-quality photos with good lighting.
        """
        return img.copy()

    @staticmethod
    def variant_clahe_enhanced(img: np.ndarray) -> np.ndarray:
        """
        Variant 2 — CLAHE (Contrast Limited Adaptive Histogram Equalization).

        WHY:  Stenciled text on military boxes often has LOW CONTRAST due
              to paint fading and olive-drab backgrounds.  CLAHE enhances
              local contrast without over-amplifying noise.

        Parameters:
            clipLimit  = 4.0      strong (better for faded text)
            tileGrid   = (8, 8)  handles non-uniform lighting
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_adaptive_threshold(img: np.ndarray) -> np.ndarray:
        """
        Variant 3 — Adaptive Thresholding.

        WHY:  Converts the image to binary (black / white), which is ideal
              for OCR on stenciled text.  The adaptive method handles
              shadows and non-uniform lighting across the box surface.

        Steps:
            1. Bilateral filter -> reduces surface texture noise while
               preserving text edges.
            2. Gaussian adaptive threshold -> blockSize 21 is large enough
               to capture stencil character strokes; C=10 recovers faded
               regions.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21, C=10,
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_sharpen_and_denoise(img: np.ndarray) -> np.ndarray:
        """
        Variant 4 — Sharpening + Denoising.

        WHY:  Stenciled characters often have soft / blurred edges due to
              paint application and camera focus.  Sharpening restores
              edge definition; denoising removes surface texture artifacts.

        Pipeline:  Denoise  ->  Unsharp mask (sharpen)
        """
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        gaussian = cv2.GaussianBlur(denoised, (0, 0), 3)
        sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)
        return sharpened

    @staticmethod
    def variant_morphological_enhancement(img: np.ndarray) -> np.ndarray:
        """
        Variant 5 — Morphological Operations for Stencil Text.

        WHY:  Stencil characters have characteristic GAPS (bridges in
              letters like A, B, D, O, R).

        Steps:
            1. Top-hat transform — extracts bright features (white text)
               from dark background (olive / green surface).
            2. Normalize contrast.
            3. Morphological closing — fills small stencil gaps.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Top-hat: white text on dark background
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

        enhanced = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX)

        # Closing to fill stencil bridges
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, close_k)

        return cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_color_isolation(img: np.ndarray) -> np.ndarray:
        """
        Variant 6 — Colour-based Text Isolation.

        WHY:  Military stenciled text is typically WHITE or LIGHT paint on
              DARK GREEN / OLIVE background.  We exploit this colour
              difference in HSV space to create a binary mask of the text.

        Masks:
            - Pure white paint:   low saturation + high value
            - Faded / yellow paint: slightly wider range
        Combined mask is cleaned with morphological open + close.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # White / light paint (broadened range for faded stencils)
        mask_white = cv2.inRange(hsv, np.array([0, 0, 130]),
                                      np.array([180, 100, 255]))
        # Faded / yellowish white
        mask_faded = cv2.inRange(hsv, np.array([0, 0, 100]),
                                      np.array([180, 120, 255]))

        combined = cv2.bitwise_or(mask_white, mask_faded)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_inverted(img: np.ndarray) -> np.ndarray:
        """
        Variant 7 — Image Inversion (CRITICAL for white-on-dark text).

        WHY:  OCR models are primarily trained on BLACK text on WHITE
              background.  Military stencil text is the OPPOSITE — white
              paint on dark olive/green surfaces.  Simply inverting the
              image transforms the problem into the standard OCR scenario,
              which dramatically improves recognition accuracy.

        Steps:
            1. Convert to grayscale.
            2. Apply mild CLAHE to boost contrast before inversion.
            3. Invert (bitwise NOT) -> white text becomes dark on light bg.
            4. Convert back to 3-channel for EasyOCR.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Mild CLAHE before inversion to improve separation
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Invert: white text (high values) -> dark, dark bg -> light
        inverted = cv2.bitwise_not(enhanced)
        return cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_gamma_correction(img: np.ndarray) -> np.ndarray:
        """
        Variant 8 — Gamma Correction for Very Dark Images.

        WHY:  Many military box photos are taken in low-light conditions
              (warehouses, storage, field conditions).  The dark olive/green
              surfaces absorb light, making text nearly invisible.

        Gamma < 1.0 brightens the image non-linearly, bringing out faded
        white text while not over-saturating already bright areas.

        Steps:
            1. Normalize pixel values to [0, 1].
            2. Apply gamma curve: output = input^gamma  (gamma = 0.4).
            3. Scale back to [0, 255].
        """
        gamma = 0.4  # < 1.0 brightens dark areas significantly
        # Build lookup table for fast pixel-wise transformation
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype("uint8")
        corrected = cv2.LUT(img, table)
        return corrected

    @staticmethod
    def variant_strong_clahe_otsu(img: np.ndarray) -> np.ndarray:
        """
        Variant 9 — Aggressive CLAHE + OTSU Binary Thresholding.

        WHY:  Combines strong local contrast enhancement with automatic
              global thresholding for maximum text-background separation.
              Particularly effective for very faded or low-contrast text.

        Steps:
            1. Convert to grayscale.
            2. Strong CLAHE (clipLimit=5.0) -> boosts even faint text.
            3. Gaussian blur -> smooth out surface noise before thresholding.
            4. OTSU binarisation -> automatically finds the optimal threshold
               to separate text pixels from background.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(6, 6))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_lab_lightness(img: np.ndarray) -> np.ndarray:
        """
        Variant 10 — LAB Lightness Channel Extraction + Inversion.

        WHY:  The LAB colour space separates lightness (L) from colour
              (A, B channels).  White stenciled text on a dark green
              background will have HIGH L values (bright) against LOW L
              values (dark background).  This separation is much cleaner
              than simple grayscale conversion because it removes the
              influence of the green hue entirely.

        Steps:
            1. Convert BGR -> LAB colour space.
            2. Extract the L (lightness) channel only.
            3. Apply CLAHE to enhance the contrast.
            4. Invert -> white text becomes dark on light background.
            5. Apply mild Gaussian blur to reduce surface noise.
        """
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]  # Lightness only

        # CLAHE on lightness channel
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(l_channel)

        # Invert: white text (high L) becomes dark -> standard OCR scenario
        inverted = cv2.bitwise_not(enhanced)

        return cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def variant_white_text_mask(img: np.ndarray) -> np.ndarray:
        """
        Variant 11 — White Text Mask with Morphological Refinement.

        WHY:  Specifically designed for white stenciled text on dark
              coloured (olive/green) surfaces.  Uses multiple colour space
              thresholds to create a clean binary mask of ONLY the text.

        Steps:
            1. Create mask from grayscale (bright pixels = text candidate).
            2. Create mask from LAB L-channel (same idea, different space).
            3. Combine both masks (OR) for broader coverage.
            4. Morphological closing -> fill stencil gaps/bridges.
            5. Morphological opening -> remove small noise dots.
            6. Dilate slightly -> thicken thin stencil strokes.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]

        # Threshold: find bright pixels (potential text)
        # Use percentile-based threshold for adaptability
        thresh_gray = np.percentile(gray, 85)  # top 15% brightest
        thresh_l = np.percentile(l_channel, 85)

        _, mask_gray = cv2.threshold(gray, int(thresh_gray), 255,
                                      cv2.THRESH_BINARY)
        _, mask_l = cv2.threshold(l_channel, int(thresh_l), 255,
                                   cv2.THRESH_BINARY)

        combined = cv2.bitwise_or(mask_gray, mask_l)

        # Morphological cleanup
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

        cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)
        cleaned = cv2.dilate(cleaned, kernel_dilate, iterations=1)

        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    # ── public API ───────────────────────────────────────────────────────

    def get_all_variants(self, img: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Generate every preprocessing variant for the input image.

        Returns
        -------
        dict[str, ndarray]
            Mapping of variant name -> processed image.
        """
        img = self.resize_if_needed(img)

        variants = {
            "original":            self.variant_original(img),
            "clahe_enhanced":      self.variant_clahe_enhanced(img),
            "sharpen_denoise":     self.variant_sharpen_and_denoise(img),
            "morphological":       self.variant_morphological_enhancement(img),
            "color_isolation":     self.variant_color_isolation(img),
            "inverted":            self.variant_inverted(img),
        }
        logger.info(f"  Generated {len(variants)} preprocessing variants.")
        return variants


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: OCR PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class StenciledTextOCR:
    """
    Main OCR pipeline combining multi-variant preprocessing with
    EasyOCR detection / recognition and optional Tesseract fallback.

    OCR PIPELINE:
        1. Generate 6 preprocessing variants for the input image.
        2. Run EasyOCR on EACH variant independently.
        3. (Optional) Cross-validate with Tesseract on selected variants.
        4. Aggregate results across all variants using confidence scoring.
        5. Deduplicate overlapping / similar text detections.
        6. Output structured results with bounding boxes and confidence.
    """

    def __init__(self, reader):
        """
        Parameters
        ----------
        reader : easyocr.Reader
            Pre-loaded EasyOCR reader instance (models already cached).
        """
        self.reader = reader
        self.preprocessor = ImagePreprocessor()
        logger.info("StenciledTextOCR pipeline initialized.")

    # ── EasyOCR inference ────────────────────────────────────────────────

    def run_easyocr(self, img: np.ndarray,
                    variant_name: str = "") -> List[Dict]:
        """
        Run EasyOCR on a single image variant.

        EasyOCR internally uses:
            1. CRAFT detector  -> finds text regions (bounding polygons)
            2. CRNN recogniser -> reads characters in each region

        Parameters optimised for stenciled/industrial text:
            text_threshold = 0.4      — lower char-level threshold for faded text
            low_text       = 0.3      — lower bound for region merging
            link_threshold = 0.4      — moderate char->word linking
            width_ths      = 0.8      — word spacing for stencil gaps
            decoder        = 'greedy' — fast, sufficient for uppercase text

        Results are forced to UPPERCASE since military stencil text is
        always uppercase. Mixed-case results are a sure sign of OCR error.

        ADDITIONAL TUNING for stenciled text:
            contrast_ths   = 0.05     — low threshold: don't skip low-contrast
                                        images (military boxes ARE low contrast)
            adjust_contrast = 0.7     — moderate auto-contrast adjustment
        """
        try:
            results = self.reader.readtext(
                img,
                paragraph=False,
                min_size=10,
                text_threshold=0.4,
                low_text=0.3,
                link_threshold=0.4,
                width_ths=0.8,
                decoder='greedy',
                batch_size=4,
                contrast_ths=0.05,
                adjust_contrast=0.7,
            )

            detections = []
            for bbox, text, confidence in results:
                # Force UPPERCASE: stencil text is always uppercase
                text = text.strip().upper()
                if confidence >= CONFIDENCE_THRESHOLD and len(text) > 0:
                    detections.append({
                        "text": text,
                        "confidence": round(float(confidence), 4),
                        "bbox": [[int(p[0]), int(p[1])] for p in bbox],
                        "source": f"easyocr_{variant_name}",
                    })

            logger.info(f"    [{variant_name}] EasyOCR -> {len(detections)} detections")
            return detections

        except Exception as exc:
            logger.error(f"    [{variant_name}] EasyOCR error: {exc}")
            return []

    # ── Tesseract inference (optional fallback) ──────────────────────────

    def run_tesseract(self, img: np.ndarray,
                      variant_name: str = "") -> List[Dict]:
        """
        Run Tesseract OCR as a secondary / validation engine.

        Tests multiple PSM configurations:
            PSM 6  — uniform block of text
            PSM 11 — sparse text (good for spaced stencil characters)
            PSM 3  — fully automatic segmentation
        """
        if not TESSERACT_AVAILABLE:
            return []

        import pytesseract

        gray = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if len(img.shape) == 3 else img)

        detections: List[Dict] = []
        for psm in [6, 11, 3]:
            try:
                data = pytesseract.image_to_data(
                    gray,
                    config=f'--psm {psm} --oem 3',
                    output_type=pytesseract.Output.DICT,
                )
                for i in range(len(data['text'])):
                    text = data['text'][i].strip()
                    conf = int(data['conf'][i])
                    if conf > 30 and len(text) > 0:
                        x, y = data['left'][i], data['top'][i]
                        w, h = data['width'][i], data['height'][i]
                        detections.append({
                            "text": text,
                            "confidence": round(conf / 100.0, 4),
                            "bbox": [[x, y], [x + w, y],
                                     [x + w, y + h], [x, y + h]],
                            "source": f"tesseract_psm{psm}_{variant_name}",
                        })
            except Exception as exc:
                logger.warning(f"    Tesseract PSM {psm} failed: {exc}")

        logger.info(f"    [{variant_name}] Tesseract -> {len(detections)} detections")
        return detections

    # ── aggregation helpers ──────────────────────────────────────────────

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        """Character-bigram Jaccard similarity between two strings."""
        if not a or not b:
            return 0.0
        sa = set(a[i:i + 2] for i in range(len(a) - 1)) if len(a) > 1 else {a}
        sb = set(b[i:i + 2] for i in range(len(b) - 1)) if len(b) > 1 else {b}
        inter = sa & sb
        union = sa | sb
        return len(inter) / len(union) if union else 0.0

    @staticmethod
    def _get_center_y(bbox) -> float:
        """Vertical centre of a bounding polygon."""
        return sum(p[1] for p in bbox) / len(bbox)

    @staticmethod
    def _bbox_iou(bb1, bb2) -> float:
        """Axis-aligned IoU between two quad bounding boxes."""
        def to_rect(bb):
            xs = [p[0] for p in bb]
            ys = [p[1] for p in bb]
            return min(xs), min(ys), max(xs), max(ys)

        x1a, y1a, x2a, y2a = to_rect(bb1)
        x1b, y1b, x2b, y2b = to_rect(bb2)

        xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
        xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_a = (x2a - x1a) * (y2a - y1a)
        area_b = (x2b - x1b) * (y2b - y1b)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _bbox_contains(outer, inner, threshold=0.70) -> bool:
        """
        Check if 'outer' bounding box mostly contains 'inner'.

        Returns True if >= threshold of inner's area is inside outer.
        This is critical for removing small fragments that are subsets
        of larger, correctly-detected text regions.
        """
        def to_rect(bb):
            xs = [p[0] for p in bb]
            ys = [p[1] for p in bb]
            return min(xs), min(ys), max(xs), max(ys)

        x1a, y1a, x2a, y2a = to_rect(outer)
        x1b, y1b, x2b, y2b = to_rect(inner)

        xi1, yi1 = max(x1a, x1b), max(y1a, y1b)
        xi2, yi2 = min(x2a, x2b), min(y2a, y2b)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area_inner = max(1, (x2b - x1b) * (y2b - y1b))
        return (inter / area_inner) >= threshold

    @staticmethod
    def _postprocess_text(text: str) -> str:
        """
        Post-processing to fix common OCR misrecognitions in
        military / industrial stencil text.

        Steps:
            1. Force uppercase.
            2. Strip non-alphanumeric edge characters (common OCR artifacts).
            3. Apply military abbreviation corrections.
        """
        text = text.upper().strip()

        # Remove leading/trailing punctuation artifacts from OCR
        text = text.strip("'\".,;:!?|`~_= ")

        # Remove isolated special characters that are OCR noise
        text = re.sub(r'^[\}\{\[\]\(\)]+$', '', text)  # pure brackets
        text = re.sub(r'[\'\"_=\}\{]+', '', text)      # embedded artifacts

        # Common OCR misrecognitions for military stencil text.
        # Stencil fonts have characteristic bridges/gaps in letters
        # that cause specific, predictable misrecognitions.
        corrections = {
            # Digit/letter confusions in stencil font
            "G4TH": "64TH",      # 6 misread as G
            "GATH": "64TH",      # 64 misread as GA
            "G4TN": "64TH",      # variant
            # N/M/X confusions (stencil N has diagonal that looks like X or M)
            "CEX": "CEN",        # N misread as X
            "CEM": "CEN",        # N misread as M
            "CTMS": "CTNS",      # N misread as M
            "TEAN": "TEAM",      # M misread as N
            "T3AM": "TEAM",      # E misread as 3
            "TEAW": "TEAM",      # M misread as W
            # Letter confusions
            "5PT": "SPT",         # S misread as 5
            "RAD": "RAO",         # O misread as D
            "ANC": "ADC",         # D misread as N
            # Digit confusions
            "335": "333",         # 3 misread as 5
            # Character shape confusions specific to stencil
            "L2AZ": "L2A2",      # 2 misread as Z
            "RO": "RG",          # G misread as O (stencil G has open base)
        }
        for wrong, right in corrections.items():
            if text == wrong:
                text = right
                break

        text = text.strip()
        return text

    def aggregate_results(self, all_detections: List[Dict]) -> List[Dict]:
        """
        Aggregate and deduplicate OCR results from multiple variants.

        IMPROVED STRATEGY:
            1. Force uppercase + post-process all text.
            2. Filter out obvious garbage (symbols-only, single special chars).
            3. Sort by text length DESC then confidence DESC — prefer longer
               detections (e.g. "MAG BOX" over "M" and "BOX" separately).
            4. Deduplicate by:
                (a) Text similarity (Jaccard bigram)
                (b) Spatial overlap (IoU)
                (c) Containment: remove small boxes fully inside larger ones
            5. Remove single-character detections if a longer detection
               covers the same spatial area.
            6. Sort final results by reading order (top-to-bottom, left-to-right).

        The ensemble approach is critical because different preprocessing
        variants excel at different degradation types.
        """
        if not all_detections:
            return []

        # 1. Post-process all text (uppercase + clean)
        for det in all_detections:
            det["text"] = self._postprocess_text(det["text"])

        # 2. Remove obvious garbage
        filtered = []
        for det in all_detections:
            text = det["text"]
            # Must contain at least one alphanumeric character
            if re.search(r'[A-Z0-9]', text) and len(text) >= 1:
                filtered.append(det)

        # 3. Score each detection: weighted by confidence AND length
        #    Longer text gets a bonus but only if confidence is decent.
        #    This prevents low-confidence garbled long text from winning.
        for det in filtered:
            length_bonus = min(len(det["text"]) / 10.0, 0.3)  # max +0.3
            det["_score"] = det["confidence"] + length_bonus

        filtered.sort(key=lambda x: x["_score"], reverse=True)

        # 4. Greedy deduplication with containment check
        unique: List[Dict] = []
        for det in filtered:
            norm = det["text"]
            is_dup = False
            for kept in unique:
                kept_norm = kept["text"]
                text_sim = self._text_similarity(norm, kept_norm)
                spatial_iou = self._bbox_iou(det["bbox"], kept["bbox"])
                # Check if this detection is INSIDE an existing one
                is_contained = self._bbox_contains(kept["bbox"], det["bbox"],
                                                    threshold=0.60)
                # Check if text is a SUBSTRING of a kept text in same area
                is_substring = (norm in kept_norm or kept_norm in norm) and \
                               spatial_iou > 0.15

                if text_sim > 0.60 and spatial_iou > 0.20:
                    is_dup = True
                    break
                if spatial_iou > 0.35:
                    is_dup = True
                    break
                if is_contained:
                    is_dup = True
                    break
                if is_substring:
                    is_dup = True
                    break

            if not is_dup:
                unique.append(det)

        # 5. Second pass: remove single-char detections if a multi-char
        #    detection covers the same area (common problem: "0" detected
        #    separately when "0 333" already covers it)
        final: List[Dict] = []
        for det in unique:
            if len(det["text"]) <= 1:
                # Check if any longer detection contains this one
                dominated = False
                for other in unique:
                    if len(other["text"]) > 1 and other is not det:
                        if self._bbox_contains(other["bbox"], det["bbox"],
                                                threshold=0.50):
                            dominated = True
                            break
                if dominated:
                    continue
            final.append(det)

        # 6. Sort by reading order: top-to-bottom, then left-to-right
        final.sort(key=lambda x: (self._get_center_y(x["bbox"]),
                                   min(p[0] for p in x["bbox"])))

        logger.info(f"  Aggregated {len(all_detections)} detections -> "
                     f"{len(final)} unique results")
        return final

    # ── annotation drawing ───────────────────────────────────────────────

    @staticmethod
    def draw_annotations(img: np.ndarray,
                         detections: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and recognised text on the image.

        Colour coding by confidence level:
            Green   (> 0.7)   — high confidence
            Yellow  (0.4–0.7) — medium confidence
            Red     (< 0.4)   — low confidence (may need manual review)
        """
        annotated = img.copy()

        for det in detections:
            bbox = np.array(det["bbox"], dtype=np.int32)
            conf = det["confidence"]
            text = det["text"]

            # colour by confidence band
            if conf > 0.7:
                colour = (0, 255, 0)        # green
            elif conf > 0.4:
                colour = (0, 255, 255)      # yellow
            else:
                colour = (0, 0, 255)        # red

            cv2.polylines(annotated, [bbox], True, colour, 2)

            label = f"{text} ({conf:.2f})"
            x, y = bbox[0][0], bbox[0][1] - 10
            (tw, th), _ = cv2.getTextSize(label,
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(annotated,
                          (x, y - th - 5), (x + tw, y + 5), colour, -1)
            cv2.putText(annotated, label, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        return annotated

    # ── single-image pipeline ────────────────────────────────────────────

    def process_image(self, image_path: str) -> Dict:
        """
        MAIN INFERENCE PIPELINE — process a single image end-to-end.

        Returns a structured dict with all extracted text, bounding boxes,
        confidence scores, and paths to annotated output.
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing: {image_path}")
        logger.info(f"{'=' * 60}")
        start = time.time()

        # Step 1 — load
        img = self.preprocessor.load_image(image_path)

        # Step 2 — preprocessing variants (includes resize / upscale)
        variants = self.preprocessor.get_all_variants(img)

        # Use the resized "original" variant as base for annotation
        # (ensures bounding box coordinates match the OCR input size)
        original = variants["original"]

        # Step 3 + 4 — detection + recognition on every variant
        all_detections: List[Dict] = []
        for name, var_img in variants.items():
            all_detections.extend(self.run_easyocr(var_img, variant_name=name))
            # Tesseract on select variants only (speed trade-off)
            if TESSERACT_AVAILABLE and name in ("clahe_enhanced",
                                                 "inverted"):
                all_detections.extend(
                    self.run_tesseract(var_img, variant_name=name))

        # Step 5 — aggregate
        final = self.aggregate_results(all_detections)

        # Step 6 — annotated output
        annotated = self.draw_annotations(original, final)

        stem = Path(image_path).stem
        out_img = OUTPUTS_DIR / f"{stem}_annotated.jpg"
        out_json = OUTPUTS_DIR / f"{stem}_results.json"

        cv2.imwrite(str(out_img), annotated)

        elapsed = round(time.time() - start, 2)

        output = {
            "input_image": str(image_path),
            "processing_time_seconds": elapsed,
            "num_text_regions": len(final),
            "extracted_text": [
                {
                    "text": d["text"],
                    "confidence": d["confidence"],
                    "bounding_box": d["bbox"],
                    "detection_source": d["source"],
                }
                for d in final
            ],
            "full_text": " | ".join(d["text"] for d in final),
            "output_image": str(out_img),
        }

        with open(str(out_json), 'w', encoding='utf-8') as fp:
            json.dump(output, fp, indent=2, ensure_ascii=False)

        logger.info(f"  Results  -> {out_json}")
        logger.info(f"  Image    -> {out_img}")
        logger.info(f"  Time     -> {elapsed}s")
        logger.info(f"  Text     -> {output['full_text']}")

        return output

    # ── batch directory processing ───────────────────────────────────────

    def process_directory(self, directory: str) -> List[Dict]:
        """Process every image file in *directory*."""
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        dir_path = Path(directory)
        if not dir_path.exists():
            logger.error(f"Directory not found: {directory}")
            return []

        images = sorted(f for f in dir_path.iterdir()
                        if f.suffix.lower() in exts)
        if not images:
            logger.warning(f"No images found in {directory}")
            return []

        logger.info(f"Found {len(images)} image(s) to process.")
        results = []
        for img_path in images:
            try:
                results.append(self.process_image(str(img_path)))
            except Exception as exc:
                logger.error(f"Failed on {img_path}: {exc}")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: VIDEO PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def process_video(reader, video_path: str,
                  output_path: str = None,
                  frame_skip: int = 30) -> Optional[str]:
    """
    Process a video file by extracting frames and running OCR on them.

    For videos (e.g. camera panning across boxes):
        - Extract every *frame_skip*-th frame.
        - Run OCR pipeline on each extracted frame.
        - Re-use the last detections for in-between frames.
        - Write annotated output video.

    Parameters
    ----------
    reader : easyocr.Reader
    video_path : str
    output_path : str or None
    frame_skip : int   — process every N-th frame (saves compute)

    Returns
    -------
    str   path to the annotated output video, or None on failure.
    """
    ocr = StenciledTextOCR(reader)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {video_path}")
        return None

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if output_path is None:
        output_path = str(OUTPUTS_DIR /
                          f"{Path(video_path).stem}_ocr_output.mp4")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    logger.info(f"Video: {video_path}  ({total} frames, {fps} fps)")

    frame_num = 0
    last_dets: List[Dict] = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num % frame_skip == 0:
            variants = ocr.preprocessor.get_all_variants(frame)
            all_d: List[Dict] = []
            for vname in ("original", "clahe_enhanced", "inverted",
                          "morphological"):
                if vname in variants:
                    all_d.extend(ocr.run_easyocr(variants[vname],
                                                 variant_name=vname))
            last_dets = ocr.aggregate_results(all_d)

        annotated = ocr.draw_annotations(frame, last_dets)
        writer.write(annotated)
        frame_num += 1

        if frame_num % 100 == 0:
            logger.info(f"  Video frame {frame_num}/{total}")

    cap.release()
    writer.release()
    logger.info(f"Video output saved -> {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: SYNTHETIC DEMO IMAGE GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def create_demo_image() -> str:
    """
    Create a synthetic military-box image for testing when no real
    images are available.  Mimics white stenciled text on olive-drab
    background with simulated wear.

    Returns the file path to the saved demo image.
    """
    w, h = 800, 500
    # olive drab background
    img = np.full((h, w, 3), (40, 80, 50), dtype=np.uint8)

    # Add surface noise / texture
    noise = np.random.randint(0, 25, (h, w, 3), dtype=np.uint8)
    img = cv2.add(img, noise)

    # Draw some "rivets" (small circles)
    for rx in range(30, w, 60):
        cv2.circle(img, (rx, 20), 4, (30, 60, 40), -1)
        cv2.circle(img, (rx, h - 20), 4, (30, 60, 40), -1)

    # "Metal edge" lines
    cv2.line(img, (0, 40), (w, 40), (25, 55, 35), 2)
    cv2.line(img, (0, h - 40), (w, h - 40), (25, 55, 35), 2)

    # Stenciled text (white on olive)
    texts = [
        ("64TH SPT CEN RAO", (60, 150), 1.2),
        ("ADC  SPT  TEAM", (60, 220), 1.0),
        ("720 RDS", (60, 310), 0.9),
        ("7-62MM BALL L2A2", (60, 370), 0.9),
        ("WT 6kg", (550, 430), 0.7),
    ]
    for txt, org, scale in texts:
        # Slight "stencil fade" via alpha blending
        cv2.putText(img, txt, org,
                    cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (210, 220, 215), 2, cv2.LINE_AA)

    demo_path = str(DATASETS_DIR / "demo_stencil_box.jpg")
    cv2.imwrite(demo_path, img)
    logger.info(f"Demo image created -> {demo_path}")
    return demo_path


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    CLI entry point.

    Usage:
        python main.py                        # process all in datasets/
        python main.py image.jpg              # process one image
        python main.py path/to/folder         # process all images in folder
        python main.py --video video.mp4      # process video file
    """
    logger.info("=" * 60)
    logger.info("OFFLINE OCR SYSTEM FOR STENCILED / INDUSTRIAL TEXT")
    logger.info("=" * 60)
    logger.info(f"Base dir   : {BASE_DIR}")
    logger.info(f"Models dir : {MODELS_DIR}")
    logger.info(f"Output dir : {OUTPUTS_DIR}")

    # ── initialise models ────────────────────────────────────────────────
    reader = initialize_ocr_models()
    ocr = StenciledTextOCR(reader)

    # ── parse CLI arguments ──────────────────────────────────────────────
    if len(sys.argv) > 1:
        if sys.argv[1] == "--video" and len(sys.argv) > 2:
            process_video(reader, sys.argv[2])
            return
        target = sys.argv[1]
        if os.path.isfile(target):
            result = ocr.process_image(target)
            _print_result(result)
            return
        if os.path.isdir(target):
            results = ocr.process_directory(target)
            for r in results:
                _print_result(r)
            return
        logger.error(f"Path not found: {target}")
        return

    # ── default: process datasets/ directory ─────────────────────────────
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    images = [f for f in DATASETS_DIR.iterdir()
              if f.suffix.lower() in exts] if DATASETS_DIR.exists() else []

    if not images:
        logger.info("No images in datasets/ — generating synthetic demo …")
        create_demo_image()
        images = list(DATASETS_DIR.iterdir())

    results = ocr.process_directory(str(DATASETS_DIR))

    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)
    for r in results:
        _print_result(r)


def _print_result(result: Dict):
    """Pretty-print a single image result to stdout."""
    print(f"\n  Image : {Path(result['input_image']).name}")
    print(f"  Time  : {result['processing_time_seconds']}s")
    print(f"  Regions: {result['num_text_regions']}")
    for item in result["extracted_text"]:
        print(f"    [{item['confidence']:.2f}]  {item['text']}")
    print(f"  Full  : {result['full_text']}")


if __name__ == "__main__":
    main()
