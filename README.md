# Part B: Offline OCR for Stenciled / Industrial Text

A fully offline OCR system that extracts stenciled or painted text from images of industrial and military-style boxes.

---

## Architecture

| Component | Details |
|-----------|---------|
| **Text Detection** | CRAFT (Character Region Awareness for Text detection) via EasyOCR |
| **Text Recognition** | CRNN (CNN + BiLSTM + CTC decoder) via EasyOCR |
| **Fallback Engine** | Tesseract OCR (optional, for ensemble cross-validation) |
| **Preprocessing** | 6 OpenCV variants (CLAHE, sharpen, morphological, colour isolation, inversion, original) |
| **UI** | Streamlit single-page app |
| **Internet Required?** | **No** — 100% offline after initial model download |

---

## Project Structure

```
Part B Offline OCR/
├── main.py                  # Main OCR script (fully documented)
├── app.py                   # Streamlit web app for visualisation
├── datasets/                # Place input images here
│   └── *.jpg / *.png
├── models/                  # EasyOCR model weights (auto-cached)
│   ├── craft_mlt_25k.pth
│   └── english_g2.pth
├── test_videos/             # Place input videos here (optional)
├── outputs/                 # OCR results (JSON + annotated images)
│   ├── *_results.json
│   └── *_annotated.jpg
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note**: Tesseract is optional. If not installed, the system uses EasyOCR only.

### 2. Run OCR on Images

Place your images in the `datasets/` folder, then:

```bash
python main.py
```

This processes all images in `datasets/` and outputs annotated images + JSON results to `outputs/`.

### 3. Run Streamlit App (Visual UI)

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser. Upload an image and see OCR results interactively.

---

## Output Format

For each input image, the system produces:

1. **`*_annotated.jpg`** — Original image with bounding boxes and detected text overlaid
2. **`*_results.json`** — Structured JSON with all detections:

```json
{
  "image": "demo_stencil_box.jpg",
  "detections": [
    {
      "text": "64TH SPT BN",
      "confidence": 0.87,
      "bbox": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],
      "source": "easyocr_clahe_enhanced"
    }
  ],
  "full_text": "64TH SPT BN | 720 RDS | 7.62MM BALL ..."
}
```

---

## Requirements

- Python 3.8+
- No GPU required (CPU inference works well)
- No internet required after first run (models are cached locally)
- See `requirements.txt` for full dependency list

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `UnicodeEncodeError` on Windows | Set `$env:PYTHONIOENCODING="utf-8"` before running |
| EasyOCR model download fails | Download `craft_mlt_25k.pth` and `english_g2.pth` manually to `models/` |
| Tesseract not found | Install from https://github.com/tesseract-ocr/tesseract or skip (EasyOCR still works) |
