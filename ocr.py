"""
ocr.py
Number plate OCR using EasyOCR (optional).
If EasyOCR or the plate model is absent, returns UNKNOWN safely.
"""

import re
import os
import cv2
import numpy as np

_reader = None
_EASYOCR_AVAILABLE = False

try:
    import easyocr as _easyocr_module
    _EASYOCR_AVAILABLE = True
except ImportError:
    pass


def _get_reader():
    global _reader
    if not _EASYOCR_AVAILABLE:
        return None
    if _reader is None:
        print("[INFO] Loading EasyOCR model …")
        _reader = _easyocr_module.Reader(["en"], gpu=False)
    return _reader


def preprocess_plate(roi: np.ndarray) -> np.ndarray:
    if roi is None or roi.size == 0:
        return roi
    target_h = 64
    scale = target_h / max(roi.shape[0], 1)
    new_w = max(1, int(roi.shape[1] * scale))
    roi   = cv2.resize(roi, (new_w, target_h), interpolation=cv2.INTER_CUBIC)
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray  = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k     = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def clean_plate_text(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())
    for pat in [
        r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{3,4}",
        r"[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}",
        r"[A-Z0-9]{6,12}",
    ]:
        m = re.search(pat, cleaned)
        if m:
            return m.group()
    return cleaned[:10] if cleaned else "UNKNOWN"


def extract_plate_number(frame: np.ndarray,
                          plate_box) -> tuple:
    """
    Returns (plate_text: str, roi: np.ndarray | None).
    Never raises — returns ("UNKNOWN", None) on any failure.
    """
    if plate_box is None:
        return ("UNKNOWN", None)

    try:
        x1, y1, x2, y2 = plate_box
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            return ("UNKNOWN", None)

        roi = frame[y1:y2, x1:x2].copy()
        processed = preprocess_plate(roi)

        reader = _get_reader()
        if reader is None:
            return ("UNKNOWN", roi)

        results = reader.readtext(processed, detail=1,
                                   paragraph=False, batch_size=4)
        if not results:
            return ("UNKNOWN", roi)

        raw_text  = " ".join(r[1] for r in results)
        plate_num = clean_plate_text(raw_text)
        return (plate_num, roi)

    except Exception as e:
        print(f"[OCR ERROR] {e}")
        return ("UNKNOWN", None)
