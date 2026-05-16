"""
demo_test.py
─────────────────────────────────────────────────────────
Run a quick end-to-end test of the violation pipeline
WITHOUT needing a real webcam.

Creates a synthetic frame with coloured rectangles to simulate:
  • A motorcycle bounding box
  • A driver bounding box (head region = skin colour → no helmet)
  • A second rider bounding box
  • A third rider bounding box  (triggers triple-riding)

Then exercises:
  ✓ OCR module (on a generated plate image)
  ✓ Database save (CSV)
  ✓ Screenshot save
  ✓ Challan PDF generation

Usage:
    python demo_test.py
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from utils.ocr        import extract_plate_number
from utils.database   import save_violation
from utils.challan    import generate_challan_pdf, build_challan_dict
from utils.screenshot import save_screenshot


# ─────────────────────────────────────────────────────────
# 1. Build a synthetic 720p frame
# ─────────────────────────────────────────────────────────
W, H = 1280, 720
frame = np.zeros((H, W, 3), dtype=np.uint8)
frame[:] = (30, 30, 40)          # dark background

# Draw road
cv2.rectangle(frame, (0, 400), (W, H), (60, 60, 60), -1)
# Lane markings
for x in range(0, W, 120):
    cv2.rectangle(frame, (x, 555), (x + 70, 565), (220, 220, 100), -1)

# ── Motorcycle (blue outline) ────────────────────────────
bx1, by1, bx2, by2 = 400, 250, 880, 650
cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 165, 0), 3)
cv2.putText(frame, "Motorcycle", (bx1 + 5, by1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

# ── Driver (skin-coloured head → no helmet) ─────────────
drv_x1, drv_y1, drv_x2, drv_y2 = 470, 260, 600, 580
cv2.rectangle(frame, (drv_x1, drv_y1), (drv_x2, drv_y2),
              (0, 0, 220), 2)    # red = violation
# Simulate skin-coloured head region
head_y2 = drv_y1 + int((drv_y2 - drv_y1) * 0.30)
cv2.rectangle(frame, (drv_x1 + 5, drv_y1 + 5),
              (drv_x2 - 5, head_y2),
              (80, 140, 200), -1)   # skin colour (BGR)
cv2.putText(frame, "Driver - NO HELMET", (drv_x1, drv_y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

# ── Pillion 1 ────────────────────────────────────────────
p1_x1, p1_y1, p1_x2, p1_y2 = 610, 280, 720, 570
cv2.rectangle(frame, (p1_x1, p1_y1), (p1_x2, p1_y2),
              (255, 165, 0), 2)
cv2.putText(frame, "Pillion 1", (p1_x1, p1_y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)

# ── Pillion 2  (triggers triple riding) ──────────────────
p2_x1, p2_y1, p2_x2, p2_y2 = 725, 295, 830, 565
cv2.rectangle(frame, (p2_x1, p2_y1), (p2_x2, p2_y2),
              (255, 165, 0), 2)
cv2.putText(frame, "Pillion 2", (p2_x1, p2_y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)

# ── Violation banner ─────────────────────────────────────
cv2.rectangle(frame, (bx1, by1 - 32), (bx2, by1),
              (0, 0, 200), -1)
cv2.putText(frame, "No Helmet | Triple Riding  ₹1500",
            (bx1 + 6, by1 - 10),
            cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)

# ── Number plate region (bottom of bike) ─────────────────
plate_box = [550, 610, 750, 645]
plate_roi = np.zeros((35, 200, 3), dtype=np.uint8)
plate_roi[:] = (255, 255, 240)   # cream background
cv2.putText(plate_roi, "MH 12 DE 1234", (10, 25),
            cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 2)
frame[610:645, 550:750] = plate_roi
cv2.rectangle(frame, (550, 610), (750, 645), (0, 255, 255), 2)


# ─────────────────────────────────────────────────────────
# 2. OCR on the synthetic plate
# ─────────────────────────────────────────────────────────
print("\n[TEST] Running OCR on synthetic plate …")
plate_number, plate_img = extract_plate_number(frame, plate_box)
print(f"  → Detected plate: {plate_number}")


# ─────────────────────────────────────────────────────────
# 3. Save screenshot
# ─────────────────────────────────────────────────────────
print("[TEST] Saving screenshot …")
challan_id_tmp = "TVC-0001"
violation_types = ["No Helmet", "Triple Riding"]
fine = 1500

shot_path = save_screenshot(
    frame, challan_id_tmp, plate_number,
    violation_types, plate_box)
print(f"  → Screenshot: {shot_path}")


# ─────────────────────────────────────────────────────────
# 4. Save to CSV database
# ─────────────────────────────────────────────────────────
print("[TEST] Saving violation to database …")
challan_id = save_violation(plate_number, violation_types,
                             fine, shot_path)
print(f"  → Challan ID: {challan_id}")


# ─────────────────────────────────────────────────────────
# 5. Generate PDF challan
# ─────────────────────────────────────────────────────────
print("[TEST] Generating PDF challan …")
try:
    pdf_path = generate_challan_pdf(
        challan_id, plate_number, violation_types,
        fine, shot_path)
    print(f"  → PDF saved: {pdf_path}")
except Exception as e:
    print(f"  [WARN] PDF generation error: {e}")


# ─────────────────────────────────────────────────────────
# 6. Summary
# ─────────────────────────────────────────────────────────
print("\n" + "="*50)
print("  DEMO TEST COMPLETE")
print("="*50)
challan_dict = build_challan_dict(challan_id, plate_number,
                                   violation_types, fine)
for k, v in challan_dict.items():
    print(f"  {k:<20}: {v}")
print("="*50)

# Display frame (comment out if running headless)
try:
    cv2.imshow("Demo Frame — Traffic Violation Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
except Exception:
    print("  (No GUI display — headless environment)")
