"""
app.py
Main Streamlit application for the Real-Time Traffic Violation Detection System.

Key design decisions to prevent StreamlitDuplicateElementKey:
  - Every widget key = f"{prefix}_{row_index}_{challan_id_slug}"
    (row_index prevents collision even if two records share an ID)
  - Records are deduplicated (by challan_id) before rendering
  - challan_id slug strips all non-alphanumeric chars for safe key use
  - edit_id stored in session_state uses the same slug
"""

import os
import sys
import re
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from utils.detection import ViolationDetector
from utils.database import (
    load_all_violations, clear_violations,
    load_issued_challans, clear_issued_challans,
    save_violation, update_violation_in_review,
    remove_from_review, issue_challan,
)
from utils.screenshot import save_screenshot
from utils.challan import FINE_SCHEDULE

# ─────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Violation Detection",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
    background: #0a0e1a;
    color: #c8d8e8;
}
.stApp { background: #0a0e1a; }

.metric-box {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 16px;
    text-align: center;
}
.metric-box .num  { font-size: 36px; font-weight: 700; color: #e94560; }
.metric-box .lbl  { font-size: 13px; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; }
.status-online  { color: #22c55e !important; }
.status-offline { color: #e94560 !important; }

div[data-testid="stForm"] {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────

def parse_fine(f):
    try:
        return int(str(f).replace(',', '').strip())
    except Exception:
        return 0


def safe_key(prefix: str, row_idx: int, challan_id: str) -> str:
    """
    Build a Streamlit widget key that is guaranteed unique.
    Uses row_idx (loop position) + sanitised challan_id so that even
    if the same challan_id appears twice in the CSV the keys differ.
    """
    slug = re.sub(r"[^A-Za-z0-9]", "_", str(challan_id))
    return f"{prefix}_{row_idx}_{slug}"


def dedupe_records(records: list) -> list:
    """
    Remove duplicate challan_id rows, keeping the last occurrence.
    Also filters out rows with blank challan_id.
    """
    seen: dict = {}
    for rec in records:
        cid = rec.get("challan_id", "").strip()
        if cid:
            seen[cid] = rec
    return list(seen.values())


# ─────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state["running"] = False
if "edit_key" not in st.session_state:
    # We store "rowIdx_challanIdSlug" instead of bare challan_id
    st.session_state["edit_key"] = None

_BASE = os.path.dirname(__file__)
HELMET_PATH = os.path.join(_BASE, "models", "helmet_detector.pt")
PLATE_PATH  = os.path.join(_BASE, "models", "plate_detector.pt")

VIOLATION_OPTIONS = ["No Helmet", "Triple Riding", "No Helmet + Triple Riding"]

# ─────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚔 TrafficEye AI")
    st.markdown("**Real-Time Violation Detection**")
    st.markdown("---")

    st.markdown("### 🔧 Model Status")
    st.markdown("🟢 **Helmet Model:** Active" if os.path.exists(HELMET_PATH) else "🟡 **Helmet Model:** Demo Mode")
    st.markdown("🟢 **Plate OCR:** Active"    if os.path.exists(PLATE_PATH)  else "🟡 **Plate OCR:** Fallback Mode")

    st.markdown("---")
    st.markdown("### Fine Rules")
    st.markdown("""
| Violation | Fine |
|-----------|------|
| No Helmet | ₹500 |
| Triple Riding | ₹1000 |
| Both | ₹1500 |
    """)

    st.markdown("---")
    st.markdown("### Controls")
    col_play, col_stop = st.columns(2)
    with col_play:
        if st.button("▶ Start Camera", key="btn_start", use_container_width=True):
            st.session_state["running"] = True
            st.rerun()
    with col_stop:
        if st.button("⏹ Stop Camera", key="btn_stop", use_container_width=True):
            st.session_state["running"] = False
            st.rerun()

    st.markdown("---")
    if st.button("🗑 Clear Review Queue", key="btn_clear_review", use_container_width=True):
        clear_violations()
        st.session_state["edit_key"] = None
        st.rerun()
    if st.button("🗑 Clear Challans DB", key="btn_clear_db", use_container_width=True):
        clear_issued_challans()
        st.rerun()

# ─────────────────────────────────────────────────────────
# Header & Metrics
# ─────────────────────────────────────────────────────────
st.markdown("# 🚔 TrafficEye AI — Violation Detection System")

all_records    = dedupe_records(load_all_violations())
issued_records = dedupe_records(load_issued_challans())
total_fines    = sum(parse_fine(r.get("fine_amount", 0)) for r in issued_records)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""<div class="metric-box">
        <div class="num">{len(all_records)}</div>
        <div class="lbl">In Review Queue</div>
    </div>""", unsafe_allow_html=True)
with m2:
    st.markdown(f"""<div class="metric-box">
        <div class="num">{len(issued_records)}</div>
        <div class="lbl">Challans Raised</div>
    </div>""", unsafe_allow_html=True)
with m3:
    st.markdown(f"""<div class="metric-box">
        <div class="num">₹{total_fines:,}</div>
        <div class="lbl">Total Fines Issued</div>
    </div>""", unsafe_allow_html=True)
with m4:
    sc   = "status-online"  if st.session_state["running"] else "status-offline"
    stxt = "ONLINE"         if st.session_state["running"] else "OFFLINE"
    st.markdown(f"""<div class="metric-box">
        <div class="num {sc}">{stxt}</div>
        <div class="lbl">System Status</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# Camera Feed + Live Panel
# ─────────────────────────────────────────────────────────
col_feed, col_panel = st.columns([3, 2], gap="medium")
feed_placeholder    = col_feed.empty()
panel_placeholder   = col_panel.empty()


def update_live_panel():
    with panel_placeholder.container():
        st.markdown("### 📋 Latest Detections")
        records = dedupe_records(load_all_violations())
        if records:
            df = pd.DataFrame(records)[["challan_id", "vehicle_number", "violation_type", "fine_amount", "time"]]
            df.columns = ["ID", "Vehicle", "Violation", "Fine (₹)", "Time"]
            st.dataframe(df.tail(8).iloc[::-1], use_container_width=True, height=350)
        else:
            st.info("No violations in review queue.")


update_live_panel()

# ─────────────────────────────────────────────────────────
# Live Camera Loop
# ─────────────────────────────────────────────────────────
if st.session_state["running"]:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        feed_placeholder.error("❌ Webcam Not Found. Please ensure webcam is connected.")
        st.session_state["running"] = False
    else:
        detector = ViolationDetector(conf_thresh=0.45)
        while cap.isOpened() and st.session_state["running"]:
            ret, frame = cap.read()
            if not ret:
                break
            result = detector.process_frame(frame)
            display_frame = result["annotated_frame"]
            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            feed_placeholder.image(rgb, channels="RGB", use_container_width=True)

            if result.get("violation_logged"):
                for v in result["violations"]:
                    img_path = save_screenshot(display_frame)
                    save_violation(
                        v.get("vehicle_number", "Plate Not Detected"),
                        v["violation_types"],
                        v["fine"],
                        img_path,
                    )
                update_live_panel()
        cap.release()
else:
    feed_placeholder.markdown("""
        <div style="background:#111827;border:2px dashed #1e3a5f;
                    border-radius:12px;padding:60px;text-align:center;color:#475569;">
            <div style="font-size:64px;">📷</div>
            <div style="font-size:20px;font-weight:700;color:#c8d8e8;margin-top:16px;">
                Camera Feed Offline
            </div>
            <div style="font-size:14px;color:#94a3b8;margin-top:8px;">
                Press <b>▶ Start Camera</b> in the sidebar to begin
            </div>
        </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# REVIEW QUEUE  — Edit / Raise Challan / Decline
# Each widget key = safe_key(prefix, row_index, challan_id)
# so even duplicate challan IDs never produce duplicate Streamlit keys.
# ═══════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🔍 Violation Review Queue")
st.caption("Review AI-detected violations. Edit any fields if OCR was incorrect, then Raise or Decline the challan.")

review_records = dedupe_records(load_all_violations())

if not review_records:
    st.info("✅ No violations pending review.")
else:
    for row_idx, rec in enumerate(review_records):
        cid      = rec.get("challan_id", f"UNK-{row_idx}")
        row_slug = re.sub(r"[^A-Za-z0-9]", "_", cid)
        # Composite edit key: rowIdx + slug  → always unique in this render pass
        this_edit_key = f"{row_idx}_{row_slug}"
        is_editing    = st.session_state.get("edit_key") == this_edit_key

        with st.container():
            # ── Info row ────────────────────────────────────
            hc1, hc2, hc3 = st.columns([2, 3, 2])
            with hc1:
                st.markdown(f"**{cid}**")
            with hc2:
                st.markdown(
                    f"🚗 `{rec.get('vehicle_number','')}` &nbsp;|&nbsp; "
                    f"{rec.get('violation_type','')} &nbsp;|&nbsp; ₹{rec.get('fine_amount','')}",
                    unsafe_allow_html=True,
                )
            with hc3:
                st.markdown(f"🕐 {rec.get('date','')} {rec.get('time','')}")

            # ── Screenshot thumbnail ─────────────────────────
            img_raw   = rec.get("screenshot_path", "")
            img_norm  = img_raw.replace("\\", "/")
            local_img = os.path.join(_BASE, "screenshots", os.path.basename(img_norm))
            if os.path.exists(local_img):
                st.image(local_img, width=280)
            elif os.path.exists(img_norm):
                st.image(img_norm, width=280)

            # ── Action buttons ───────────────────────────────
            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                if st.button("✏️ Edit",
                             key=safe_key("edit", row_idx, cid)):
                    st.session_state["edit_key"] = None if is_editing else this_edit_key
                    st.rerun()
            with bc2:
                if st.button("✅ Raise Challan",
                             key=safe_key("raise", row_idx, cid),
                             type="primary"):
                    issue_challan(rec)
                    remove_from_review(cid)
                    st.session_state["edit_key"] = None
                    st.success(f"✅ Challan {cid} raised and saved to database.")
                    st.rerun()
            with bc3:
                if st.button("❌ Decline",
                             key=safe_key("decline", row_idx, cid)):
                    remove_from_review(cid)
                    st.session_state["edit_key"] = None
                    st.warning(f"🗑 Challan {cid} declined and permanently deleted.")
                    st.rerun()

            # ── Inline edit form ─────────────────────────────
            if is_editing:
                with st.form(key=safe_key("form", row_idx, cid)):
                    st.markdown(f"**✏️ Editing — {cid}**")
                    fc1, fc2, fc3 = st.columns([2, 2, 1])

                    with fc1:
                        new_plate = st.text_input(
                            "Vehicle / Plate Number",
                            value=rec.get("vehicle_number", ""),
                            key=safe_key("plate", row_idx, cid),
                        )
                    with fc2:
                        cur_vtype   = rec.get("violation_type", "")
                        default_idx = VIOLATION_OPTIONS.index(cur_vtype) if cur_vtype in VIOLATION_OPTIONS else 0
                        new_vtype   = st.selectbox(
                            "Violation Type",
                            options=VIOLATION_OPTIONS,
                            index=default_idx,
                            key=safe_key("vtype", row_idx, cid),
                        )
                    with fc3:
                        if new_vtype == "No Helmet + Triple Riding":
                            auto_fine = FINE_SCHEDULE.get("No Helmet", 0) + FINE_SCHEDULE.get("Triple Riding", 0)
                        else:
                            auto_fine = FINE_SCHEDULE.get(new_vtype, 0)

                        stored_fine = rec.get("fine_amount", auto_fine)
                        try:
                            stored_fine = int(str(stored_fine).replace(",", "").strip())
                        except Exception:
                            stored_fine = auto_fine

                        new_fine = st.number_input(
                            "Fine Amount (₹)",
                            min_value=0,
                            max_value=100_000,
                            value=stored_fine,
                            step=100,
                            key=safe_key("fine", row_idx, cid),
                        )

                    sv_col, cn_col = st.columns(2)
                    with sv_col:
                        submitted = st.form_submit_button(
                            "💾 Save Changes", type="primary", use_container_width=True
                        )
                    with cn_col:
                        cancelled = st.form_submit_button("Cancel", use_container_width=True)

                    if submitted:
                        update_violation_in_review(cid, new_plate, new_vtype, new_fine)
                        st.session_state["edit_key"] = None
                        st.success("✅ Record updated.")
                        st.rerun()
                    if cancelled:
                        st.session_state["edit_key"] = None
                        st.rerun()

            st.markdown("<hr style='border-color:#1e3a5f;margin:8px 0;'>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# ISSUED CHALLANS DATABASE
# ═══════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🗂️ Issued Challans Database")
st.caption("All officially raised challans. Permanent records — read only.")

issued = dedupe_records(load_issued_challans())
if not issued:
    st.info("No challans issued yet.")
else:
    df_issued = pd.DataFrame(issued)
    col_map = {
        "challan_id":     "Challan ID",
        "vehicle_number": "Vehicle Number",
        "violation_type": "Violation",
        "fine_amount":    "Fine (₹)",
        "date":           "Date",
        "time":           "Time",
        "challan_status": "Status",
    }
    display_cols = [c for c in col_map if c in df_issued.columns]
    df_display   = df_issued[display_cols].rename(columns=col_map)

    st.dataframe(
        df_display.iloc[::-1],
        use_container_width=True,
        height=min(60 + 35 * len(df_display), 600),
        column_config={
            "Fine (₹)": st.column_config.NumberColumn(format="₹%d"),
            "Status":   st.column_config.TextColumn(),
        },
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        st.metric("Total Challans Raised", len(issued))
    with s2:
        st.metric("Total Fines", f"₹{sum(parse_fine(r.get('fine_amount', 0)) for r in issued):,}")
    with s3:
        st.metric("Unique Vehicles", len(set(r.get('vehicle_number', '') for r in issued)))
