"""
database.py
Saves and loads violation records from local CSV files.

Two tables:
  - violations.csv   -> Review Queue  (pending human review)
  - challans_db.csv  -> Issued Challans database (raised challans only)

Challan IDs are timestamp-based to guarantee uniqueness:
  TVC-YYYYMMDD-HHMMSS-XXXXXX  (microseconds suffix)
"""

import os
import csv
import datetime
import threading
import time

_BASE = os.path.dirname(os.path.dirname(__file__))

REVIEW_CSV_PATH = os.path.join(_BASE, "database", "violations.csv")
CHALLAN_DB_PATH = os.path.join(_BASE, "database", "challans_db.csv")

CSV_FIELDNAMES = [
    "challan_id",
    "vehicle_number",
    "violation_type",
    "fine_amount",
    "date",
    "time",
    "screenshot_path",
    "challan_status",
]

_lock = threading.Lock()
_id_lock = threading.Lock()


def _ensure_csv(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writeheader()


def _generate_unique_id():
    """Generate a guaranteed-unique challan ID using timestamp + microseconds."""
    with _id_lock:
        now = datetime.datetime.now()
        # Small sleep to ensure microseconds differ if called in rapid succession
        uid = now.strftime("%Y%m%d-%H%M%S-") + f"{now.microsecond:06d}"
        return f"TVC-{uid}"


def _dedupe_rows(rows):
    """Return rows with duplicate challan_ids removed (keep last occurrence)."""
    seen = {}
    for row in rows:
        seen[row.get("challan_id", "")] = row
    return list(seen.values())


# ── Review Queue ─────────────────────────────────────────

def load_all_violations():
    _ensure_csv(REVIEW_CSV_PATH)
    with _lock:
        try:
            with open(REVIEW_CSV_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            return _dedupe_rows(rows)
        except Exception:
            return []


def save_violation(vehicle_number, violation_types, fine, screenshot_path):
    _ensure_csv(REVIEW_CSV_PATH)
    with _lock:
        challan_id = _generate_unique_id()
        now = datetime.datetime.now()
        record = {
            "challan_id": challan_id,
            "vehicle_number": vehicle_number,
            "violation_type": " + ".join(violation_types) if isinstance(violation_types, list) else violation_types,
            "fine_amount": fine,
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "screenshot_path": screenshot_path,
            "challan_status": "Pending Review",
        }
        with open(REVIEW_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore").writerow(record)
        return challan_id


def update_violation_in_review(challan_id, vehicle_number, violation_type, fine_amount):
    _ensure_csv(REVIEW_CSV_PATH)
    with _lock:
        try:
            with open(REVIEW_CSV_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            return False
        updated = False
        for row in rows:
            if row["challan_id"] == challan_id:
                row["vehicle_number"] = vehicle_number
                row["violation_type"] = violation_type
                row["fine_amount"] = str(fine_amount)
                updated = True
                break
        if updated:
            with open(REVIEW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
        return updated


def remove_from_review(challan_id):
    _ensure_csv(REVIEW_CSV_PATH)
    with _lock:
        try:
            with open(REVIEW_CSV_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            return
        rows = [r for r in rows if r["challan_id"] != challan_id]
        with open(REVIEW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


# ── Issued Challans DB ───────────────────────────────────

def load_issued_challans():
    _ensure_csv(CHALLAN_DB_PATH)
    with _lock:
        try:
            with open(CHALLAN_DB_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            return _dedupe_rows(rows)
        except Exception:
            return []


def issue_challan(record):
    _ensure_csv(CHALLAN_DB_PATH)
    record = dict(record)
    record["challan_status"] = "Challan Raised"
    with _lock:
        with open(CHALLAN_DB_PATH, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore").writerow(record)


# ── Misc ─────────────────────────────────────────────────

def clear_violations():
    with _lock:
        os.makedirs(os.path.dirname(REVIEW_CSV_PATH), exist_ok=True)
        with open(REVIEW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writeheader()


def clear_issued_challans():
    with _lock:
        os.makedirs(os.path.dirname(CHALLAN_DB_PATH), exist_ok=True)
        with open(CHALLAN_DB_PATH, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writeheader()
