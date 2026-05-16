"""
screenshot.py
Simple helper to save annotated frames as screenshots.
"""

import os
import cv2
import datetime

SCREENSHOT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "screenshots")

def save_screenshot(frame) -> str:
    """Save an image frame to the screenshots directory and return the path."""
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"violation_{timestamp}.jpg"
    path = os.path.join(SCREENSHOT_DIR, filename)
    
    try:
        cv2.imwrite(path, frame)
        return path
    except Exception:
        return ""
