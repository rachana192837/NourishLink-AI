"""Local OCR fallback for scan-to-import (Tesseract, no network needed).

Free OpenRouter vision models are frequently rate-limited or unavailable.
When Tesseract is installed we can read a printed/screenshot donation list
locally in under a second and feed the same draft-row shape the vision
model returns. If Tesseract is missing, callers simply skip to the LLM or
manual entry.
"""
from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path

_WINDOWS_CANDIDATES = (
    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
)

_UNIT_WORDS = (
    r'kg|kgs|g|gm|gms|l|ltr|litre|litres|ml|pack|packs|packet|packets|'
    r'pc|pcs|piece|pieces|box|boxes|bottle|bottles|can|cans|bag|bags|dozen'
)

_HEADER_LINES = {
    'donation list', 'donation', 'donations', 'item', 'items', 'product',
    'products', 'qty', 'quantity', 'quantities', 'unit', 'units', 'total',
    'date', 'donor', 'name', 'received', 'donated', 'inventory',
}


def tesseract_command():
    """Path to the Tesseract binary, or None when it is not installed."""
    configured = os.environ.get('TESSERACT_CMD', '').strip()
    candidates = [configured] if configured else []
    candidates.extend([shutil.which('tesseract') or ''])
    candidates.extend(_WINDOWS_CANDIDATES)
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def available() -> bool:
    return tesseract_command() is not None


def extract_image_text(image_bytes: bytes) -> str:
    """Run Tesseract over the image bytes. Returns '' on any failure."""
    command = tesseract_command()
    if not command:
        return ''
    try:
        import pytesseract
        from PIL import Image, ImageOps

        pytesseract.pytesseract.tesseract_cmd = command
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        image = ImageOps.exif_transpose(image)
        if image.mode not in ('L', 'RGB'):
            image = image.convert('RGB')
        gray = ImageOps.grayscale(image)
        # Small screenshots read better upscaled a little.
        if gray.width < 1000:
            scale = max(2, min(4, 1000 // max(gray.width, 1)))
            gray = gray.resize(
                (gray.width * scale, gray.height * scale), Image.LANCZOS)
        gray = ImageOps.autocontrast(gray)
        return pytesseract.image_to_string(gray, config='--psm 6')
    except Exception:
        return ''


def _clean_line(line: str) -> str:
    line = line.replace('|', ' ').replace('—', ' ').replace('–', ' ')
    line = re.sub(r'^[\s\-\*\u2022\[\]\(\)\.]+', '', line)
    line = re.sub(r'\s+', ' ', line).strip()
    return line


def _parse_line(line: str, known_products):
    """Return (name, quantity, unit) parsed from one OCR line."""
    clean = line.strip()
    qty = 1
    unit = ''
    name = clean

    # "10 x Rice", "10x Rice"
    match = re.match(r'^(\d+)\s*[xX×]\s*(.+)$', clean)
    if match:
        qty, name = int(match.group(1)), match.group(2)
    else:
        # "Rice 10", "Rice x 10", "Rice - 10", "Rice: 10 kg"
        match = re.match(
            r'^(.+?)\s*(?:[xX×]|[-:–—=])?\s*(\d+)\s*(' + _UNIT_WORDS + r')?\s*$',
            clean, re.IGNORECASE)
        if match:
            name, qty = match.group(1), int(match.group(2))
            unit = match.group(3) or ''
        else:
            # "14 Wheat flour", "14 Wheat flour kg"
            match = re.match(
                r'^(\d+)\s+([A-Za-z][A-Za-z .\'&-]+?)(?:\s+('
                + _UNIT_WORDS + r'))?\s*$',
                clean, re.IGNORECASE)
            if match:
                qty, name = int(match.group(1)), match.group(2)
                unit = match.group(3) or ''
            else:
                # Known product name embedded in the line (e.g. with noise).
                lowered = clean.lower()
                for product in known_products:
                    if product.lower() in lowered:
                        name = product
                        rest = re.sub(re.escape(product), ' ', clean,
                                      flags=re.IGNORECASE)
                        numbers = re.findall(r'\d+', rest)
                        qty = int(numbers[0]) if numbers else 1
                        um = re.search(r'\b(' + _UNIT_WORDS + r')\b', rest,
                                       re.IGNORECASE)
                        unit = um.group(1) if um else ''
                        break

    name = re.sub(r'^[\s\-\*\u2022\.]+|[\s\-\*\u2022:]+$', '', name)
    name = re.sub(r'\s+', ' ', name).strip(' .:')
    return name or clean, qty, unit


def parse_ocr_text(text: str, known_products=None):
    """Turn raw OCR text lines into vision-compatible item dicts."""
    known = sorted(
        {str(p).strip() for p in (known_products or []) if str(p).strip()},
        key=len, reverse=True)
    items = []
    seen = set()
    for raw in (text or '').splitlines():
        line = _clean_line(raw)
        if not line or not re.search(r'[A-Za-z]', line):
            continue
        if line.lower().strip(' .:') in _HEADER_LINES:
            continue
        name, qty, unit = _parse_line(line, known)
        if not name or len(name) < 2 or not re.search(r'[A-Za-z]', name):
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        items.append({'name': name[:200], 'quantity': max(1, int(qty)),
                      'unit': str(unit or '')[:50]})
        if len(items) >= 40:
            break
    return items


def extract_items(image_bytes: bytes, known_products=None):
    """OCR an image and return items; [] when nothing readable."""
    text = extract_image_text(image_bytes)
    if not text.strip():
        return []
    return parse_ocr_text(text, known_products=known_products)
