#!/usr/bin/env python3
"""Shared Engine-A renderer: HTML5 + pure SVG + CSS -> Headless Chrome vector PDF + 450 DPI RGB PNG.

Uses system Google Chrome (--headless=new --print-to-pdf) + PyMuPDF (fitz) for exact 1-page vector PDF
and 100%-parity 450 DPI RGB PNG rasterization without requiring Playwright.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict

import pymupdf as fitz
from PIL import Image

WORK_DIR = Path(__file__).resolve().parents[2]
FIG_MASTER = WORK_DIR / "figure_scripts"
TOKENS_PATH = FIG_MASTER / "design_tokens.json"
FINAL_PRINT = WORK_DIR / "figures"
CHROME_BIN = os.environ.get("CHROME_BIN", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def load_tokens() -> Dict[str, Any]:
    return json.loads(TOKENS_PATH.read_text(encoding="utf-8"))


def render_html_to_print(
    html_content: str,
    stem: str,
    width_mm: float,
    height_mm: float,
    dpi: int = 450,
    html_out_dir: Path | None = None,
    print_out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Write HTML source, print exact-size vector PDF with Headless Chrome, and rasterize 450 DPI RGB PNG."""
    html_dir = html_out_dir or (FIG_MASTER / "scripts_conceptual" / "build_html")
    out_dir = print_out_dir or FINAL_PRINT
    html_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    html_path = html_dir / f"{stem}.html"
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"

    html_path.write_text(html_content, encoding="utf-8")

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Headless Chrome failed ({proc.returncode}): {proc.stderr}")

    doc = fitz.open(str(pdf_path))
    try:
        n_pages = len(doc)
        if n_pages != 1:
            raise RuntimeError(f"{stem}.pdf rendered {n_pages} pages (expected 1); check CSS @page box height!")
        page0 = doc[0]
        zoom = dpi / 72.0
        pix = page0.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img.save(str(png_path), format="PNG", dpi=(dpi, dpi), optimize=True)
        w_px, h_px = img.size
        pdf_rect = page0.rect
    finally:
        doc.close()

    return {
        "stem": stem,
        "html": str(html_path),
        "pdf": str(pdf_path),
        "png": str(png_path),
        "width_mm": width_mm,
        "height_mm": height_mm,
        "pdf_pt": [round(pdf_rect.width, 2), round(pdf_rect.height, 2)],
        "png_px": [w_px, h_px],
        "dpi": dpi,
    }
