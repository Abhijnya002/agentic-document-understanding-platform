from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import io

from PIL import Image
import pytesseract


@dataclass
class OCREngine:
    """Simple OCR engine wrapper.

    In production you might swap this for a cloud OCR API or a multimodal model.
    """

    lang: str = "eng"

    def run_ocr(self, input_path: str, input_bytes: Optional[bytes] = None) -> str:
        if input_bytes is not None:
            image = Image.open(io.BytesIO(input_bytes))  # type: ignore[name-defined]
        else:
            image = Image.open(input_path)
        text = pytesseract.image_to_string(image, lang=self.lang)
        return text.strip()

