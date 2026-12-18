"""
Image Spam Detection Module for ShieldAI.

IMPORTANT TRANSPARENCY NOTE:
This project does NOT include a pre-trained deep-learning CNN for image spam.
Rather than pretending an untrained neural network is an AI model, this module
performs transparent, rule-based visual heuristic analysis using Pillow and NumPy
(measuring promotional color intensity, high-contrast edge/text density,
binary QR/screenshot patterns, and banner aspect ratios).
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"PNG", "JPEG", "JPG", "WEBP", "GIF", "BMP"}
MAX_IMAGE_PIXELS = 25_000_000  # Guard against decompression bombs


def get_image_model_info() -> dict[str, Any]:
    """Return honest metadata describing the image analyzer."""
    return {
        "name": "Visual Heuristic Image Analyzer (Pillow + NumPy)",
        "is_trained_ml": False,
        "note": (
            "No trained deep-learning vision model is loaded. "
            "Images are evaluated using transparent visual heuristics "
            "(bright promotional color density, high-contrast text/edge density, "
            "QR/screenshot binary pixel patterns, and banner aspect ratio). "
            "Confidence is reported as a Heuristic Risk Score rather than AI model confidence."
        ),
    }


def _compute_visual_metrics(img: Image.Image) -> dict[str, float]:
    """Extract numeric visual features from a normalized RGB image."""
    # Resize large images to keep analysis fast and memory-safe
    resized = ImageOps.contain(img, (512, 512))
    rgb = np.asarray(resized, dtype=np.float32) / 255.0

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    # HSV-style saturation (0..1)
    saturation = np.where(max_c > 1e-5, delta / (max_c + 1e-5), 0.0)
    high_sat_ratio = float(np.mean(saturation > 0.65))

    # Warm urgency colors (bright red / orange / yellow common in scam banners)
    warm_urgent_mask = (r > 0.72) & (b < 0.35) & (saturation > 0.55)
    warm_urgent_ratio = float(np.mean(warm_urgent_mask))

    # Grayscale luminance and finite-difference edge density
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    grad_x = np.abs(np.diff(gray, axis=1))
    grad_y = np.abs(np.diff(gray, axis=0))
    edge_density = float(
        (np.mean(grad_x > 0.18) + np.mean(grad_y > 0.18)) / 2.0
    )

    # Near-binary pixel ratio (pure black/white typical of QR codes & text flyers)
    near_binary = (gray < 0.12) | (gray > 0.88)
    binary_ratio = float(np.mean(near_binary))

    return {
        "high_sat_ratio": high_sat_ratio,
        "warm_urgent_ratio": warm_urgent_ratio,
        "edge_density": edge_density,
        "binary_ratio": binary_ratio,
    }


def analyze_image(image_bytes: bytes, filename: str = "uploaded_image") -> dict[str, Any]:
    """
    Inspect an uploaded image using visual heuristics and classify as Spam or Not Spam.

    Args:
        image_bytes: Raw file bytes of the uploaded image.
        filename: Original filename for display/validation context.

    Returns:
        Dictionary with verdict ('Spam' or 'Not Spam'), heuristic risk score,
        visual signals, image metadata, and transparent disclaimer.
    """
    if not image_bytes:
        raise ValueError("The uploaded image file is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as probe:
            img_format = (probe.format or "").upper()
            width, height = probe.size
            if img_format not in ALLOWED_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{img_format or 'unknown'}'. "
                    "Please upload PNG, JPG, JPEG, WEBP, GIF, or BMP."
                )
            if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are invalid or too large.")
            probe.verify()

        with Image.open(BytesIO(image_bytes)) as img:
            transposed = ImageOps.exif_transpose(img) or img
            rgb_img = transposed.convert("RGB")
            width, height = rgb_img.size
            metrics = _compute_visual_metrics(rgb_img)

    except UnidentifiedImageError as exc:
        raise ValueError("Could not read image. Please upload a valid image file.") from exc
    except OSError as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    aspect_ratio = max(width / height, height / width)

    # Continuous weighted heuristic risk score (0.0 to 95.0).
    # Note: Normal phone/WhatsApp screenshots have clean white/dark backgrounds
    # and moderate text edges, so they stay well below the Spam threshold
    # unless paired with promotional urgency colors, extreme QR density, or banner shapes.
    edge_component = min(metrics["edge_density"] / 0.25, 1.0) * 20.0
    binary_component = max(metrics["binary_ratio"] - 0.35, 0.0) / 0.65 * 14.0
    warm_component = min(metrics["warm_urgent_ratio"] / 0.16, 1.0) * 34.0
    sat_component = min(metrics["high_sat_ratio"] / 0.35, 1.0) * 24.0
    aspect_component = 16.0 if aspect_ratio >= 3.0 else 0.0

    # Extra risk when text/graphic edges co-occur with bright promo/urgency colors or QR density
    promo_combo = (
        16.0
        if (
            metrics["edge_density"] >= 0.04
            and (metrics["warm_urgent_ratio"] >= 0.08 or metrics["high_sat_ratio"] >= 0.24)
        )
        else 0.0
    )
    qr_combo = 22.0 if (metrics["edge_density"] > 0.24 and metrics["binary_ratio"] > 0.80) else 0.0

    risk_score = 4.0 + edge_component + binary_component + warm_component + sat_component + aspect_component + promo_combo + qr_combo
    risk_score = round(min(max(risk_score, 4.0), 95.0), 1)

    signals: list[str] = []

    if metrics["edge_density"] > 0.14:
        signals.append(
            f"High sharp-edge / text-like graphic density ({metrics['edge_density']:.0%}), "
            "seen in dense text overlays, screenshots, or flyers"
        )
    elif metrics["edge_density"] >= 0.04:
        signals.append(f"Text/graphic contrast edges detected ({metrics['edge_density']:.0%})")

    if metrics["binary_ratio"] > 0.72:
        signals.append(
            f"Strong light/dark contrast dominance ({metrics['binary_ratio']:.0%}), "
            "common in screenshots, documents, or QR banners"
        )

    if metrics["warm_urgent_ratio"] >= 0.08:
        signals.append(
            f"High concentration of bright red/orange/yellow urgency colors ({metrics['warm_urgent_ratio']:.0%})"
        )

    if metrics["high_sat_ratio"] >= 0.22:
        signals.append(
            f"Heavily saturated graphic palette ({metrics['high_sat_ratio']:.0%}), "
            "typical of clickbait or promotional ad banners"
        )

    if promo_combo > 0:
        signals.append("Combined promotional color palette and graphic/text layout typical of alert or ad banners")

    if aspect_ratio >= 3.0:
        signals.append(f"Unusual banner-like aspect ratio ({width}x{height}px)")

    is_spam = risk_score >= 55.0
    label = "Spam" if is_spam else "Not Spam"

    if not signals:
        signals.append(
            "Natural color balance and low promotional/text-overlay contrast; "
            "no obvious visual spam banner indicators detected"
        )

    return {
        "modality": "Image",
        "filename": filename,
        "dimensions": f"{width} x {height} px",
        "format": img_format,
        "label": label,
        "is_spam": is_spam,
        # Honest reporting: rule-based heuristics do not invent an AI probability confidence
        "confidence": None,
        "prediction_confidence": None,
        "spam_probability": None,
        "ham_probability": None,
        "non_spam_probability": None,
        "probability_supported": False,
        "heuristic_score": risk_score,
        "confidence_label": "Visual Heuristic Risk Score",
        "confidence_note": (
            "Reliable probability and prediction confidence estimates are not available for image "
            "analysis because no trained vision ML model is loaded; showing rule-based Visual "
            "Heuristic Risk Score instead."
        ),
        "signals": signals,
        "method": "Visual Heuristic Analysis (Pillow + NumPy — Not a Trained AI Vision Model)",
        "model_note": get_image_model_info()["note"],
    }
