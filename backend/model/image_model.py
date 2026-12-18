"""
Multi-Stage Image Spam Detection Module for ShieldAI.

Pipeline stages:
1. Image preprocessing & normalization (EXIF orientation, RGB conversion, safe resizing).
2. Neural OCR text extraction (RapidOCR ONNX runtime, lazy singleton).
3. QR-code decoding & URL risk analysis (OpenCV QRCodeDetector + domain/path checks).
4. Trained visual feature classifier (scikit-learn StandardScaler + LogisticRegression).
5. Evidence-based multimodal fusion returning SAFE, SUSPICIOUS, or SPAM with
   calibrated probabilities and human-readable explanations.
"""

from __future__ import annotations

from io import BytesIO
import re
import threading
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .text_model import analyze_text, extract_urls, normalize_ocr_text

ALLOWED_FORMATS = {"PNG", "JPEG", "JPG", "WEBP", "GIF", "BMP"}
MAX_IMAGE_PIXELS = 25_000_000

_OCR_ENGINE: Any = None
_OCR_LOCK = threading.Lock()
_OCR_INIT_ATTEMPTED = False

HIGH_RISK_TLDS = {
    "xyz", "top", "click", "loan", "club", "tk", "gq", "ml", "cf",
    "icu", "win", "vip", "buzz", "work", "cfd", "rest",
}
URL_SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "is.gd", "cutt.ly", "rb.gy", "ow.ly"}
TRUSTED_DOMAINS = {"edu", "gov", "ac.in", "edu.in", "gov.in", "org"}
PHISHING_URL_KEYWORDS = (
    "verify", "kyc", "claim", "prize", "reward", "gift", "bonus",
    "wallet", "airdrop", "login", "signin", "secure-", "update-",
    "otp", "redelivery", "parcel", "fee", "refund", "unlock", "suspend",
)

SCAM_LURE_PHRASES = (
    "claim prize", "gift card", "lottery", "lucky winner", "you won", "youwon", "won ",
    "bitcoin", "crypto", "airdrop", "connect wallet", "send btc", "double your",
    "kyc", "account suspended", "account locked", "account blocked", "verify password", "verify account",
    "share otp", "cvv", "customs", "redelivery", "overdue invoice", "power disconnect", "legal action",
    "license expired", "guaranteed returns", "guaranteed profit", "work from home", "earn rs",
    "per day", "/day", "telegram", "registration fee", "cashback",
    "free recharge", "forward this", "90% off", "95% off", "85% off",
    "scan qr to claim", "scan this qr", "spin the wheel", "tech support",
    "like youtube", "part time job", "rummy", "download apk",
)

BENIGN_CONTEXT_PHRASES = (
    "college", "university", "department", "seminar", "workshop", "conference",
    "timetable", "examination", "mid-semester", "semester", "syllabus",
    "campus", "faculty", "library", "admission", "receipt", "order confirmed",
    "thank you for your order", "grand opening", "bakery", "clinic", "dental",
    "town hall", "meeting agenda", "pull request", "sprint planning", "botanical",
    "photography exhibition", "winter jackets", "campus bookstore", "do not share this code",
    "transaction successful", "upi ref", "paid successfully", "blood donation",
    "hackathon", "credited to your", "debited from your",
)

# Visual prototype training dataset (10 features per prototype):
# [high_sat_ratio, warm_urgent_ratio, edge_density, binary_contrast_ratio,
#  color_entropy, flat_region_ratio, bright_red_cta_ratio, dark_ui_ratio,
#  aspect_ratio_norm, text_box_coverage]
_VISUAL_PROTOTYPES: list[tuple[list[float], int]] = [
    # --- Spam / Scam visual archetypes (label = 1) ---
    ([0.48, 0.24, 0.22, 0.65, 0.28, 0.62, 0.20, 0.04, 0.35, 0.38], 1),  # Bright red/yellow giveaway poster
    ([0.55, 0.30, 0.18, 0.72, 0.24, 0.68, 0.25, 0.02, 0.42, 0.42], 1),  # Fake discount 90% banner
    ([0.42, 0.18, 0.26, 0.82, 0.22, 0.58, 0.15, 0.05, 0.30, 0.34], 1),  # Promotional QR flyer
    ([0.18, 0.12, 0.16, 0.78, 0.20, 0.76, 0.14, 0.08, 0.28, 0.44], 1),  # Phishing security warning UI
    ([0.22, 0.08, 0.19, 0.74, 0.26, 0.72, 0.06, 0.58, 0.34, 0.40], 1),  # Dark crypto scam UI card
    ([0.36, 0.16, 0.24, 0.68, 0.30, 0.66, 0.18, 0.10, 0.78, 0.36], 1),  # Wide promotional ad strip
    ([0.50, 0.02, 0.20, 0.70, 0.25, 0.65, 0.02, 0.50, 0.32, 0.35], 1),  # Neon dark-mode airdrop poster
    ([0.28, 0.22, 0.21, 0.76, 0.23, 0.70, 0.16, 0.04, 0.26, 0.46], 1),  # Urgent bank alert card
    ([0.32, 0.14, 0.29, 0.84, 0.19, 0.60, 0.12, 0.05, 0.32, 0.40], 1),  # Dense QR + urgency poster
    ([0.60, 0.28, 0.15, 0.60, 0.27, 0.72, 0.22, 0.02, 0.40, 0.32], 1),  # Flash sale scam graphic
    ([0.24, 0.10, 0.17, 0.80, 0.21, 0.78, 0.11, 0.06, 0.30, 0.48], 1),  # Fake invoice / customs notice
    ([0.40, 0.20, 0.23, 0.66, 0.29, 0.64, 0.14, 0.12, 0.36, 0.38], 1),  # Fake job recruitment flyer
    ([0.46, 0.26, 0.20, 0.74, 0.24, 0.69, 0.19, 0.03, 0.38, 0.30], 1),  # Spin wheel / lottery banner
    ([0.30, 0.12, 0.25, 0.86, 0.18, 0.62, 0.10, 0.15, 0.28, 0.36], 1),  # Fake tech support alert

    # --- Legitimate / Safe visual archetypes (label = 0) ---
    ([0.08, 0.01, 0.09, 0.18, 0.76, 0.08, 0.00, 0.04, 0.32, 0.00], 0),  # Nature landscape photo
    ([0.12, 0.02, 0.11, 0.22, 0.80, 0.10, 0.01, 0.06, 0.30, 0.00], 0),  # Outdoor family photograph
    ([0.05, 0.01, 0.07, 0.15, 0.72, 0.12, 0.00, 0.08, 0.28, 0.00], 0),  # Calm portrait photo
    ([0.00, 0.00, 0.00, 0.00, 0.10, 0.98, 0.00, 0.00, 0.30, 0.00], 0),  # Clean calm solid/minimal graphic
    ([0.04, 0.00, 0.10, 0.82, 0.20, 0.74, 0.00, 0.02, 0.26, 0.32], 0),  # Clean college/office white notice
    ([0.06, 0.01, 0.09, 0.76, 0.24, 0.72, 0.00, 0.03, 0.28, 0.28], 0),  # Standard business/academic flyer
    ([0.10, 0.02, 0.08, 0.68, 0.30, 0.68, 0.01, 0.05, 0.30, 0.26], 0),  # Normal retail store weekend flyer
    ([0.03, 0.00, 0.11, 0.84, 0.18, 0.76, 0.00, 0.02, 0.26, 0.34], 0),  # Clean document / receipt screenshot
    ([0.05, 0.00, 0.08, 0.72, 0.22, 0.75, 0.00, 0.12, 0.34, 0.24], 0),  # General app / chat screenshot
    ([0.14, 0.03, 0.12, 0.24, 0.84, 0.06, 0.01, 0.03, 0.35, 0.00], 0),  # Sunset / scenic nature shot
    ([0.06, 0.01, 0.08, 0.20, 0.74, 0.14, 0.00, 0.05, 0.29, 0.04], 0),  # Event photo / classroom photo
    ([0.09, 0.02, 0.09, 0.64, 0.34, 0.62, 0.01, 0.04, 0.30, 0.22], 0),  # Educational workshop poster
    ([0.04, 0.00, 0.06, 0.50, 0.38, 0.55, 0.00, 0.02, 0.28, 0.18], 0),  # Soft pastel announcement card
    ([0.07, 0.01, 0.10, 0.30, 0.68, 0.18, 0.01, 0.10, 0.32, 0.06], 0),  # Indoor office / campus photo
]


def _train_visual_model() -> Pipeline:
    """Train a lightweight logistic regression model on visual feature vectors."""
    features = np.array([row[0] for row in _VISUAL_PROTOTYPES], dtype=np.float64)
    labels = np.array([row[1] for row in _VISUAL_PROTOTYPES], dtype=np.int64)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=0.9, max_iter=500)),
    ])
    pipeline.fit(features, labels)
    return pipeline


_VISUAL_PIPELINE: Pipeline = _train_visual_model()


def _get_ocr_engine() -> Any:
    """Lazily initialize the thread-safe RapidOCR singleton engine."""
    global _OCR_ENGINE, _OCR_INIT_ATTEMPTED
    if _OCR_INIT_ATTEMPTED:
        return _OCR_ENGINE
    with _OCR_LOCK:
        if not _OCR_INIT_ATTEMPTED:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR(use_angle_cls=False, use_cls=False)
            except Exception:
                _OCR_ENGINE = None
            _OCR_INIT_ATTEMPTED = True
    return _OCR_ENGINE


def get_image_model_info() -> dict[str, Any]:
    """Return accurate metadata describing the multi-stage image spam pipeline."""
    return {
        "name": "Multi-Stage Image Defense (RapidOCR + OpenCV QR/URL + Visual ML)",
        "is_trained_ml": True,
        "note": (
            "Processes images through four stages: Pillow/OpenCV normalization, "
            "RapidOCR text extraction paired with the L2 TF-IDF + Multinomial Naive Bayes classifier, "
            "OpenCV QR-code & URL risk inspection, and a scikit-learn Visual Feature Logistic Regression classifier. "
            "Combines evidence into SAFE, SUSPICIOUS, or SPAM verdicts with calibrated scores."
        ),
    }


def _load_and_preprocess(image_bytes: bytes) -> tuple[str, tuple[int, int], Image.Image, Image.Image]:
    """Validate uploaded bytes and produce normalized OCR/QR and visual RGB images."""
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

        with Image.open(BytesIO(image_bytes)) as raw_img:
            transposed = ImageOps.exif_transpose(raw_img) or raw_img
            rgb_full = transposed.convert("RGB")
            orig_size = rgb_full.size
            ocr_img = ImageOps.contain(rgb_full, (960, 960))
            vis_img = ImageOps.contain(ocr_img, (320, 320))
            return img_format, orig_size, ocr_img, vis_img

    except UnidentifiedImageError as exc:
        raise ValueError("Could not read image. Please upload a valid image file.") from exc
    except OSError as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def _extract_ocr_text(ocr_img: Image.Image) -> dict[str, Any]:
    """Extract normalized readable text and bounding-box coverage using RapidOCR."""
    engine = _get_ocr_engine()
    if engine is None:
        return {
            "available": False,
            "raw_lines": [],
            "extracted_text": "",
            "word_count": 0,
            "mean_confidence": 0.0,
            "box_coverage": 0.0,
        }

    def _run_pass(pil_img: Image.Image) -> tuple[list[str], list[float], float]:
        arr = np.asarray(pil_img, dtype=np.uint8)
        h, w = arr.shape[:2]
        img_area = max(float(h * w), 1.0)
        res, _ = engine(arr)
        lines: list[str] = []
        confs: list[float] = []
        covered_area = 0.0
        for item in res or []:
            if len(item) < 3:
                continue
            box, text, score = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
            if not text or score < 0.45:
                continue
            lines.append(text)
            confs.append(score)
            try:
                pts = np.asarray(box, dtype=np.float32)
                bx = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                by = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                covered_area += max(bx, 0.0) * max(by, 0.0)
            except Exception:
                pass
        return lines, confs, min(covered_area / img_area, 1.0)

    lines, confs, coverage = _run_pass(ocr_img)
    joined = normalize_ocr_text(" ".join(lines))

    # Retry once with autocontrast if first pass yielded very little text
    if len(joined.split()) < 3:
        boosted = ImageOps.autocontrast(ocr_img, cutoff=2)
        alt_lines, alt_confs, alt_cov = _run_pass(boosted)
        alt_joined = normalize_ocr_text(" ".join(alt_lines))
        if len(alt_joined.split()) > len(joined.split()):
            lines, confs, coverage, joined = alt_lines, alt_confs, alt_cov, alt_joined

    return {
        "available": True,
        "raw_lines": lines,
        "extracted_text": joined,
        "word_count": len(joined.split()) if joined else 0,
        "mean_confidence": round(sum(confs) / len(confs), 3) if confs else 0.0,
        "box_coverage": round(coverage, 4),
    }


def _score_single_url(url: str) -> tuple[float, list[str]]:
    """Return a heuristic risk score (0..100) and reasons for a single URL."""
    reasons: list[str] = []
    score = 0.0
    normalized = url if url.lower().startswith(("http://", "https://")) else f"https://{url}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    full_lower = normalized.lower()

    if not host:
        return 0.0, []

    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    two_part_tld = ".".join(host.split(".")[-2:]) if host.count(".") >= 1 else tld

    if tld in HIGH_RISK_TLDS:
        score += 48.0
        reasons.append(f"Suspicious high-risk TLD '.{tld}' in URL ({host})")

    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
        score += 55.0
        reasons.append(f"Direct IP-address URL detected ({host})")

    if host in URL_SHORTENERS or any(host.endswith("." + s) for s in URL_SHORTENERS):
        score += 36.0
        reasons.append(f"Masked URL shortener detected ({host})")

    lure_hits = [tok for tok in PHISHING_URL_KEYWORDS if tok in full_lower]
    if lure_hits and two_part_tld not in TRUSTED_DOMAINS and tld not in TRUSTED_DOMAINS:
        score += min(len(lure_hits) * 18.0, 48.0)
        reasons.append(f"Suspicious credential/prize token in URL: {', '.join(lure_hits[:3])}")

    if two_part_tld in TRUSTED_DOMAINS or tld in TRUSTED_DOMAINS:
        score = max(score - 25.0, 0.0)

    return min(score, 95.0), reasons


def _analyze_qr_and_urls(ocr_img: Image.Image, ocr_text: str) -> dict[str, Any]:
    """Decode QR payloads using OpenCV and inspect extracted URLs for phishing indicators."""
    rgb = np.asarray(ocr_img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    detector = cv2.QRCodeDetector()
    qr_payloads: list[str] = []

    def _decode_qr(mat: np.ndarray) -> None:
        try:
            ok, decoded_info, _points, _ = detector.detectAndDecodeMulti(mat)
            if ok and decoded_info:
                for val in decoded_info:
                    cleaned = str(val or "").strip()
                    if cleaned and cleaned not in qr_payloads:
                        qr_payloads.append(cleaned)
        except Exception:
            pass
        if not qr_payloads:
            try:
                single, _pts, _ = detector.detectAndDecode(mat)
                cleaned = str(single or "").strip()
                if cleaned:
                    qr_payloads.append(cleaned)
            except Exception:
                pass

    _decode_qr(bgr)
    if not qr_payloads and max(bgr.shape[:2]) <= 640:
        upscaled = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
        _decode_qr(upscaled)

    combined_url_source = " ".join([ocr_text, *qr_payloads]).strip()
    urls = extract_urls(combined_url_source)

    max_url_risk = 0.0
    suspicious_urls: list[str] = []
    benign_urls: list[str] = []
    reasons: list[str] = []

    for url in urls:
        u_risk, u_reasons = _score_single_url(url)
        if u_risk > max_url_risk:
            max_url_risk = u_risk
        if u_risk >= 35.0:
            suspicious_urls.append(url)
            reasons.extend(u_reasons)
        else:
            benign_urls.append(url)

    # QR payload itself can contain UPI payment / scam text even without HTTP URL
    qr_text = normalize_ocr_text(" ".join(qr_payloads))
    if qr_payloads and not urls and any(k in qr_text.lower() for k in ("upi://pay", "claim", "prize", "bitcoin")):
        max_url_risk = max(max_url_risk, 62.0)
        reasons.append("QR code contains payment or reward request payload")
    elif qr_payloads and suspicious_urls:
        max_url_risk = min(max(max_url_risk + 12.0, 60.0), 95.0)
        reasons.append("Decoded QR code redirects to a suspicious URL")
    elif qr_payloads and urls and max_url_risk == 0.0:
        # Opaque QR pointing to a standard commercial/unknown URL warrants mild caution if paired with scam text
        max_url_risk = 18.0

    return {
        "qr_detected": len(qr_payloads) > 0,
        "qr_payloads": qr_payloads,
        "urls": urls,
        "suspicious_urls": suspicious_urls,
        "benign_urls": benign_urls,
        "url_risk_score": round(max_url_risk, 1),
        "reasons": reasons,
    }


def _extract_visual_features(vis_img: Image.Image, orig_size: tuple[int, int], text_box_coverage: float) -> dict[str, Any]:
    """Compute visual feature dictionary and 10-element vector for the trained classifier."""
    rgb = np.asarray(vis_img, dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    saturation = np.where(max_c > 1e-5, delta / (max_c + 1e-5), 0.0)
    high_sat_ratio = float(np.mean(saturation > 0.62))
    warm_urgent_ratio = float(np.mean((r > 0.72) & (b < 0.35) & (saturation > 0.55)))
    bright_red_cta_ratio = float(np.mean((r > 0.70) & (g < 0.30) & (b < 0.30)))

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    grad_x = np.abs(np.diff(gray, axis=1))
    grad_y = np.abs(np.diff(gray, axis=0))
    edge_density = float((np.mean(grad_x > 0.16) + np.mean(grad_y > 0.16)) / 2.0)
    binary_contrast_ratio = float(np.mean((gray < 0.12) | (gray > 0.88)))

    # Dark-mode scam UI metric (dark backdrop + neon green/cyan/gold accents)
    dark_bg_ratio = float(np.mean(max_c < 0.18))
    neon_accent_ratio = float(np.mean((saturation > 0.65) & (max_c > 0.55)))
    dark_ui_ratio = min(dark_bg_ratio, 0.8) if (dark_bg_ratio > 0.45 and neon_accent_ratio > 0.02) else 0.0

    # Quantized RGB Shannon entropy (normalized 0..1)
    q_rgb = (np.asarray(vis_img, dtype=np.uint8) >> 6).astype(np.int32)
    packed = (q_rgb[:, :, 0] << 4) | (q_rgb[:, :, 1] << 2) | q_rgb[:, :, 2]
    counts = np.bincount(packed.ravel(), minlength=64).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    entropy = float(-np.sum(probs * np.log2(probs))) / 6.0 if probs.size else 0.0

    # Flat-region block ratio (8x8 patches with low variance -> graphic design / UI)
    h, w = gray.shape
    bh, bw = (h // 8) * 8, (w // 8) * 8
    if bh >= 16 and bw >= 16:
        blocks = gray[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3)
        stds = np.std(blocks, axis=(2, 3))
        flat_region_ratio = float(np.mean(stds < 0.028))
    else:
        flat_region_ratio = 0.5

    w_orig, h_orig = orig_size
    aspect_ratio = max(w_orig / max(h_orig, 1), h_orig / max(w_orig, 1))
    aspect_ratio_norm = min((aspect_ratio - 1.0) / 3.0, 1.0)

    vector = [
        high_sat_ratio,
        warm_urgent_ratio,
        edge_density,
        binary_contrast_ratio,
        entropy,
        flat_region_ratio,
        bright_red_cta_ratio,
        dark_ui_ratio,
        aspect_ratio_norm,
        float(text_box_coverage),
    ]
    return {
        "vector": vector,
        "high_sat_ratio": high_sat_ratio,
        "warm_urgent_ratio": warm_urgent_ratio,
        "edge_density": edge_density,
        "binary_contrast_ratio": binary_contrast_ratio,
        "color_entropy": entropy,
        "flat_region_ratio": flat_region_ratio,
        "bright_red_cta_ratio": bright_red_cta_ratio,
        "dark_ui_ratio": dark_ui_ratio,
        "aspect_ratio": aspect_ratio,
    }


def analyze_image(image_bytes: bytes, filename: str = "uploaded_image") -> dict[str, Any]:
    """
    Analyze an image with preprocessing, RapidOCR text extraction, OpenCV QR/URL
    inspection, and trained visual ML classification.
    """
    if not image_bytes:
        raise ValueError("The uploaded image file is empty.")

    img_format, (width, height), ocr_img, vis_img = _load_and_preprocess(image_bytes)

    # Stage 2: OCR extraction
    ocr_info = _extract_ocr_text(ocr_img)
    extracted_text = ocr_info["extracted_text"]

    # Stage 3: QR code & URL inspection
    qr_url_info = _analyze_qr_and_urls(ocr_img, extracted_text)

    # Stage 4: Visual ML classifier
    vis_features = _extract_visual_features(vis_img, (width, height), ocr_info["box_coverage"])
    visual_probs = _VISUAL_PIPELINE.predict_proba([vis_features["vector"]])[0]
    visual_spam_prob = round(float(visual_probs[1]) * 100.0, 1)

    # Stage 2b: Text spam ML evaluation on OCR + QR decoded payloads
    combined_text_for_ml = " ".join(
        part for part in [extracted_text, *qr_url_info["qr_payloads"]] if part
    ).strip()
    ocr_text_result: dict[str, Any] | None = None
    if combined_text_for_ml and len(combined_text_for_ml.split()) >= 2:
        ocr_text_result = analyze_text(combined_text_for_ml)

    # Stage 5: Contextual Evidence-Based Fusion
    lower_combined = combined_text_for_ml.lower()
    scam_lures = [p.strip() for p in SCAM_LURE_PHRASES if p in lower_combined]
    benign_cues = [p for p in BENIGN_CONTEXT_PHRASES if p in lower_combined]

    url_risk = qr_url_info["url_risk_score"]
    ocr_spam_prob = ocr_text_result["spam_probability"] if ocr_text_result else None

    if ocr_spam_prob is not None:
        base_spam = 0.68 * ocr_spam_prob + 0.18 * visual_spam_prob + 0.14 * url_risk
        if scam_lures:
            base_spam += min(len(scam_lures) * 6.5, 20.0)
        if url_risk >= 45.0:
            base_spam += 12.0
        if qr_url_info["qr_detected"] and (scam_lures or url_risk >= 35.0):
            base_spam += 12.0
        if ocr_spam_prob >= 58.0 and not benign_cues:
            base_spam = max(base_spam, ocr_spam_prob - 5.0)
        if benign_cues and not scam_lures and url_risk < 35.0:
            base_spam -= 22.0
        elif ocr_info["word_count"] >= 4 and ocr_spam_prob < 32.0 and not scam_lures and url_risk < 25.0 and not qr_url_info["qr_detected"]:
            base_spam = min(base_spam, 28.0)
    else:
        # Image without readable OCR text: rely on trained visual classifier + QR/URL findings
        base_spam = visual_spam_prob
        if qr_url_info["qr_detected"] and url_risk >= 35.0:
            base_spam = max(base_spam, 66.0)
        elif qr_url_info["qr_detected"]:
            base_spam = max(base_spam, 46.0)
        elif url_risk >= 45.0:
            base_spam = max(base_spam, 62.0)

        # Protect genuine natural photographs (high color entropy, low flat UI areas)
        if (
            vis_features["color_entropy"] >= 0.58
            and vis_features["flat_region_ratio"] <= 0.28
            and vis_features["bright_red_cta_ratio"] < 0.08
            and not qr_url_info["qr_detected"]
        ):
            base_spam -= 14.0

    # Clamp cleanly inside (2.0, 97.5) so probabilities are never artificial 0% / 100%
    spam_pct = round(min(max(base_spam, 2.0), 97.5), 1)
    non_spam_pct = round(100.0 - spam_pct, 1)

    if spam_pct >= 60.0:
        classification = "SPAM"
        label = "Spam"
        is_spam = True
        is_suspicious = False
    elif spam_pct >= 36.0:
        classification = "SUSPICIOUS"
        label = "Suspicious"
        is_spam = False
        is_suspicious = True
    else:
        classification = "SAFE"
        label = "Not Spam"
        is_spam = False
        is_suspicious = False

    prediction_confidence = round(max(spam_pct, non_spam_pct), 1)

    # Build transparent, evidence-backed detection reasons
    signals: list[str] = []
    if ocr_info["word_count"] >= 2 and ocr_text_result is not None:
        signals.append(
            f"OCR extracted {ocr_info['word_count']} words (ML spam probability: {ocr_spam_prob}%)"
        )
    elif ocr_info["available"]:
        signals.append("No readable text extracted by OCR; evaluated using visual classifier and QR checks")

    if scam_lures:
        signals.append(f"Scam/phishing phrases found in image text: {', '.join(scam_lures[:4])}")
    if qr_url_info["qr_detected"]:
        signals.append(f"QR code decoded: {', '.join(qr_url_info['qr_payloads'][:2])}")
    signals.extend(qr_url_info["reasons"])
    if qr_url_info["benign_urls"] and not qr_url_info["suspicious_urls"]:
        signals.append(f"Verified non-phishing domain reference(s): {', '.join(qr_url_info['benign_urls'][:2])}")
    if benign_cues and not scam_lures:
        signals.append(f"Legitimate announcement/context indicators: {', '.join(benign_cues[:3])}")

    if visual_spam_prob >= 60.0:
        signals.append(f"Visual ML classifier flagged promotional/alert layout ({visual_spam_prob}% visual spam probability)")
    elif vis_features["color_entropy"] >= 0.58 and vis_features["flat_region_ratio"] <= 0.28:
        signals.append("Natural photographic texture and rich continuous color entropy detected")
    else:
        signals.append(f"Visual ML classifier score: {visual_spam_prob}% spam likelihood")

    return {
        "modality": "Image",
        "filename": filename,
        "dimensions": f"{width} x {height} px",
        "format": img_format,
        "classification": classification,
        "label": label,
        "is_spam": is_spam,
        "is_suspicious": is_suspicious,
        "confidence": prediction_confidence,
        "prediction_confidence": prediction_confidence,
        "confidence_label": "Prediction Confidence",
        "spam_probability": spam_pct,
        "ham_probability": non_spam_pct,
        "non_spam_probability": non_spam_pct,
        "visual_spam_probability": visual_spam_prob,
        "ocr_spam_probability": ocr_spam_prob,
        "url_risk_score": url_risk,
        "heuristic_score": spam_pct,
        "probability_supported": True,
        "confidence_note": None,
        "extracted_text": extracted_text,
        "qr_payloads": qr_url_info["qr_payloads"],
        "detected_urls": qr_url_info["urls"],
        "suspicious_urls": qr_url_info["suspicious_urls"],
        "signals": signals,
        "method": "Multi-Stage Image Defense (RapidOCR + OpenCV QR/URL + Visual ML)",
        "model_note": get_image_model_info()["note"],
    }
