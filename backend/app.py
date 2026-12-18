"""
ShieldAI - Multimodal Spam Detection System
Full-stack Flask application with authentication, SQLite persistence,
CSRF protection, and multimodal spam detection.
"""

from __future__ import annotations

import base64
from datetime import timedelta
from functools import wraps
import hmac
from io import BytesIO
import os
import re
import secrets
import sys
import threading
from typing import Any
from urllib.parse import urlparse

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from PIL import Image, ImageOps
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import database as db
from model import (
    SPAM_PROBABILITY_THRESHOLD,
    analyze_image,
    analyze_text,
    get_image_model_info,
    get_text_model_info,
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif", "bmp"}
ALLOWED_MIME_PREFIXES = (
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/x-ms-bmp",
)
MAX_UPLOAD_MB = 5
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

app = Flask(
    __name__,
    template_folder=os.path.join(FRONTEND_DIR, "templates"),
    static_folder=os.path.join(FRONTEND_DIR, "static"),
)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.config.update(
    SECRET_KEY=(
        os.environ.get("SHIELDAI_SECRET_KEY")
        or os.environ.get("SECRET_KEY")
        or secrets.token_hex(32)
    ),
    DATABASE=os.environ.get("SHIELDAI_DB_PATH") or os.environ.get("DATABASE_URL") or db.DEFAULT_DB_PATH,
    MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SHIELDAI_COOKIE_SECURE", "0") == "1",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
    TEMPLATES_AUTO_RELOAD=True,
    CSRF_ENABLED=True,
)


def _db_path() -> str:
    """Return the active database path or PostgreSQL URL from app config."""
    return str(app.config["DATABASE"])


_initialized_db_targets: set[str] = set()
_db_init_lock = threading.Lock()


def _ensure_db_initialized(db_path: str | None = None) -> None:
    """Initialize database tables once per configured database target."""
    target = db_path or _db_path()
    if target in _initialized_db_targets:
        return
    with _db_init_lock:
        if target in _initialized_db_targets:
            return
        db.init_db(target)
        _initialized_db_targets.add(target)


# Initialize database tables on module startup without crashing if DB is warming up
try:
    _ensure_db_initialized(_db_path())
except Exception as exc:
    app.logger.warning("Startup database initialization deferred: %s", exc)


# ---------------------------------------------------------------------------
# Security: CSRF Protection & Auth Helpers
# ---------------------------------------------------------------------------

def generate_csrf_token() -> str:
    """Return the session's CSRF token, creating one if absent."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def _compute_asset_version() -> str:
    """Compute a cache-busting query token from static CSS and JS file timestamps."""
    mtimes: list[int] = []
    for rel_path in ("css/style.css", "js/script.js"):
        asset_path = os.path.join(FRONTEND_DIR, "static", rel_path)
        if os.path.exists(asset_path):
            mtimes.append(int(os.path.getmtime(asset_path)))
    return str(max(mtimes)) if mtimes else "20261218"


@app.context_processor
def inject_globals() -> dict[str, Any]:
    """Expose CSRF token, current user, asset version, and upload limits to all templates."""
    return {
        "csrf_token": generate_csrf_token,
        "current_user": getattr(g, "user", None),
        "max_upload_mb": MAX_UPLOAD_MB,
        "asset_version": _compute_asset_version(),
    }


@app.before_request
def load_user_and_verify_csrf():
    """Load the logged-in user and verify CSRF tokens on state-changing requests."""
    g.user = None
    if request.endpoint == "health":
        return None

    _ensure_db_initialized(_db_path())
    user_id = session.get("user_id")
    if user_id is not None:
        user = db.get_user_by_id(int(user_id), db_path=_db_path())
        if user:
            g.user = user
        else:
            session.pop("user_id", None)

    if app.config.get("CSRF_ENABLED", True) and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        expected_token = session.get("_csrf_token") or ""
        submitted_token = (
            request.form.get("csrf_token")
            or request.headers.get("X-CSRFToken")
            or ""
        )
        if not expected_token or not submitted_token or not hmac.compare_digest(expected_token, submitted_token):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Invalid or missing CSRF token. Please refresh the page."}), 403
            flash("Security check failed (invalid or expired CSRF token). Please try again.", "error")
            return redirect(request.referrer or url_for("landing")), 403


def login_required(view_func):
    """Protect routes so only authenticated users can access them."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if g.user is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required. Please log in."}), 401
            flash("Please log in to access this page.", "error")
            return redirect(url_for("login", next=request.full_path.rstrip("?")))
        return view_func(*args, **kwargs)
    return wrapped


def _is_safe_next_url(target: str | None) -> bool:
    """Prevent open redirects by allowing only local relative paths."""
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc


def _validate_email(email: str) -> bool:
    """Check whether an email address matches a valid format."""
    return bool(EMAIL_REGEX.match(email.strip())) and len(email.strip()) <= 254


def _validate_username(username: str) -> str | None:
    """Validate username length and allowed characters, returning error message or None."""
    cleaned = username.strip()
    if len(cleaned) < 3 or len(cleaned) > 40:
        return "Username must be between 3 and 40 characters."
    if not re.match(r"^[A-Za-z0-9_.\- ]+$", cleaned):
        return "Username may contain only letters, numbers, spaces, '.', '-', and '_'."
    return None


# ---------------------------------------------------------------------------
# Image & Scan Execution Helpers (Preserving Existing ML Logic)
# ---------------------------------------------------------------------------

def _is_allowed_filename(filename: str) -> bool:
    """Check whether the uploaded filename has a supported image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _validate_and_read_image(uploaded_file: FileStorage) -> tuple[str, bytes]:
    """Validate uploaded image extension, MIME hint, and size before analysis."""
    raw_name = (uploaded_file.filename or "").strip()
    safe_name = secure_filename(raw_name)
    if not safe_name or not _is_allowed_filename(safe_name):
        raise ValueError(
            "Unsupported file type. Please upload a PNG, JPG, JPEG, WEBP, GIF, or BMP image."
        )

    mimetype = (uploaded_file.mimetype or "").lower()
    if mimetype and mimetype != "application/octet-stream" and not mimetype.startswith(ALLOWED_MIME_PREFIXES):
        raise ValueError(
            f"Invalid MIME type '{mimetype}'. Please upload a valid image file."
        )

    image_bytes = uploaded_file.read()
    if not image_bytes:
        raise ValueError("The uploaded image file is empty.")

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Image exceeds the maximum allowed size of {MAX_UPLOAD_MB} MB.")

    return safe_name, image_bytes


def _build_image_preview(image_bytes: bytes) -> str | None:
    """Create a lightweight base64 PNG preview data URI for the results view."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            transposed = ImageOps.exif_transpose(img) or img
            preview = transposed.convert("RGB")
            preview.thumbnail((480, 320))
            buffer = BytesIO()
            preview.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


def _derive_risk_meta(
    is_spam: bool,
    score_value: float | None,
    is_heuristic: bool = False,
    is_suspicious: bool = False,
) -> tuple[str, str]:
    """Map honest model/heuristic scores to a clear risk level and visual tone."""
    score = float(score_value) if score_value is not None else 0.0
    if is_spam:
        if score >= 75.0:
            return "High Risk", "danger"
        return "Elevated Risk", "warning"
    if is_suspicious:
        return "Suspicious Risk", "warning"
    if is_heuristic and score >= 40.0:
        return "Caution Advised", "warning"
    if not is_heuristic and 0.0 < score < 65.0:
        return "Moderate Confidence", "warning"
    return "Low Risk", "safe"


def _combine_multimodal_verdict(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one or more modality results into a single overall ShieldAI verdict."""
    any_spam = any(item["is_spam"] for item in results)
    any_suspicious = (not any_spam) and any(bool(item.get("is_suspicious", False)) for item in results)
    modalities = [item["modality"] for item in results]

    if len(results) == 1:
        single = results[0]
        is_image = single["modality"] == "Image"
        prob_supported = bool(single.get("probability_supported", not is_image))
        is_spam = bool(single["is_spam"])
        is_suspicious = bool(single.get("is_suspicious", False))
        classification = single.get("classification") or (
            "SPAM" if is_spam else ("SUSPICIOUS" if is_suspicious else "SAFE")
        )
        score_value = (
            single["confidence"]
            if prob_supported and single.get("confidence") is not None
            else single.get("heuristic_score")
        )
        risk_basis = (
            single.get("spam_probability")
            if (is_spam or is_suspicious) and single.get("spam_probability") is not None
            else score_value
        )
        risk_level, risk_tone = _derive_risk_meta(
            is_spam,
            risk_basis,
            is_heuristic=not prob_supported,
            is_suspicious=is_suspicious,
        )
        if is_spam:
            summary = "Flagged as SPAM based on multi-stage content and threat analysis."
        elif is_suspicious:
            summary = "Flagged as SUSPICIOUS — review extracted text, links, or visual indicators carefully."
        else:
            summary = "No strong spam or phishing indicators detected in the submitted content."
        return {
            "classification": classification,
            "label": single["label"],
            "is_spam": is_spam,
            "is_suspicious": is_suspicious,
            "mode_label": f"{single['modality']} Only",
            "primary_score": score_value,
            "primary_score_label": single["confidence_label"],
            "confidence": single.get("confidence") if prob_supported else None,
            "prediction_confidence": single.get("confidence") if prob_supported else None,
            "spam_probability": single.get("spam_probability") if prob_supported else None,
            "ham_probability": single.get("ham_probability") if prob_supported else None,
            "non_spam_probability": single.get("ham_probability") if prob_supported else None,
            "heuristic_score": single.get("heuristic_score"),
            "probability_supported": prob_supported,
            "confidence_note": single.get("confidence_note"),
            "risk_level": risk_level,
            "risk_tone": risk_tone,
            "summary": summary,
        }

    text_item = next((item for item in results if item["modality"] == "Text"), None)
    image_item = next((item for item in results if item["modality"] == "Image"), None)
    text_conf = text_item["confidence"] if text_item else None
    image_conf = image_item.get("confidence") if image_item else None
    image_score = image_item.get("heuristic_score") if image_item else None

    text_spam_p = float(text_item["spam_probability"]) if text_item else 0.0
    img_spam_p = (
        float(image_item["spam_probability"])
        if image_item and image_item.get("spam_probability") is not None
        else (float(image_score) if image_score is not None else 0.0)
    )
    if any_spam or any_suspicious:
        combined_spam_p = round(max(text_spam_p, img_spam_p), 1)
    else:
        combined_spam_p = round(0.55 * text_spam_p + 0.45 * img_spam_p, 1)
    combined_non_spam_p = round(max(0.0, min(100.0, 100.0 - combined_spam_p)), 1)
    combined_conf = round(max(combined_spam_p, combined_non_spam_p), 1)

    if (any_spam or any_suspicious) and text_item and not text_item["is_spam"] and image_item is not None:
        primary_score = image_conf if image_conf is not None else image_score
        primary_label = "Image Spam Confidence" if image_conf is not None else "Image Heuristic Risk Score"
        risk_basis = img_spam_p
    elif text_conf is not None:
        primary_score = combined_conf
        primary_label = "Multimodal Prediction Confidence"
        risk_basis = combined_spam_p
    else:
        primary_score = image_score
        primary_label = "Visual Risk Score"
        risk_basis = img_spam_p

    risk_level, risk_tone = _derive_risk_meta(
        any_spam,
        risk_basis,
        is_heuristic=not bool(image_item and image_item.get("probability_supported")),
        is_suspicious=any_suspicious,
    )
    flagged = [item["modality"] for item in results if item["is_spam"] or item.get("is_suspicious")]
    if any_spam:
        summary = f"SPAM indicators detected in: {', '.join(flagged)}."
    elif any_suspicious:
        summary = f"SUSPICIOUS signals detected in: {', '.join(flagged)}. Manual caution advised."
    else:
        summary = "Neither the submitted text nor the uploaded image triggered spam flags."

    classification = "SPAM" if any_spam else ("SUSPICIOUS" if any_suspicious else "SAFE")
    label = "Spam" if any_spam else ("Suspicious" if any_suspicious else "Not Spam")
    return {
        "classification": classification,
        "label": label,
        "is_spam": any_spam,
        "is_suspicious": any_suspicious,
        "mode_label": f"Multimodal ({' + '.join(modalities)})",
        "primary_score": primary_score,
        "primary_score_label": primary_label,
        "confidence": combined_conf,
        "prediction_confidence": combined_conf,
        "spam_probability": combined_spam_p,
        "ham_probability": combined_non_spam_p,
        "non_spam_probability": combined_non_spam_p,
        "heuristic_score": image_score,
        "probability_supported": True,
        "confidence_note": (
            "Combines calibrated probabilities from the Text TF-IDF + Naive Bayes model and the "
            "multi-stage Image pipeline (OCR text classifier, trained visual logistic model, and QR/URL inspection)."
        ),
        "risk_level": risk_level,
        "risk_tone": risk_tone,
        "summary": summary,
    }


def _execute_and_save_scan(
    user_id: int,
    raw_text: str,
    uploaded_file: FileStorage | None,
    scan_mode: str = "auto",
) -> tuple[dict[str, Any], list[dict[str, Any]], str | None, dict[str, Any]]:
    """Run requested detection pipeline(s) and save result to SQLite for `user_id`."""
    normalized_mode = (scan_mode or "auto").strip().lower()
    has_image = bool(uploaded_file and uploaded_file.filename and uploaded_file.filename.strip())

    if normalized_mode == "text":
        has_image = False
        if not raw_text:
            raise ValueError("Please enter a text message for Text Only detection.")
    elif normalized_mode == "image":
        raw_text = ""
        if not has_image:
            raise ValueError("Please upload an image for Image Only detection.")
    elif normalized_mode == "both":
        if not raw_text or not has_image:
            raise ValueError("Multimodal mode requires both a text message and an uploaded image.")
    else:
        if not raw_text and not has_image:
            raise ValueError(
                "Please enter a text message, upload an image, or provide both before scanning."
            )

    results: list[dict[str, Any]] = []
    image_preview: str | None = None
    safe_name: str | None = None
    text_result: dict[str, Any] | None = None

    if raw_text:
        text_result = analyze_text(raw_text)
        text_result["input_preview"] = raw_text
        results.append(text_result)

    if has_image and uploaded_file is not None:
        safe_name, image_bytes = _validate_and_read_image(uploaded_file)
        image_result = analyze_image(image_bytes, filename=safe_name)
        image_preview = _build_image_preview(image_bytes)
        results.append(image_result)

    overall = _combine_multimodal_verdict(results)

    if len(results) == 2:
        modality_label = "Multimodal"
    elif results[0]["modality"] == "Text":
        modality_label = "Text Only"
    else:
        modality_label = "Image Only"

    combined_signals: list[str] = []
    for item in results:
        for sig in item.get("signals", []):
            combined_signals.append(f"[{item['modality']}] {sig}")

    scan_record = db.insert_scan_history(
        user_id=user_id,
        modality=modality_label,
        submitted_text=raw_text or None,
        image_filename=safe_name,
        prediction=overall["label"],
        spam_probability=overall.get("spam_probability"),
        ham_probability=overall.get("non_spam_probability"),
        confidence_score=overall["primary_score"],
        signals=combined_signals,
        db_path=_db_path(),
    )

    return overall, results, image_preview, scan_record


# ---------------------------------------------------------------------------
# Public Routes: Landing & Authentication
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    """Lightweight health-check endpoint for Render and keep-awake monitors."""
    return jsonify({"status": "ok"}), 200


@app.route("/", methods=["GET"])
def landing():
    """Render the public ShieldAI landing page."""
    return render_template(
        "landing.html",
        text_model_info=get_text_model_info(),
        image_model_info=get_image_model_info(),
        platform_stats=db.get_public_platform_stats(_db_path()),
    )


@app.route("/about", methods=["GET"])
def about():
    """Render the ShieldAI About page explaining architecture and capabilities."""
    return render_template(
        "about.html",
        text_model_info=get_text_model_info(),
        image_model_info=get_image_model_info(),
        platform_stats=db.get_public_platform_stats(_db_path()),
    )


@app.route("/contact", methods=["GET", "POST"])
def contact():
    """Render and process the ShieldAI Contact inquiry form."""
    default_name = g.user["username"] if g.user else ""
    default_email = g.user["email"] if g.user else ""
    form_data = {
        "name": default_name,
        "email": default_email,
        "subject": "",
        "message": "",
    }

    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        subject = (request.form.get("subject") or "").strip()
        message = (request.form.get("message") or "").strip()
        form_data = {
            "name": name,
            "email": email,
            "subject": subject,
            "message": message,
        }

        if len(name) < 2 or len(name) > 80:
            return (
                render_template(
                    "contact.html",
                    error="Please enter your name (2 to 80 characters).",
                    form_data=form_data,
                ),
                400,
            )
        if not _validate_email(email):
            return (
                render_template(
                    "contact.html",
                    error="Please enter a valid email address.",
                    form_data=form_data,
                ),
                400,
            )
        if len(subject) < 3 or len(subject) > 120:
            return (
                render_template(
                    "contact.html",
                    error="Please provide a subject (3 to 120 characters).",
                    form_data=form_data,
                ),
                400,
            )
        if len(message) < 10 or len(message) > 2000:
            return (
                render_template(
                    "contact.html",
                    error="Please enter a message between 10 and 2,000 characters.",
                    form_data=form_data,
                ),
                400,
            )

        db.insert_contact_message(
            name=name,
            email=email,
            subject=subject,
            message=message,
            user_id=g.user["id"] if g.user else None,
            db_path=_db_path(),
        )
        flash("Thank you! Your message has been received and saved.", "success")
        return redirect(url_for("contact"))

    return render_template("contact.html", form_data=form_data)


@app.route("/register", methods=["GET", "POST"])
def register():
    """Register a new user with validated email and hashed password."""
    if g.user is not None:
        return redirect(url_for("dashboard"))

    form_data = {"username": "", "email": ""}
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""
        form_data = {"username": username, "email": email}

        username_err = _validate_username(username)
        if username_err:
            return render_template("register.html", error=username_err, form_data=form_data), 400

        if not _validate_email(email):
            return render_template(
                "register.html",
                error="Please enter a valid email address.",
                form_data=form_data,
            ), 400

        if len(password) < 8:
            return render_template(
                "register.html",
                error="Password must be at least 8 characters long.",
                form_data=form_data,
            ), 400

        if password != confirm_password:
            return render_template(
                "register.html",
                error="Password and confirmation password do not match.",
                form_data=form_data,
            ), 400

        if db.get_user_by_email(email, db_path=_db_path()) is not None:
            return render_template(
                "register.html",
                error="An account with this email already exists. Please log in instead.",
                form_data=form_data,
            ), 409

        password_hash = generate_password_hash(password)
        try:
            user = db.create_user(username, email, password_hash, db_path=_db_path())
        except db.DuplicateEmailError:
            return render_template(
                "register.html",
                error="An account with this email already exists. Please log in instead.",
                form_data=form_data,
            ), 409

        csrf_token = generate_csrf_token()
        session.clear()
        session["_csrf_token"] = csrf_token
        session["user_id"] = user["id"]
        session.permanent = True

        flash(f"Welcome to ShieldAI, {user['username']}! Your account is ready.", "success")
        return redirect(url_for("dashboard"))

    return render_template("register.html", form_data=form_data)


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing user and create a secure session."""
    if g.user is not None:
        return redirect(url_for("dashboard"))

    next_url = request.args.get("next") or request.form.get("next") or ""
    email = ""

    if request.method == "POST":
        identifier = (request.form.get("email") or "").strip()
        email = identifier.lower()
        password = request.form.get("password") or ""

        if not identifier or not password:
            return render_template(
                "login.html",
                error="Please enter your email address or username and password.",
                email=identifier,
                next_url=next_url,
            ), 400

        if "@" in identifier:
            if not _validate_email(email):
                return render_template(
                    "login.html",
                    error="Please enter a valid email address and password.",
                    email=identifier,
                    next_url=next_url,
                ), 400
            user = db.get_user_by_email(email, db_path=_db_path())
        else:
            matches = db.get_users_by_username(identifier, db_path=_db_path())
            if len(matches) > 1:
                return render_template(
                    "login.html",
                    error="Multiple accounts share that username. Please sign in using your email address.",
                    email=identifier,
                    next_url=next_url,
                ), 400
            user = matches[0] if len(matches) == 1 else None

        if user is None or not check_password_hash(user["password_hash"], password):
            return render_template(
                "login.html",
                error="Invalid email/username or password. Please try again.",
                email=identifier,
                next_url=next_url,
            ), 401

        csrf_token = generate_csrf_token()
        session.clear()
        session["_csrf_token"] = csrf_token
        session["user_id"] = user["id"]
        session.permanent = True

        flash(f"Signed in as {user['username']}.", "success")
        if _is_safe_next_url(next_url):
            return redirect(next_url)
        return redirect(url_for("dashboard"))

    return render_template("login.html", email=email, next_url=next_url)


@app.route("/logout", methods=["POST"])
def logout():
    """End the current user session securely."""
    session.clear()
    generate_csrf_token()
    flash("You have been logged out securely.", "success")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Protected Routes: Dashboard, Scanner, Results, History, Profile, Settings
# ---------------------------------------------------------------------------

@app.route("/dashboard", methods=["GET"])
@login_required
def dashboard():
    """Render the logged-in user's analytics dashboard from SQLite data."""
    stats = db.get_user_dashboard_stats(g.user["id"], db_path=_db_path())
    return render_template(
        "dashboard.html",
        stats=stats,
        text_model_info=get_text_model_info(),
        image_model_info=get_image_model_info(),
    )


@app.route("/scanner", methods=["GET"])
@login_required
def scanner():
    """Render the multimodal spam scanner page."""
    requested_mode = (request.args.get("mode") or "both").strip().lower()
    active_mode = requested_mode if requested_mode in {"text", "image", "both"} else "both"
    return render_template(
        "scanner.html",
        active_mode=active_mode,
        text_model_info=get_text_model_info(),
        image_model_info=get_image_model_info(),
    )


@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    """Handle HTML form scan submissions, persist to SQLite, and show result.html."""
    raw_text = (request.form.get("text_message") or "").strip()
    scan_mode = (request.form.get("scan_mode") or "auto").strip().lower()
    uploaded_file = request.files.get("image_file")

    try:
        overall, results, image_preview, scan_record = _execute_and_save_scan(
            user_id=g.user["id"],
            raw_text=raw_text,
            uploaded_file=uploaded_file,
            scan_mode=scan_mode,
        )
    except ValueError as exc:
        active_mode = scan_mode if scan_mode in {"text", "image", "both"} else "both"
        return (
            render_template(
                "scanner.html",
                error=str(exc),
                previous_text=raw_text,
                active_mode=active_mode,
                text_model_info=get_text_model_info(),
                image_model_info=get_image_model_info(),
            ),
            400,
        )
    except Exception:
        active_mode = scan_mode if scan_mode in {"text", "image", "both"} else "both"
        return (
            render_template(
                "scanner.html",
                error="An unexpected error occurred while analyzing your submission. Please try again.",
                previous_text=raw_text,
                active_mode=active_mode,
                text_model_info=get_text_model_info(),
                image_model_info=get_image_model_info(),
            ),
            500,
        )

    return render_template(
        "result.html",
        overall=overall,
        results=results,
        image_preview=image_preview,
        scan_record=scan_record,
    )


@app.route("/api/analyze", methods=["POST"])
@login_required
def api_analyze():
    """JSON API endpoint for AJAX and programmatic text/image/multimodal checks."""
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        raw_text = str(payload.get("text_message") or "").strip()
        scan_mode = str(payload.get("scan_mode") or "auto").strip().lower()
    else:
        raw_text = (request.form.get("text_message") or "").strip()
        scan_mode = (request.form.get("scan_mode") or "auto").strip().lower()

    uploaded_file = request.files.get("image_file")

    try:
        overall, results, image_preview, scan_record = _execute_and_save_scan(
            user_id=g.user["id"],
            raw_text=raw_text,
            uploaded_file=uploaded_file,
            scan_mode=scan_mode,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Unexpected internal analysis error."}), 500

    stats = db.get_user_dashboard_stats(g.user["id"], db_path=_db_path())
    return jsonify({
        "overall": overall,
        "results": results,
        "image_preview": image_preview,
        "scan_record": scan_record,
        "analytics": stats,
    })


@app.route("/history", methods=["GET"])
@login_required
def history():
    """Display the logged-in user's personal scan history with filters."""
    verdict_filter = (request.args.get("verdict") or "all").strip().lower()
    modality_filter = (request.args.get("modality") or "all").strip()
    search_query = (request.args.get("q") or "").strip()

    records = db.get_user_scan_history(
        user_id=g.user["id"],
        verdict_filter=verdict_filter,
        modality_filter=modality_filter,
        search_query=search_query,
        db_path=_db_path(),
    )
    return render_template(
        "history.html",
        records=records,
        verdict_filter=verdict_filter,
        modality_filter=modality_filter,
        search_query=search_query,
    )


@app.route("/history/<int:scan_id>", methods=["GET"])
@login_required
def history_detail(scan_id: int):
    """Display a single saved scan record belonging strictly to the logged-in user."""
    record = db.get_scan_by_id_for_user(scan_id, g.user["id"], db_path=_db_path())
    if record is None:
        abort(404)

    is_spam = record["prediction"] == "Spam"
    is_suspicious = record["prediction"] == "Suspicious"
    classification = "SPAM" if is_spam else ("SUSPICIOUS" if is_suspicious else "SAFE")
    is_image_only = record["modality"] == "Image Only"
    has_saved_probs = record["spam_probability"] is not None and record["ham_probability"] is not None
    saved_spam_prob = float(record["spam_probability"]) if record["spam_probability"] is not None else None
    saved_ham_prob = float(record["ham_probability"]) if record["ham_probability"] is not None else None
    saved_conf = (
        round(max(saved_spam_prob, saved_ham_prob), 1)
        if saved_spam_prob is not None and saved_ham_prob is not None
        else None
    )

    risk_level, risk_tone = _derive_risk_meta(
        is_spam,
        saved_spam_prob if (is_spam or is_suspicious) and saved_spam_prob is not None else record["confidence_score"],
        is_heuristic=not has_saved_probs,
        is_suspicious=is_suspicious,
    )
    overall = {
        "classification": classification,
        "label": record["prediction"],
        "is_spam": is_spam,
        "is_suspicious": is_suspicious,
        "mode_label": record["modality"],
        "primary_score": record["confidence_score"],
        "primary_score_label": (
            "Prediction Confidence" if has_saved_probs else "Visual Heuristic Risk Score"
        ),
        "confidence": saved_conf if has_saved_probs else None,
        "prediction_confidence": saved_conf if has_saved_probs else None,
        "spam_probability": saved_spam_prob if has_saved_probs else None,
        "ham_probability": saved_ham_prob if has_saved_probs else None,
        "non_spam_probability": saved_ham_prob if has_saved_probs else None,
        "heuristic_score": record["confidence_score"] if is_image_only else None,
        "probability_supported": has_saved_probs,
        "confidence_note": (
            get_image_model_info()["note"]
            if is_image_only
            else (
                "Saved multimodal scan record combining text and multi-stage image analysis."
                if record["modality"] == "Multimodal"
                else None
            )
        ),
        "risk_level": risk_level,
        "risk_tone": risk_tone,
        "summary": (
            "Stored scan result flagged as SPAM."
            if is_spam
            else (
                "Stored scan result flagged as SUSPICIOUS."
                if is_suspicious
                else "Stored scan result classified as SAFE (Not Spam)."
            )
        ),
    }

    synthetic_results: list[dict[str, Any]] = []
    if record["submitted_text"]:
        text_is_spam = (saved_spam_prob or 0.0) > SPAM_PROBABILITY_THRESHOLD
        synthetic_results.append({
            "modality": "Text",
            "method": "Trained Starter ML Model (L2 TF-IDF + Multinomial Naive Bayes)",
            "classification": "SPAM" if text_is_spam else "SAFE",
            "label": "Spam" if text_is_spam else "Not Spam",
            "is_spam": text_is_spam,
            "is_suspicious": False,
            "confidence": saved_conf,
            "prediction_confidence": saved_conf,
            "confidence_label": "Prediction Confidence",
            "spam_probability": saved_spam_prob if saved_spam_prob is not None else 0.0,
            "ham_probability": saved_ham_prob if saved_ham_prob is not None else 0.0,
            "non_spam_probability": saved_ham_prob if saved_ham_prob is not None else 0.0,
            "probability_supported": has_saved_probs,
            "confidence_note": None,
            "input_preview": record["submitted_text"],
            "signals": [s for s in record["signals"] if s.startswith("[Text]")] or record["signals"],
            "model_note": get_text_model_info()["note"],
        })
    if record["image_filename"]:
        img_has_probs = is_image_only and has_saved_probs
        synthetic_results.append({
            "modality": "Image",
            "method": "Multi-Stage AI Pipeline (RapidOCR + Text ML + Visual Logistic Classifier + QR/URL)",
            "classification": classification,
            "label": record["prediction"],
            "is_spam": is_spam,
            "is_suspicious": is_suspicious,
            "confidence": saved_conf if img_has_probs else None,
            "prediction_confidence": saved_conf if img_has_probs else None,
            "spam_probability": saved_spam_prob if img_has_probs else None,
            "ham_probability": saved_ham_prob if img_has_probs else None,
            "non_spam_probability": saved_ham_prob if img_has_probs else None,
            "probability_supported": img_has_probs,
            "heuristic_score": record["confidence_score"] or 0.0,
            "confidence_label": "Prediction Confidence" if img_has_probs else "Image Risk Score",
            "confidence_note": get_image_model_info()["note"],
            "filename": record["image_filename"],
            "dimensions": "Saved in history",
            "format": record["image_filename"].rsplit(".", 1)[-1].upper() if "." in record["image_filename"] else "IMG",
            "signals": [s for s in record["signals"] if s.startswith("[Image]")] or record["signals"],
            "model_note": get_image_model_info()["note"],
        })

    return render_template(
        "result.html",
        overall=overall,
        results=synthetic_results,
        image_preview=None,
        scan_record=record,
        from_history=True,
    )


@app.route("/history/<int:scan_id>/delete", methods=["POST"])
@login_required
def delete_history_item(scan_id: int):
    """Delete a single scan record belonging to the logged-in user."""
    deleted = db.delete_scan_for_user(scan_id, g.user["id"], db_path=_db_path())
    if not deleted:
        abort(404)
    flash("Scan record deleted from your history.", "success")
    return redirect(url_for("history"))


@app.route("/api/history", methods=["GET"])
@login_required
def api_history():
    """Return the logged-in user's scan history and dashboard analytics as JSON."""
    records = db.get_user_scan_history(g.user["id"], db_path=_db_path())
    stats = db.get_user_dashboard_stats(g.user["id"], db_path=_db_path())
    return jsonify({"history": records, "analytics": stats})


@app.route("/api/history/clear", methods=["POST"])
@login_required
def api_clear_history():
    """Clear only the logged-in user's scan history."""
    deleted_count = db.clear_user_scan_history(g.user["id"], db_path=_db_path())
    redirect_to = request.form.get("redirect_to")
    if redirect_to in {"history", "settings", "dashboard"}:
        flash(f"Cleared {deleted_count} scan record(s) from your history.", "success")
        return redirect(url_for(redirect_to))

    stats = db.get_user_dashboard_stats(g.user["id"], db_path=_db_path())
    return jsonify({
        "message": f"Cleared {deleted_count} scan record(s).",
        "history": [],
        "analytics": stats,
    })


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """View and update the logged-in user's profile information."""
    stats = db.get_user_dashboard_stats(g.user["id"], db_path=_db_path())

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()

        username_err = _validate_username(username)
        if username_err:
            return render_template("profile.html", error=username_err, stats=stats), 400

        if not _validate_email(email):
            return render_template(
                "profile.html",
                error="Please enter a valid email address.",
                stats=stats,
            ), 400

        existing = db.get_user_by_email(email, db_path=_db_path())
        if existing is not None and existing["id"] != g.user["id"]:
            return render_template(
                "profile.html",
                error="Another account is already using that email address.",
                stats=stats,
            ), 409

        try:
            updated_user = db.update_user_profile(g.user["id"], username, email, db_path=_db_path())
        except db.DuplicateEmailError:
            return render_template(
                "profile.html",
                error="Another account is already using that email address.",
                stats=stats,
            ), 409
        if updated_user is not None:
            g.user = updated_user
        flash("Your profile has been updated.", "success")
        return redirect(url_for("profile"))

    return render_template("profile.html", stats=stats)


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    """Allow the logged-in user to change their password and manage account data."""
    if request.method == "POST":
        current_password = request.form.get("current_password") or ""
        new_password = request.form.get("new_password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        user_with_hash = db.get_user_with_hash_by_id(g.user["id"], db_path=_db_path())
        if not user_with_hash or not check_password_hash(user_with_hash["password_hash"], current_password):
            return render_template(
                "settings.html",
                error="Current password is incorrect.",
            ), 400

        if len(new_password) < 8:
            return render_template(
                "settings.html",
                error="New password must be at least 8 characters long.",
            ), 400

        if new_password != confirm_password:
            return render_template(
                "settings.html",
                error="New password and confirmation do not match.",
            ), 400

        db.update_user_password(
            g.user["id"],
            generate_password_hash(new_password),
            db_path=_db_path(),
        )
        flash("Your password has been updated securely.", "success")
        return redirect(url_for("settings"))

    return render_template("settings.html")


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    """Return a friendly error when an uploaded image exceeds MAX_UPLOAD_MB."""
    message = f"Uploaded file is too large. Maximum allowed size is {MAX_UPLOAD_MB} MB."
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), 413
    flash(message, "error")
    return redirect(url_for("scanner") if g.user else url_for("landing")), 413


@app.errorhandler(404)
def handle_not_found(_error):
    """Return clean 404 JSON or HTML responses."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Resource not found."}), 404
    return render_template("error.html", code=404, message="The requested page or scan record was not found."), 404


@app.errorhandler(403)
def handle_forbidden(_error):
    """Return clean 403 JSON or HTML responses."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Access forbidden or invalid CSRF token."}), 403
    return render_template("error.html", code=403, message="Access denied or security verification failed."), 403


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
