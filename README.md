# ShieldAI — AI-Powered Multimodal Spam Detection

ShieldAI is a beginner-friendly, full-stack Python and Flask cybersecurity web application for analyzing **text messages**, **images**, and **multimodal (text + image)** submissions, complete with user authentication, SQLite scan history, an interactive analytics dashboard, and strict security controls.

---

## Key Features

- **User Authentication & Security**:
  - Registration, login, and logout (`POST /logout`).
  - Salted password hashing using `Werkzeug` (`generate_password_hash` / `check_password_hash`).
  - Email format validation, password confirmation, and duplicate email prevention.
  - Session-based CSRF protection on all forms and `POST` API requests.
  - Protected routes (`@login_required`), parameterized SQLite queries, and `HttpOnly` / `SameSite=Lax` session cookies.
- **SQLite Database (`database.py`)**:
  - `users` table (`id`, `username`, `email`, `password_hash`, `created_at`).
  - `scan_history` table (`id`, `user_id`, `modality`, `submitted_text`, `image_filename`, `prediction`, `spam_probability`, `ham_probability`, `confidence_score`, `signals_json`, `created_at`) linked via foreign key to `users(id)`.
  - Strict per-user isolation: users can view, filter, inspect, and delete only their own scan history.
- **Interactive User Dashboard & Pages**:
  - Landing page (`/`), Login (`/login`), Registration (`/register`), User Dashboard (`/dashboard`), Spam Scanner (`/scanner`), Scan Results (`/analyze`, `/history/<id>`), Scan History (`/history`), User Profile (`/profile`), and Settings (`/settings`).
  - Interactive Canvas charts (Spam vs. Safe Donut chart and Modality Breakdown Bar chart) populated directly from SQLite.
- **Three Dedicated Detection Modes**:
  - **Text Only (`backend/model/text_model.py`)**: `scikit-learn` Word + Char TF-IDF + Multinomial Naive Bayes classifier trained at startup on a 126-sample built-in starter dataset (37 Spam, 89 Not Spam). Displays ML confidence, Spam/Not Spam probability bars, and detected clues.
  - **Image Only (`backend/model/image_model.py`)**: `Pillow` + `NumPy` **Visual Heuristic Analyzer** (not a trained deep-learning CNN). Inspects edge/text contrast, QR/binary patterns, promotional color saturation, and banner aspect ratio, reporting a clearly labeled **Visual Heuristic Risk Score**.
  - **Multimodal (Text + Image)**: Evaluates both modalities together and records the combined verdict to SQLite.

---

## Project Structure

```text
multimodal_spam_detection/
│
├── backend/
│   ├── __init__.py             # Marks backend as a Python package
│   ├── app.py                  # Flask application, auth, CSRF, routes, and error handlers
│   ├── database.py             # SQLite initialization, parameterized queries, and analytics
│   └── model/
│       ├── __init__.py         # Exports text and image analyzers
│       ├── text_model.py       # Starter ML text classifier (TF-IDF + Multinomial Naive Bayes)
│       └── image_model.py      # Visual heuristic image analyzer (Pillow + NumPy)
│
├── frontend/
│   ├── templates/
│   │   ├── base.html           # Shared responsive navbar, sidebar, CSRF meta, and flash alerts
│   │   ├── landing.html        # Public landing page
│   │   ├── login.html          # Sign-in page
│   │   ├── register.html       # Registration page
│   │   ├── dashboard.html      # User analytics dashboard with interactive Canvas charts
│   │   ├── scanner.html        # 3-mode multimodal spam scanner
│   │   ├── result.html         # Detailed scan result & probability breakdown
│   │   ├── history.html        # Filterable personal scan history table
│   │   ├── profile.html        # Profile details and update form
│   │   ├── settings.html       # Password update and data management
│   │   └── error.html          # Clean 403 / 404 error view
│   └── static/
│       ├── css/
│       │   └── style.css       # Dark navy, cyan & electric blue responsive UI
│       └── js/
│           └── script.js       # Sidebar drawer, interactive charts, drag-and-drop & AJAX scanner
│
├── requirements.txt            # Python dependencies
├── README.md                   # Setup, security, and usage guide
└── .gitignore                  # Ignores venv/, __pycache__/, *.db, and OS artifacts
```

---

## Installation and Startup on Windows

1. **Open PowerShell** in the project directory:
   ```powershell
   cd C:\Users\Sarib\OneDrive\Pictures\Desktop\multimodal_spam_detection
   ```

2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt: `venv\Scripts\activate.bat`.)*

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. *(Optional)* **Configure a persistent secret key** (recommended outside local dev):
   ```powershell
   $env:SHIELDAI_SECRET_KEY = "replace-with-a-long-random-secret-key"
   ```

5. **Run the application**:
   ```powershell
   python backend/app.py
   ```
   SQLite automatically creates `shieldai.db` in the project root on startup with the `users` and `scan_history` tables.

6. **Open your browser** and visit:
   ```text
   http://127.0.0.1:5000
   ```
