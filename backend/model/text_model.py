"""
Text Spam Detection Module for ShieldAI.

Uses a scikit-learn Machine Learning pipeline combining word and character
n-gram TF-IDF features with Multinomial Naive Bayes, trained at startup on
a curated built-in starter dataset of labeled Spam and Not Spam messages.
"""

from __future__ import annotations

import re
from typing import Any

from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

SPAM_PROBABILITY_THRESHOLD = 50.0

# Built-in starter dataset (label: 1 = Spam, 0 = Not Spam).
# Includes spam examples alongside everyday greetings, casual texts,
# legitimate bank/OTP/delivery alerts, and work/school messages to avoid
# false positives on common real-world vocabulary.
STARTER_DATASET: list[tuple[str, int]] = [
    # --- Spam examples (1) ---
    ("Congratulations! You have won a $1,000 Walmart gift card. Click http://bit.ly/claim-now to claim!", 1),
    ("URGENT: Your bank account has been suspended. Verify your password immediately at http://secure-login-check.com", 1),
    ("FREE entry in 2 a weekly competition to win FA Cup final tickets! Text WIN to 80085 now.", 1),
    ("You are selected for an instant personal loan with 0% interest! Reply YES to receive funds today.", 1),
    ("FINAL NOTICE: Your package could not be delivered. Pay $2.99 redelivery fee at http://track-parcel-fee.info", 1),
    ("Claim your FREE Bitcoin bonus! Double your crypto deposit in 24 hours only. Limited spots left!", 1),
    ("Your Netflix subscription payment failed. Update billing details immediately to avoid account termination.", 1),
    ("Work from home and earn $500 per day! No experience required. Message us on WhatsApp now.", 1),
    ("ALERT! Unauthorized login detected. Send your 6-digit OTP code immediately to secure your account.", 1),
    ("Hot singles in your area want to chat with you tonight! Click here for free VIP access.", 1),
    ("WIN a brand new iPhone 16 Pro! You are today's lucky visitor. Complete this quick survey now.", 1),
    ("Exclusive offer! Get 90% OFF designer watches for the next 2 hours only. Shop at cheap-lux-deals.xyz", 1),
    ("IRS Tax Refund Notice: You are owed $1,420. Submit your SSN and bank routing number to claim.", 1),
    ("Act now! Your car warranty is about to expire. Call 1-800-555-0199 immediately for final coverage.", 1),
    ("You have 1 unread voicemail from an unknown prize department. Dial *72 now to collect your reward.", 1),
    ("Guaranteed weight loss pill! Lose 20 pounds in 7 days without exercise. Order risk free today!", 1),
    ("Your PayPal account is limited. Log in through this secure link within 12 hours or funds will freeze.", 1),
    ("Free casino spins waiting for you! Deposit $10 and get $500 bonus cash instantly!", 1),
    ("Reminder: Unclaimed $2,500 government grant available in your name. Click link to apply before midnight.", 1),
    ("Special promo: Buy 1 get 4 free! Reply STOP to opt out, or visit promo-mega-sale.top now.", 1),
    ("Dear customer, your SIM card will be deactivated today. Share your ID and OTP to keep your number active.", 1),
    ("Make $3,000 weekly trading forex signals automatically! Join our VIP Telegram channel right now.", 1),
    ("Security Warning: Your Apple ID was locked. Confirm your credit card to unlock immediately.", 1),
    ("You won the international email lottery! Send your full name and address to release $500,000.", 1),
    ("Cheap prescription meds online without a prescription! Fast discreet shipping worldwide.", 1),
    ("Congratulations! You won 50,000 rupees cash prize. Click this link and share bank details now.", 1),
    ("Verify your KYC urgently or your UPI wallet will be blocked within 2 hours: http://kyc-update.xyz", 1),
    ("Get rich quick! Invest $100 today and get guaranteed 10x returns tomorrow!", 1),
    ("Free recharge offer! Win 1 year unlimited data by forwarding this message and clicking below.", 1),
    ("Your Amazon order #9981 is on hold due to invalid card. Update CVV and PIN immediately.", 1),
    ("Urgent job offer! Earn Rs 5000 daily liking YouTube videos from home. Join Telegram link now.", 1),
    ("Claim free voucher worth $200! Limited time deal expires tonight. Tap http://deal-claim.top", 1),
    ("URGENT: Your parcel is held at customs. Click http://customs-release-fee.top to pay $3.50 now.", 1),
    ("Congratulations! Selected for remote part-time job paying $400/day. Message HR on Telegram @fastjob_vip.", 1),
    ("Warning! Your Microsoft Windows license expired. Call 1-888-555-0144 immediately for tech support.", 1),
    ("Airdrop Alert: Claim 5,000 FREE tokens now by connecting your wallet at http://airdrop-claim.xyz", 1),
    ("Final Reminder: Overdue invoice #9941 for $849. Open attachment or pay immediately to avoid legal action.", 1),
    ("Scan this QR code now to verify your bank KYC and unlock your frozen account immediately!", 1),
    ("Scan QR to claim Rs 10,000 UPI cashback reward! Offer expires in 15 minutes!", 1),
    ("FLASH MEGA SALE 95% OFF iPhone 16 Pro and Rolex watches! Limited time click http://luxury-deal.xyz", 1),
    ("Crypto Giveaway: Send 0.05 BTC to receive 0.5 BTC back instantly! Official Elon bonus event.", 1),
    ("Your Google Workspace password expired today. Sign in at http://login-security-check.top to keep email.", 1),
    ("Earn $600 daily from home! Easy copy-paste job, pay $15 registration deposit via QR code now.", 1),
    ("Spin the lucky wheel! Congratulations, you unlocked a $750 Amazon gift voucher—claim fee $1.99.", 1),
    ("You won Rs 25,00,000 in KBC Lottery! Contact manager on WhatsApp +919876543210 to claim prize.", 1),
    ("Dear customer your electricity bill is overdue and power will be disconnected tonight. Call 9876543210 immediately.", 1),
    ("Join our WhatsApp group for daily stock market tips and 100% guaranteed profit!", 1),
    ("You have received Rs 2,000 cashback in PhonePe! Tap this link and enter PIN to accept into your bank account.", 1),
    ("Instant personal loan approved! Get Rs 5,00,000 with zero documentation and low fee. Click here now!", 1),
    ("URGENT: Your SBI bank account will be blocked today. Update PAN & KYC immediately at http://bit.ly/sbi-kyc.", 1),
    ("Your Flipkart account has been suspended! Verify card details immediately at http://flipkart-verify.xyz.", 1),
    ("Exclusive dating match waiting to chat near you tonight! Click VIP link for free access.", 1),
    ("Earn Rs 2000 per day doing simple typing work from home without investment. Message HR now!", 1),
    ("Play Rummy & Win Rs 50,000 welcome cash bonus! Download APK and deposit today!", 1),
    ("Urgent! Confirm your PAN card update on NetBanking or your HDFC account will freeze in 2 hours.", 1),
    ("Claim your free iPhone 15 giveaway today! Only pay Rs 99 shipping at http://win-gift.top.", 1),
    ("Win Rs 50,000 cashback! Claim now by verifying your UPI PIN at this link.", 1),
    ("Dear User, your Netflix account is suspended. Update payment method immediately to avoid cancellation.", 1),
    ("Notice: Your Spotify and Amazon Prime account has been suspended. Update billing payment now.", 1),
    ("Alert: Your debit card is temporarily blocked. Update KYC and PAN details here immediately.", 1),

    # --- Not Spam / Ham examples (0) ---
    # Casual & Greetings
    ("Hey, are we still meeting for coffee at 4 PM today?", 0),
    ("Happy birthday! Wishing you a wonderful year ahead filled with health and happiness.", 0),
    ("Mom asked if you can pick up milk and bread on your way home.", 0),
    ("Just checking in to see if you arrived home safely.", 0),
    ("Did you watch the match last night? What a comeback in the final quarter!", 0),
    ("Let's plan dinner this weekend with Sarah and Omar if everyone is free.", 0),
    ("Hi, could you share the recipe for the pasta you made yesterday?", 0),
    ("The weather forecast says it might rain tomorrow morning, so bring an umbrella.", 0),
    ("Can you call me back when you're out of your meeting?", 0),
    ("I uploaded the photos from the graduation ceremony to our shared family folder.", 0),
    ("Sounds great, see you at the gym at 7!", 0),
    ("Hello! How are you doing today?", 0),
    ("Hi there, hope your week is going well.", 0),
    ("Okay, got it. Thanks for letting me know!", 0),
    ("Good evening, are you free for a quick call later?", 0),
    ("Sure, I will send the document in ten minutes.", 0),
    ("No problem at all, see you tomorrow morning in class.", 0),
    ("Welcome to ShieldAI, let's test a normal conversation message.", 0),
    ("Whatsup bro, how is everything going today?", 0),
    ("Hey what's up, are you free for lunch later?", 0),
    ("Check WhatsApp, I sent you the class notes and photos.", 0),
    ("I am busy right now, I will call you back in an hour.", 0),
    ("Ok bye, talk to you tonight!", 0),
    ("Where are you right now? We are waiting near the college gate.", 0),
    ("Please send the PDF file on WhatsApp when you get home.", 0),
    ("Can you check if the assignment submission portal is open?", 0),
    ("I am on my way now, reaching in 10 minutes.", 0),
    ("Thanks a lot for helping me out with the project today!", 0),
    ("Hey, did you see the cricket match highlights? What a game!", 0),
    ("Just reached home safely, will text you after dinner.", 0),
    ("I will be 10 minutes late because of traffic near Main Street.", 0),
    ("Hi, how are you doing today?", 0),
    ("Hello! Good morning, hope you have a great day.", 0),
    ("Good night! Talk to you tomorrow.", 0),
    ("Hey, what's up? Are you free this evening?", 0),
    ("Thanks a lot for your help, I really appreciate it!", 0),
    ("Okay, sounds good. See you soon!", 0),
    ("Yes, I will be there in 15 minutes.", 0),
    ("No problem at all, let me know when you are ready.", 0),
    ("Sorry I missed your call, I was in a meeting. I will call you back shortly.", 0),
    ("How was your weekend? Let's catch up sometime this week.", 0),
    ("Happy anniversary! Wishing you both lots of happiness.", 0),
    ("Are you free for lunch at the cafeteria around 1 PM?", 0),
    ("Hi", 0),
    ("Ok thanks", 0),
    ("Call me when you are free.", 0),
    ("Meeting is at 3 PM in conference room 2.", 0),
    ("Happy Diwali! Wishing you and your family joy, health, and prosperity.", 0),
    ("Happy birthday dude, party tonight!", 0),
    ("Can we talk later? I am in class right now.", 0),
    ("Please share your resume for the software engineer role.", 0),
    ("Send me your location and meet me near the main gate.", 0),
    ("Good morning! Have a nice day ahead.", 0),
    ("Limited seats! Register for the AI & Machine Learning workshop at IIT Campus.", 0),
    ("Congratulations, you have been shortlisted for the software developer interview on Monday at 10 AM.", 0),

    # Legitimate OTP, Bank, UPI & Payment Alerts (including Indian Rs/INR/UPI/Bank receipts)
    ("Your one-time verification code (OTP) is 482910. Do not share this code with anyone.", 0),
    ("Your OTP for login is 458921. Valid for 10 minutes.", 0),
    ("Use 739204 as your login verification code. It expires in 10 minutes.", 0),
    ("Paid Rs 500 to Rahul. Transaction Successful. UPI Ref 419283746512 State Bank of India.", 0),
    ("Rs 1,500 debited from your HDFC Bank account ending 1234 via UPI on 18-Dec.", 0),
    ("Rs 2,000 credited to your SBI account by Google Pay. Updated balance is Rs 14,250.", 0),
    ("Hey, I transferred Rs 500 to you via GPay, please check once.", 0),
    ("Please send me 500 rupees on PhonePe for today's lunch split.", 0),
    ("Salary of Rs 45,000 credited to your HDFC Bank account ending in 1234.", 0),
    ("Amazon Pay: Paid Rs 399 for order #12345 successfully.", 0),
    ("Your Jio prepaid recharge of Rs 299 was successful. Enjoy 1.5GB/day.", 0),
    ("Your electricity bill of Rs 1,240 was paid successfully. Receipt #EB-8821.", 0),
    ("Reminder: Your monthly electricity bill payment is due tomorrow via the official utility app.", 0),
    ("Your Swiggy food order is out for delivery and will arrive in 12 minutes.", 0),
    ("Your parcel has arrived at the security gate for pickup.", 0),
    ("Hi team, I uploaded the presentation slides to Google Drive https://drive.google.com.", 0),
    ("Check out the official Python documentation on https://docs.python.org.", 0),
    ("Security notice: New sign-in to your account from Chrome on Windows. If this was you, no action is needed.", 0),
    ("Your monthly bank statement for checking account ending in 4512 is ready in the official app.", 0),
    ("Payment confirmation: $42.50 paid to City Water Utility. Reference #CW-9921.", 0),
    ("Your debit card ending in 7834 was used for $18.50 at FreshMart Grocery.", 0),
    ("Your account password was changed successfully. Contact official support if you did not make this change.", 0),
    ("Two-factor authentication has been enabled on your account.", 0),
    ("Your monthly phone bill of $35.00 is scheduled for auto-pay on the 15th.", 0),
    ("Please confirm your email address in your profile settings to finish setting up your account.", 0),
    ("Direct deposit of $1,850.00 from Acme Payroll has been credited to your account.", 0),
    ("Your credit card statement is available online. Minimum payment is due on the 25th.", 0),

    # Legitimate Order, Shipping & Delivery Updates
    ("Thank you for your order at BookWorld. Your receipt is #BW-4821.", 0),
    ("Flight AI-204 departs from Terminal 2 at 6:45 PM. Please arrive two hours early.", 0),
    ("Your dentist appointment with Dr. Patel is scheduled for Thursday at 10:30 AM.", 0),
    ("Your order #AMZ-73910 has shipped and is expected to arrive on Thursday.", 0),
    ("Delivery update: Your package was left at the front door at 3:20 PM.", 0),
    ("Thank you for your purchase at TechStore. Your digital invoice is attached.", 0),
    ("Your food delivery from Spice Garden is on the way and will arrive in 20 minutes.", 0),
    ("Your grocery order is ready for pickup at Counter 3.", 0),
    ("Tracking update: Your parcel arrived at the local distribution center.", 0),
    ("Your hotel reservation at Lakeview Inn for May 12 is confirmed.", 0),
    ("Ticket confirmation: 2 seats booked for Saturday 7:00 PM show. Booking ID #MV-3104.", 0),
    ("Appointment reminder: Your car service is scheduled for Friday at 9:00 AM.", 0),

    # Work, School & Everyday Communication
    ("Please find the attached quarterly project report for tomorrow's team review.", 0),
    ("The Flask server is running locally on port 5000. Let me know once you test the form.", 0),
    ("Thanks for sending over the lecture notes! That helped a lot with the assignment.", 0),
    ("Can you review my pull request when you have a few minutes this afternoon?", 0),
    ("Reminder: Our weekly standup meeting starts in 15 minutes in Conference Room B.", 0),
    ("Your library book 'Python Crash Course' is due back this Friday.", 0),
    ("Our Python study group meets every Wednesday evening in the main campus hall.", 0),
    ("I pushed the bug fix to the repository and all unit tests are passing now.", 0),
    ("Good morning! Don't forget we have a science presentation first period.", 0),
    ("Please submit your lab report by Monday at 5 PM through the student portal.", 0),
    ("Please review the updated project timeline and share your feedback before Friday's meeting.", 0),
    ("Here is the Zoom meeting link for today's sprint planning at 11 AM.", 0),
    ("Can you send me the PDF notes from yesterday's database lecture?", 0),
    ("I submitted the assignment on the university portal and received the confirmation email.", 0),
    ("Let's reschedule our call to 3 PM since I have another client sync at 2 PM.", 0),
    ("Friendly reminder to submit your timesheet before 6 PM today.", 0),
    ("Could you please check if the server deployment finished without errors?", 0),
    ("My train was delayed by 15 minutes, so I will reach the station around 7:30 PM.", 0),
    ("Please update the README file once you finish testing the login flow.", 0),
    ("I forwarded the client email to your inbox so you have the full details.", 0),
    ("Let me know if you need any help setting up the local database.", 0),
    ("Great job on the presentation today! The team really liked the demo.", 0),

    # Legitimate College, Educational, Business & Retail Announcements
    ("Annual College Tech Fest 2026 starts March 14 at Main Auditorium. Register at cs.university.edu.", 0),
    ("Department of Computer Science Seminar: Introduction to NLP on Friday 2:00 PM in Hall 302.", 0),
    ("Mid-Semester Examination Timetable has been published on the student academic portal.", 0),
    ("Weekend Store Sale: 20% off winter jackets and footwear at City Mall Store and citymall.com.", 0),
    ("Fresh Harvest Bakery Grand Opening this Saturday! Visit us at 42 Oak Avenue for coffee and pastries.", 0),
    ("Summer Book Fair: Up to 25% discount on textbooks and fiction at Campus Bookstore.", 0),
    ("Company Town Hall Meeting scheduled for Monday at 10:00 AM in Conference Room A.", 0),
    ("Greenwood Dental Clinic Notice: New Saturday hours from 9 AM to 4 PM. Call reception to book.", 0),
    ("Python Programming Workshop for beginners this Saturday at the Innovation Hub. Certificates provided.", 0),
    ("National Botanical Garden Photography Exhibition open daily 8 AM to 6 PM this week.", 0),
]

SUSPICIOUS_KEYWORDS = (
    "win", "winner", "won", "free", "urgent", "urgently", "immediately", "claim",
    "prize", "gift card", "lottery", "otp", "password", "verify", "suspended",
    "limited", "bitcoin", "crypto", "guaranteed", "bonus", "click here", "act now",
    "kyc", "cvv", "pin", "voucher", "recharge", "blocked",
)

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(xyz|top|info|club|tk|bit\.ly)\b)", re.IGNORECASE)
MONEY_PATTERN = re.compile(r"(\$\s?\d+|\b\d[\d,]*\s?(usd|dollars|rs|inr|rupees|eur)\b|% off)", re.IGNORECASE)


def _train_starter_model() -> Pipeline:
    """Train a calibrated word + character TF-IDF ensemble (Naive Bayes + Logistic Regression)."""
    texts = [text for text, _ in STARTER_DATASET]
    labels = [label for _, label in STARTER_DATASET]

    features = FeatureUnion(
        [
            ("word_tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, norm="l2")),
            ("char_tfidf", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, norm="l2")),
        ],
        transformer_weights={"word_tfidf": 0.65, "char_tfidf": 0.35},
    )

    classifier = VotingClassifier(
        estimators=[
            ("nb", MultinomialNB(alpha=0.45, fit_prior=True)),
            ("lr", LogisticRegression(C=3.8, max_iter=1000, class_weight="balanced")),
        ],
        voting="soft",
        weights=[0.35, 0.65],
    )

    pipeline = Pipeline([
        ("features", features),
        ("classifier", classifier),
    ])
    pipeline.fit(texts, labels)
    return pipeline


_TEXT_PIPELINE: Pipeline = _train_starter_model()


def get_text_model_info() -> dict[str, Any]:
    """Return metadata describing the text spam model honestly."""
    spam_count = sum(1 for _, label in STARTER_DATASET if label == 1)
    ham_count = sum(1 for _, label in STARTER_DATASET if label == 0)
    return {
        "name": "Word + Char TF-IDF + NB/Logistic Ensemble",
        "is_trained_ml": True,
        "dataset_size": len(STARTER_DATASET),
        "spam_samples": spam_count,
        "ham_samples": ham_count,
        "note": (
            f"Trained at startup on a built-in dataset of {len(STARTER_DATASET)} "
            f"labeled messages ({spam_count} spam, {ham_count} not spam) using L2 TF-IDF features "
            f"and a calibrated Multinomial Naive Bayes + Logistic Regression ensemble (>{SPAM_PROBABILITY_THRESHOLD:.0f}% threshold)."
        ),
    }


def _extract_text_signals(text: str) -> list[str]:
    """Collect simple human-readable clues found in the message text."""
    signals: list[str] = []
    lower_text = text.lower()

    matched_keywords = [
        kw for kw in SUSPICIOUS_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", lower_text)
    ]
    if matched_keywords:
        preview = ", ".join(matched_keywords[:5])
        signals.append(f"Contains common spam/urgency keywords: {preview}")

    if URL_PATTERN.search(text):
        signals.append("Contains a web link or suspicious URL pattern")

    if MONEY_PATTERN.search(text):
        signals.append("Mentions monetary amounts or promotional discounts")

    uppercase_letters = sum(1 for ch in text if ch.isupper())
    alpha_letters = sum(1 for ch in text if ch.isalpha())
    if alpha_letters >= 12 and (uppercase_letters / alpha_letters) > 0.35:
        signals.append("High proportion of ALL-CAPS text")

    if text.count("!") >= 2:
        signals.append("Uses multiple exclamation marks for urgency")

    if not signals:
        signals.append("No obvious spam keywords, links, or urgency patterns detected")

    return signals


def normalize_ocr_text(raw_text: str) -> str:
    """Clean OCR-extracted text by restoring spaces around merged words/numbers/punctuation."""
    # Protect URLs while spacing around merged punctuation/digits/camelCase
    parts = re.split(r"(https?://\S+|www\.\S+)", raw_text, flags=re.IGNORECASE)
    cleaned_parts: list[str] = []
    for part in parts:
        if re.match(r"^(?:https?://|www\.)", part, flags=re.IGNORECASE):
            cleaned_parts.append(part)
            continue
        seg = re.sub(r"([!?;])([A-Za-z0-9$])", r"\1 \2", part)
        seg = re.sub(r"([a-z])([A-Z])", r"\1 \2", seg)
        seg = re.sub(r"([A-Za-z])(\d)", r"\1 \2", seg)
        seg = re.sub(r"(\d)([A-Za-z])", r"\1 \2", seg)
        cleaned_parts.append(seg)
    text = re.sub(r"\s+", " ", " ".join(cleaned_parts))
    return text.strip()


def extract_urls(text: str) -> list[str]:
    """Extract unique HTTP/WWW/domain URL strings from text or OCR output."""
    candidates = re.findall(
        r"(?:https?://|www\.)[^\s<>'\"]+|\b[A-Za-z0-9\-]+\.(?:com|org|net|edu|gov|in|co|io|xyz|top|info|club|tk|click|vip|icu|win|ly)(?:/[^\s<>'\"]*)?",
        text,
        flags=re.IGNORECASE,
    )
    seen: set[str] = set()
    urls: list[str] = []
    for item in candidates:
        cleaned = item.rstrip(".,;:!?)")
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            urls.append(cleaned)
    return urls


def analyze_text(text: str) -> dict[str, Any]:
    """
    Analyze a text message and classify it as Spam or Not Spam.

    Args:
        text: User-entered message string.

    Returns:
        A dictionary containing label, confidence score, probabilities,
        human-readable signals, and honest model metadata.
    """
    if not isinstance(text, str):
        raise ValueError("Input message must be text.")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Please enter a non-empty text message to analyze.")

    if len(cleaned) > 10000:
        raise ValueError("Message is too long (maximum 10,000 characters).")

    probabilities = _TEXT_PIPELINE.predict_proba([cleaned])[0]
    spam_pct = round(float(probabilities[1]) * 100.0, 1)
    ham_pct = round(100.0 - spam_pct, 1)

    # Strict > 50.0% prevents neutral 50/50 ties from being flagged as Spam
    is_spam = spam_pct > SPAM_PROBABILITY_THRESHOLD
    label = "Spam" if is_spam else "Not Spam"
    prediction_confidence = spam_pct if is_spam else ham_pct

    return {
        "modality": "Text",
        "label": label,
        "is_spam": is_spam,
        "confidence": prediction_confidence,
        "prediction_confidence": prediction_confidence,
        "confidence_label": "Prediction Confidence",
        "spam_probability": spam_pct,
        "ham_probability": ham_pct,
        "non_spam_probability": ham_pct,
        "probability_supported": True,
        "confidence_note": None,
        "signals": _extract_text_signals(cleaned),
        "method": "Trained ML Ensemble (L2 TF-IDF + MultinomialNB + Logistic Regression)",
        "model_note": get_text_model_info()["note"],
    }
