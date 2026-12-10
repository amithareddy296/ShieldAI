"""
Text Spam Detection Module for ShieldAI.

Uses a scikit-learn Machine Learning pipeline combining word and character
n-gram TF-IDF features with Multinomial Naive Bayes, trained at startup on
a curated built-in starter dataset of labeled Spam and Not Spam messages.
"""

from __future__ import annotations

import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

# Built-in starter dataset (label: 1 = Spam, 0 = Not Spam).
# For higher real-world accuracy, replace or expand this with a larger
# public corpus such as the UCI SMS Spam Collection.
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

    # --- Not Spam / Ham examples (0) ---
    ("Hey, are we still meeting for coffee at 4 PM today?", 0),
    ("Please find the attached quarterly project report for tomorrow's team review.", 0),
    ("Happy birthday! Wishing you a wonderful year ahead filled with health and happiness.", 0),
    ("Mom asked if you can pick up milk and bread on your way home.", 0),
    ("The Flask server is running locally on port 5000. Let me know once you test the form.", 0),
    ("Your dentist appointment with Dr. Patel is scheduled for Thursday at 10:30 AM.", 0),
    ("Thanks for sending over the lecture notes! That helped a lot with the assignment.", 0),
    ("Can you review my pull request when you have a few minutes this afternoon?", 0),
    ("Flight AI-204 departs from Terminal 2 at 6:45 PM. Please arrive two hours early.", 0),
    ("I will be 10 minutes late because of traffic near Main Street.", 0),
    ("Reminder: Our weekly standup meeting starts in 15 minutes in Conference Room B.", 0),
    ("Did you watch the match last night? What a comeback in the final quarter!", 0),
    ("Your library book 'Python Crash Course' is due back this Friday.", 0),
    ("Let's plan dinner this weekend with Sarah and Omar if everyone is free.", 0),
    ("Hi, could you share the recipe for the pasta you made yesterday?", 0),
    ("The weather forecast says it might rain tomorrow morning, so bring an umbrella.", 0),
    ("Just checking in to see if you arrived home safely.", 0),
    ("Our Python study group meets every Wednesday evening in the main campus hall.", 0),
    ("I pushed the bug fix to the repository and all unit tests are passing now.", 0),
    ("Thank you for your order at BookWorld. Your receipt is #BW-4821.", 0),
    ("Good morning! Don't forget we have a science presentation first period.", 0),
    ("Can you call me back when you're out of your meeting?", 0),
    ("I uploaded the photos from the graduation ceremony to our shared family folder.", 0),
    ("Please submit your lab report by Monday at 5 PM through the student portal.", 0),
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
    """Train a word + character n-gram TF-IDF + Multinomial Naive Bayes pipeline."""
    texts = [text for text, _ in STARTER_DATASET]
    labels = [label for _, label in STARTER_DATASET]

    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])

    pipeline = Pipeline([
        ("features", features),
        ("classifier", MultinomialNB(alpha=0.25)),
    ])
    pipeline.fit(texts, labels)
    return pipeline


_TEXT_PIPELINE: Pipeline = _train_starter_model()


def get_text_model_info() -> dict[str, Any]:
    """Return metadata describing the text spam model honestly."""
    spam_count = sum(1 for _, label in STARTER_DATASET if label == 1)
    ham_count = sum(1 for _, label in STARTER_DATASET if label == 0)
    return {
        "name": "Word + Char TF-IDF + Multinomial Naive Bayes",
        "is_trained_ml": True,
        "dataset_size": len(STARTER_DATASET),
        "spam_samples": spam_count,
        "ham_samples": ham_count,
        "note": (
            f"Trained at startup on a built-in starter dataset of {len(STARTER_DATASET)} "
            f"labeled messages ({spam_count} spam, {ham_count} not spam). "
            "Accuracy will improve significantly when retrained on a larger corpus."
        ),
    }


def _extract_text_signals(text: str) -> list[str]:
    """Collect simple human-readable clues found in the message text."""
    signals: list[str] = []
    lower_text = text.lower()

    matched_keywords = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower_text]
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
    ham_prob = float(probabilities[0]) * 100.0
    spam_prob = float(probabilities[1]) * 100.0

    # Strict > 50.0 avoids flagging neutral 50/50 ties as Spam
    is_spam = spam_prob > 50.0
    label = "Spam" if is_spam else "Not Spam"
    confidence = round(spam_prob if is_spam else ham_prob, 1)

    return {
        "modality": "Text",
        "label": label,
        "is_spam": is_spam,
        "confidence": confidence,
        "confidence_label": "ML Model Confidence",
        "spam_probability": round(spam_prob, 1),
        "ham_probability": round(ham_prob, 1),
        "signals": _extract_text_signals(cleaned),
        "method": "Trained Starter ML Model (Word+Char TF-IDF + Multinomial Naive Bayes)",
        "model_note": get_text_model_info()["note"],
    }
