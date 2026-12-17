"""Model package for ShieldAI multimodal spam detection."""

from .text_model import SPAM_PROBABILITY_THRESHOLD, analyze_text, get_text_model_info
from .image_model import analyze_image, get_image_model_info

__all__ = [
    "SPAM_PROBABILITY_THRESHOLD",
    "analyze_text",
    "get_text_model_info",
    "analyze_image",
    "get_image_model_info",
]
