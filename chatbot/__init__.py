"""Nova — a task-oriented customer-support chatbot with human handoff.

Course topic: NLP course project 1 (Chatbot) — integrates pre-processing, POS
tagging, text representations, intent classification, slot filling, text
similarity, question answering, sentiment analysis and summarization.
"""

import os

__version__ = "0.1.0"

# transformers >= 5 looks up optimized layers (e.g. GeLU) on the Hugging Face Hub
# ("hub kernels") at inference time: ~4 HTTP requests per forward pass in eval
# mode, and none of them load on this setup. Off unless the user enables them.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# NLTK data lives in the project (models/nltk_data, ``paths.nltk_data``), not in the user profile.
from chatbot.config import register_nltk_data as _register_nltk_data  # noqa: E402

_register_nltk_data()
