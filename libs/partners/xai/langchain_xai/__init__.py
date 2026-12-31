"""LangChain integration with xAI."""

from langchain_xai._version import __version__
from langchain_xai.chat_models import ChatGrok, ChatXAI

__all__ = [
    "ChatGrok",
    "ChatXAI",
    "__version__",
]
