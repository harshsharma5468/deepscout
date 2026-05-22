"""
LLM abstraction layer — OpenAI only (SDK v2 compatible).
Uses the standard create(stream=True) pattern which works across all v1/v2 versions.
"""

import logging
from typing import Iterator
from dataclasses import dataclass

import openai

from core.config import config

logger = logging.getLogger(__name__)


@dataclass
class Message:
    role: str   # "system" | "user" | "assistant"
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class LLMProvider:
    def chat_stream(self, messages: list[Message], **kwargs) -> Iterator[str]:
        raise NotImplementedError

    def chat(self, messages: list[Message], **kwargs) -> str:
        return "".join(self.chat_stream(messages, **kwargs))

    def list_models(self) -> list[str]:
        return []


class OpenAIProvider(LLMProvider):
    """OpenAI provider — works with openai SDK v1 and v2."""

    def __init__(self, model: str | None = None):
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured. Add it to your .env file.")
        self.client = openai.OpenAI(api_key=config.openai_api_key)
        self.model = model or config.openai_model

    def chat_stream(self, messages: list[Message], model: str | None = None, **kwargs) -> Iterator[str]:
        model = model or self.model
        try:
            stream = self.client.chat.completions.create(
                model=model,
                messages=[m.to_dict() for m in messages],
                stream=True,
                **kwargs,
            )
            for chunk in stream:
                # chunk.choices[0].delta.content is the token (or None at end)
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except openai.AuthenticationError:
            yield "\n[ERROR] Invalid OpenAI API key. Check your .env file.\n"
        except openai.RateLimitError:
            yield "\n[ERROR] OpenAI rate limit reached. Try again shortly.\n"
        except openai.NotFoundError:
            yield f"\n[ERROR] Model '{model}' not found. Try /model gpt-4o-mini\n"
        except Exception as e:
            logger.error("OpenAI stream error: %s", e)
            yield f"\n[ERROR] {e}\n"

    def list_models(self) -> list[str]:
        try:
            models = self.client.models.list()
            return sorted([m.id for m in models.data if "gpt" in m.id])
        except Exception:
            return ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"]


def get_llm_provider(model: str | None = None) -> LLMProvider:
    return OpenAIProvider(model=model)
