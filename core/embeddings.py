"""
Embeddings module — OpenAI text-embedding-3-small (openai SDK v2).
"""

import logging
import openai

from core.config import config

logger = logging.getLogger(__name__)


class OpenAIEmbeddings:
    """OpenAI embedding provider using text-embedding-3-small."""

    def __init__(self):
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        self.client = openai.OpenAI(api_key=config.openai_api_key)
        self.model = config.embedding_model

    def embed(self, text: str) -> list[float]:
        text = text.replace("\n", " ").strip()
        if not text:
            return []
        try:
            resp = self.client.embeddings.create(input=[text], model=self.model)
            return resp.data[0].embedding
        except Exception as e:
            logger.error("Embed error: %s", e)
            return []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        texts = [t.replace("\n", " ").strip() for t in texts]
        # OpenAI allows up to 2048 inputs per call; chunk if needed
        results: list[list[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                resp = self.client.embeddings.create(input=batch, model=self.model)
                results.extend(item.embedding for item in resp.data)
            except Exception as e:
                logger.error("Batch embed error: %s", e)
                results.extend([] for _ in batch)
        return results


def get_embedding_provider() -> OpenAIEmbeddings:
    return OpenAIEmbeddings()
