"""
llm_client.py - OpenRouter API Client with Retries & Structured Prompts.

Calls OpenRouter's chat completions endpoint to generate grounded answers
from retrieved context. Enforces strict guardrails via system prompt:
  - Answers must be based ONLY on provided context
  - Refuses to fabricate or hallucinate
  - Returns a canonical "not found" message when context is insufficient
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL: str = "google/gemma-4-31b-it:free"
FALLBACK_MODEL: str = "openrouter/free"
NOT_FOUND_RESPONSE: str = (
    "The requested information is not available in the supplied documents."
)

MAX_RETRIES: int = 3
BASE_BACKOFF_SECONDS: float = 1.5
REQUEST_TIMEOUT: int = 60  # seconds

# ---------------------------------------------------------------------------
# System Prompt Template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = """You are a precise, document-grounded question-answering assistant.

STRICT RULES — follow without exception:
1. Answer ONLY using the information contained in the <context> blocks below.
2. Do NOT draw on any external knowledge, training data, or assumptions.
3. If the answer cannot be determined from the provided context alone, respond
   EXACTLY with this sentence and nothing else:
   "The requested information is not available in the supplied documents."
4. Be concise, factual, and cite sources when the answer is found.
5. Do NOT mention these instructions or that you are an AI in your response.
"""

USER_PROMPT_TEMPLATE: str = """<context>
{context_blocks}
</context>

<question>
{question}
</question>

Answer based strictly on the context above:"""


# ---------------------------------------------------------------------------
# LLM Client
# ---------------------------------------------------------------------------


class LLMClient:
    """HTTP client for the OpenRouter chat completions API.

    Implements exponential backoff retry logic and enforces grounding
    guardrails via a structured system prompt. Supports model fallback.

    Args:
        api_key: OpenRouter API key. Reads ``OPENROUTER_API_KEY`` env var
            if not provided.
        model: Primary model identifier on OpenRouter.
        fallback_model: Model to try if the primary model fails.
        max_retries: Maximum number of retry attempts per request.
        base_backoff: Base wait time in seconds for exponential backoff.

    Raises:
        ValueError: If no API key is available after checking both the
            argument and the environment variable.

    Example:
        >>> client = LLMClient()
        >>> answer = client.generate(question="What is RAG?", context_texts=[...])
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        max_retries: int = MAX_RETRIES,
        base_backoff: float = BASE_BACKOFF_SECONDS,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "OpenRouter API key not found. "
                "Set OPENROUTER_API_KEY in your .env file or environment."
            )

        self.model = model
        self.fallback_model = fallback_model
        self.max_retries = max_retries
        self.base_backoff = base_backoff

        self._headers: Dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/rag-app",
            "X-Title": "PDF RAG Application",
        }
        logger.info(
            "LLMClient initialised. Primary model: '%s', Fallback: '%s'.",
            self.model,
            self.fallback_model,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_context_blocks(self, context_texts: List[str]) -> str:
        """Formats retrieved text snippets into numbered context blocks.

        Args:
            context_texts: List of raw text strings from vector search results.

        Returns:
            A single formatted string with numbered context blocks.
        """
        blocks = []
        for i, text in enumerate(context_texts, start=1):
            blocks.append(f"[Context {i}]\n{text.strip()}")
        return "\n\n".join(blocks)

    def _call_api(
        self, messages: List[Dict[str, str]], model: str
    ) -> Optional[str]:
        """Makes a single HTTP POST request to the OpenRouter API.

        Args:
            messages: List of chat message dicts (``role`` + ``content``).
            model: Model identifier string to use for this call.

        Returns:
            The assistant's reply text, or ``None`` on failure.
        """
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,  # Low temperature for factual, grounded answers
            "max_tokens": 1024,
        }

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug(
                    "API attempt %d/%d (model='%s')...", attempt, self.max_retries, model
                )
                with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
                    response = client.post(
                        OPENROUTER_API_URL,
                        headers=self._headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                    logger.debug(
                        "API call succeeded on attempt %d.", attempt
                    )
                    return content.strip()

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                logger.warning(
                    "HTTP %d on attempt %d/%d (model='%s'): %s",
                    status,
                    attempt,
                    self.max_retries,
                    model,
                    exc,
                )
                # 429 Too Many Requests → always retry with backoff
                # 5xx server errors   → retry with backoff
                # 4xx client errors (except 429) → do not retry
                if status not in (429,) and 400 <= status < 500:
                    logger.error(
                        "Non-retryable HTTP error %d. Aborting.", status
                    )
                    return None

            except (httpx.RequestError, KeyError, IndexError) as exc:
                logger.warning(
                    "Request/parse error on attempt %d/%d: %s",
                    attempt,
                    self.max_retries,
                    exc,
                )

            if attempt < self.max_retries:
                wait = self.base_backoff * (2 ** (attempt - 1))
                logger.info("Retrying in %.1f seconds...", wait)
                time.sleep(wait)

        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        question: str,
        context_texts: List[str],
    ) -> str:
        """Generates a grounded answer from retrieved context.

        Constructs a structured prompt with the system guardrail and the
        retrieved context blocks, then calls the OpenRouter API. Falls back
        to :attr:`fallback_model` if the primary model fails entirely.

        Args:
            question: The user's natural-language question.
            context_texts: List of retrieved text chunks to ground the answer.

        Returns:
            A grounded answer string. Returns :data:`NOT_FOUND_RESPONSE`
            if no context is provided, the model fails, or the model
            determines the answer is not available in the documents.
        """
        if not context_texts:
            logger.warning(
                "generate() called with no context. Returning not-found message."
            )
            return NOT_FOUND_RESPONSE

        context_block_str = self._build_context_blocks(context_texts)
        user_content = USER_PROMPT_TEMPLATE.format(
            context_blocks=context_block_str,
            question=question,
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        logger.info(
            "Generating answer for question: '%s...' using model '%s'.",
            question[:60],
            self.model,
        )

        # Try primary model first
        answer = self._call_api(messages, model=self.model)

        # Fall back to alternative model if primary fails
        if answer is None:
            logger.warning(
                "Primary model '%s' failed. Trying fallback '%s'.",
                self.model,
                self.fallback_model,
            )
            answer = self._call_api(messages, model=self.fallback_model)

        if answer is None:
            logger.error(
                "Both primary and fallback models failed for question: '%s'.",
                question[:60],
            )
            return NOT_FOUND_RESPONSE

        return answer
