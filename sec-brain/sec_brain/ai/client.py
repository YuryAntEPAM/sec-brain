"""Thin async wrapper around the OpenAI client."""

import structlog
from openai import AsyncOpenAI

from sec_brain.config import settings
from sec_brain.exceptions import SummarisationError

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class AzureAIClient:
    """Async client for OpenAI chat completions and embeddings.

    Usage:
        client = AzureAIClient()
        response = await client.complete(system_prompt, user_prompt)
        vector = await client.embed("text to embed")
    """

    def __init__(self) -> None:
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key,
        )
        self._deployment = settings.openai_model
        self._embedding_model = settings.openai_embedding_model

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float = 0.3,
    ) -> str:
        """Send a chat completion request and return the response text.

        Args:
            system_prompt: The system-role message that sets AI behaviour.
            user_prompt: The user-role message containing the content to process.
            max_tokens: Optional cap on output tokens (defaults to settings value).
            temperature: Sampling temperature — lower = more deterministic.

        Returns:
            The assistant's response as a plain string.

        Raises:
            SummarisationError: If the API call fails or returns an empty response.
        """
        effective_max_tokens = max_tokens or settings.max_summary_tokens
        log = logger.bind(model=self._deployment, max_tokens=effective_max_tokens)

        try:
            log.debug("openai_request_start")
            response = await self._client.chat.completions.create(
                model=self._deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=effective_max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            log.error("openai_request_failed", error=str(exc))
            raise SummarisationError(f"OpenAI request failed: {exc}") from exc

        content = response.choices[0].message.content
        if not content:
            raise SummarisationError("OpenAI returned an empty response.")

        log.debug("openai_request_success", output_tokens=response.usage.completion_tokens if response.usage else None)
        return content.strip()

    async def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for *text*.

        The text is truncated to 8 000 characters before sending to stay well
        within the token limit of ``text-embedding-3-small`` (8 191 tokens).

        Args:
            text: The text to embed (summary, title, key points, etc.).

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            SummarisationError: If the API call fails or returns no data.
        """
        log = logger.bind(embedding_model=self._embedding_model)
        try:
            log.debug("openai_embed_start")
            response = await self._client.embeddings.create(
                model=self._embedding_model,
                input=text[:8_000],
            )
        except Exception as exc:
            log.error("openai_embed_failed", error=str(exc))
            raise SummarisationError(f"OpenAI embedding request failed: {exc}") from exc

        data = response.data
        if not data:
            raise SummarisationError("OpenAI embeddings returned no data.")

        log.debug("openai_embed_success", dimensions=len(data[0].embedding))
        return data[0].embedding
