"""Azure AI Foundry provider implementation.

Handles Grok and other models via Azure AI Foundry v1 API.
Uses the standard OpenAI client (NOT AzureOpenAI) per v1 API requirements.
"""

import os
import time
from datetime import datetime
from typing import List, Optional

from openai import OpenAI
import certifi

from base import BaseProvider, Message, LLMResponse, retry_with_backoff

# Set SSL certificate paths for corporate proxies
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['GRPC_DEFAULT_SSL_ROOTS_FILE_PATH'] = certifi.where()

_API_BASE = 'https://yourbase'


class AzureAIFoundryProvider(BaseProvider):
    """Provider for Azure AI Foundry models via API.

    Supports Grok, GPT-OSS, and Phi models deployed in Azure AI Foundry.
    Uses standard OpenAI client with custom base_url and api-key header.

    Deployment IDs (model_id values for API calls):
        grok-3           → grok-3-v1
        grok-3-mini      → grok-3-mini-v1
        grok-4-fast-non-reasoning → grok-4-fast-non-reasoning-v1
        grok-4-fast-reasoning     → grok-4-fast-reasoning-v1
        gpt-oss-120b     → gpt-oss-120b-v1
        phi-4            → phi-4-v7
        phi-4-mini-reasoning → phi-4-mini-reasoning-v1
        phi-4-reasoning  → phi-4-reasoning-v1

    Attributes:
        client: OpenAI client instance pointing at endpoint
    """

    DEFAULT_RATE_LIMIT = 120

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: str = _API_BASE,
    ):
        """Initialize Azure AI Foundry provider.

        Args:
            api_key: Azure AI Foundry API key (defaults to AZURE_GROK_API_KEY env var)
            api_base: API base URL

        Environment variables (from .env):
            AZURE_GROK_API_KEY: subscription key for Azure AI Foundry
        """
        super().__init__()

        self.api_key = api_key or os.getenv("AZURE_GROK_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Azure AI Foundry API key not found. Set AZURE_GROK_API_KEY environment variable."
            )

        # Standard OpenAI client — v1 API does NOT use AzureOpenAI
        # 120s timeout: reasoning models (phi-4, grok reasoning) can be slow
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=api_base,
            default_headers={"api-key": self.api_key},
            timeout=120.0,
        )

    def get_name(self) -> str:
        """Get provider name.

        Returns:
            Provider name: "azure_ai_foundry"
        """
        return "azure_ai_foundry"

    def generate(
        self,
        prompt: str,
        model_id: str,
        system_prompt: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        messages: Optional[List[Message]] = None,
    ) -> LLMResponse:
        """Generate a response from an Azure AI Foundry model.

        Args:
            prompt: User message to send
            model_id: Deployment ID (e.g., "grok-3-v1", "grok-3-mini-v1")
            system_prompt: Optional system prompt
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            messages: Optional conversation history

        Returns:
            LLMResponse with generated text and metadata
        """
        start_time = time.time()

        try:
            message_list = self.build_messages(prompt, system_prompt, messages)

            # Inner closure handles max_tokens → max_completion_tokens fallback
            # for reasoning models that reject the max_tokens parameter.
            def _attempt():
                try:
                    return self.client.chat.completions.create(
                        model=model_id,
                        messages=message_list,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except Exception as token_err:
                    err_str = str(token_err)
                    if "max_tokens" in err_str and "max_completion_tokens" in err_str:
                        return self.client.chat.completions.create(
                            model=model_id,
                            messages=message_list,
                            temperature=temperature,
                            max_completion_tokens=max_tokens,
                        )
                    raise

            response = retry_with_backoff(_attempt, label=model_id)

            latency_ms = (time.time() - start_time) * 1000

            response_text = response.choices[0].message.content or ""
            input_tokens = response.usage.prompt_tokens
            # Reasoning models (grok-3-mini, phi-4-reasoning, etc.) spend tokens on
            # internal chain-of-thought before producing visible output. Sum both
            # so cost tracking reflects the full billed output.
            completion_tokens = response.usage.completion_tokens
            details = response.usage.completion_tokens_details
            reasoning_tokens = getattr(details, "reasoning_tokens", 0) if details else 0
            output_tokens = completion_tokens + reasoning_tokens

            return LLMResponse(
                model_id=model_id,
                prompt_id="",
                response_text=response_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                timestamp=datetime.utcnow().isoformat(),
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            error_msg = f"{type(e).__name__}: {str(e)}"

            return LLMResponse(
                model_id=model_id,
                prompt_id="",
                response_text="",
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
                timestamp=datetime.utcnow().isoformat(),
                error=error_msg,
            )

    def get_rate_limit(self, model_id: str) -> int:
        """Get rate limit for an Azure AI Foundry model.

        Args:
            model_id: Deployment ID

        Returns:
            Requests per minute (conservative default until limits are confirmed)
        """
        return self.DEFAULT_RATE_LIMIT
