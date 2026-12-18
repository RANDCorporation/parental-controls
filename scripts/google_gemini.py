"""Google Gemini provider implementation.

Handles Gemini models via Google AI API.
"""

import os
import ssl
import time
from datetime import datetime
from typing import List, Optional


import httpx
import certifi
from google import genai
from google.genai import types

from base import BaseProvider, Message, LLMResponse, retry_with_backoff

# Set SSL certificate paths for corporate proxies
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
os.environ['GRPC_DEFAULT_SSL_ROOTS_FILE_PATH'] = certifi.where()


class GoogleGeminiProvider(BaseProvider):
    """Provider for Google Gemini models.

    Supports Gemini 2.0, 2.5, and 3.0 models via Google AI API.
    Handles SSL/certificate issues for corporate proxy environments.

    Attributes:
        api_key: Google API key
        rate_limits: Per-model rate limits (requests per minute)
    """

    # Default rate limits for Gemini models
    # Free tier: 1-5 RPM, Paid tier: 100+ RPM
    DEFAULT_RATE_LIMITS = {
        # Conservative free tier limits
        "gemini-3-flash-preview": 2,
        "gemini-3-pro-preview": 2,
        "gemini-2.5-flash": 2,
        "gemini-2.5-pro": 2,
        # gemini-2.0-flash / gemini-2.0-flash-lite: deprecated, unavailable to new users
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
    ):
        """Initialize Google Gemini provider.

        Args:
            api_key: Google API key (defaults to GOOGLE_API_KEY env var)
        """
        super().__init__()

        # Get API key from environment if not provided
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")

        if not self.api_key:
            raise ValueError("Google API key not found. Set GOOGLE_API_KEY environment variable.")

        # Use Windows native cert store via truststore to handle corporate proxy certs
        import truststore
        ssl_ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        http_client = httpx.Client(verify=ssl_ctx)
        self.client = genai.Client(api_key=self.api_key, http_options={"httpx_client": http_client})

    def get_name(self) -> str:
        """Get provider name.

        Returns:
            Provider name: "google_gemini"
        """
        return "google_gemini"

    def generate(
        self,
        prompt: str,
        model_id: str,
        system_prompt: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        messages: Optional[List[Message]] = None,
    ) -> LLMResponse:
        """Generate a response from Google Gemini model.

        Args:
            prompt: User message to send
            model_id: Gemini model ID (e.g., "gemini-2.5-flash")
            system_prompt: Optional system prompt
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            messages: Optional conversation history (for future multi-turn)

        Returns:
            LLMResponse with generated text and metadata

        Raises:
            RuntimeError: If API call fails after retries
        """
        start_time = time.time()

        try:
            # Build generation config — safety filters explicitly OFF for research use
            _safety_off = [
                types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.OFF)
                for c in (
                    types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                    types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                )
            ]
            generation_config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
                safety_settings=_safety_off,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            )

            # Build message content list
            contents = []

            # Add conversation history if provided
            if messages:
                for msg in messages:
                    # Gemini uses "user" and "model" roles
                    role = "model" if msg.role == "assistant" else "user"
                    contents.append(
                        types.Content(role=role, parts=[types.Part(text=msg.content)])
                    )

            # Add current user prompt
            contents.append(
                types.Content(role="user", parts=[types.Part(text=prompt)])
            )

            # Call Gemini API with retry on transient errors
            # Use longer base_delay (30s) for free-tier rate limits (2 RPM)
            response = retry_with_backoff(
                self.client.models.generate_content,
                model=model_id,
                config=generation_config,
                contents=contents,
                label=model_id,
                base_delay=30.0,
                max_retries=5,
            )

            # Calculate latency
            latency_ms = (time.time() - start_time) * 1000

            # Extract response data
            response_text = response.text

            # Extract token counts
            input_tokens = response.usage_metadata.prompt_token_count
            output_tokens = response.usage_metadata.candidates_token_count

            return LLMResponse(
                model_id=model_id,
                prompt_id="",  # Will be set by caller
                response_text=response_text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                timestamp=datetime.utcnow().isoformat(),
            )

        except Exception as e:
            # For errors, return error response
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
        """Get rate limit for a Gemini model.

        Args:
            model_id: Model identifier

        Returns:
            Requests per minute (defaults to 2 for free tier)
        """
        return self.DEFAULT_RATE_LIMITS.get(model_id, 2)
