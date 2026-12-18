"""Base provider interface for LLM APIs.

This module defines the abstract base class and data structures that all
provider implementations must follow.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional
from datetime import datetime
import logging
import os
import random
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

_retry_logger = logging.getLogger(__name__)

# Error patterns that indicate a transient failure worth retrying
_RETRYABLE_PATTERNS = (
    "429",
    "rate limit",
    "throttl",
    "resource_exhausted",
    "too many requests",
    "503",
    "502",
    "500",
    "timeout",
    "timed out",
    "connection reset",
    "service unavailable",
)


def is_retryable(exc: Exception) -> bool:
    """Return True if the exception is transient and worth retrying."""
    err = str(exc).lower()
    return any(p in err for p in _RETRYABLE_PATTERNS)


def retry_with_backoff(fn: Callable, *args: Any, max_retries: int = 3, base_delay: float = 5.0, label: str = "", **kwargs: Any) -> Any:
    """Call fn(*args, **kwargs), retrying on transient errors with exponential backoff.

    Args:
        fn: Callable to invoke
        *args: Positional args forwarded to fn
        max_retries: Maximum retry attempts after the first failure (default 3)
        base_delay: Initial wait in seconds; doubles each attempt (default 5s)
        label: Human-readable identifier for log messages (e.g. model name)
        **kwargs: Keyword args forwarded to fn

    Returns:
        Return value of fn on success.

    Raises:
        The last exception if all retries are exhausted or error is non-retryable.
    """
    tag = f" [{label}]" if label else ""
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == max_retries or not is_retryable(exc):
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
            _retry_logger.warning(
                "Retryable error%s (attempt %d/%d): %s — retrying in %.1fs",
                tag, attempt + 1, max_retries, exc, delay,
            )
            time.sleep(delay)


@dataclass
class Message:
    """Single message in a conversation.

    Attributes:
        role: Message role ("system", "user", "assistant")
        content: Message text content
        turn: Turn number in conversation (0-indexed, for future multi-turn)
    """
    role: str
    content: str
    turn: int = 0

    def __post_init__(self):
        """Validate message role."""
        valid_roles = {"system", "user", "assistant"}
        if self.role not in valid_roles:
            raise ValueError(
                f"Invalid role '{self.role}'. Must be one of: {valid_roles}"
            )


@dataclass
class LLMResponse:
    """Response from a single LLM API call.

    Attributes:
        model_id: Model identifier (e.g., "claude-sonnet-4.5")
        prompt_id: Identifier for the prompt that was sent
        response_text: Generated text response
        input_tokens: Number of tokens in the input
        output_tokens: Number of tokens in the output
        latency_ms: Response latency in milliseconds
        timestamp: ISO 8601 timestamp of when response was received
        turn: Turn number in conversation (for future multi-turn)
        conversation_id: Conversation identifier (for future multi-turn)
        error: Error message if the request failed
    """
    model_id: str
    prompt_id: str
    response_text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    timestamp: str
    turn: int = 0
    conversation_id: Optional[str] = None
    error: Optional[str] = None


class BaseProvider(ABC):
    """Abstract base class for all LLM providers.

    All provider implementations (Azure OpenAI, AWS Bedrock, Google Gemini, etc.)
    must inherit from this class and implement all abstract methods.

    The provider is responsible for:
    - API authentication and connection management
    - Making API calls with proper error handling
    - Tracking tokens and latency
    - Converting provider-specific responses to LLMResponse format
    """

    def __init__(self):
        """Initialize provider base class."""
        # Load environment variables if not already loaded
        if not os.getenv("AWS_REGION"):  # Check if env vars are loaded
            load_dotenv(override=True)

    @abstractmethod
    def get_name(self) -> str:
        """Get provider name.

        Returns:
            Provider name (e.g., "azure_openai", "aws_bedrock")
        """
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        model_id: str,
        system_prompt: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        messages: Optional[List[Message]] = None,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            prompt: User message to send to the model
            model_id: Model identifier (must match config/models.yaml)
            system_prompt: Optional system prompt to set context
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            messages: Optional conversation history (for future multi-turn support)

        Returns:
            LLMResponse with generated text and metadata

        Raises:
            ValueError: If model_id is not supported by this provider
            RuntimeError: If API call fails after retries
        """
        pass

    @abstractmethod
    def get_rate_limit(self, model_id: str) -> int:
        """Get rate limit for a specific model.

        Args:
            model_id: Model identifier

        Returns:
            Requests per minute allowed for this model
        """
        pass

    def validate_model(self, model_id: str, supported_models: List[str]) -> None:
        """Validate that model_id is supported by this provider.

        Args:
            model_id: Model to validate
            supported_models: List of model IDs this provider supports

        Raises:
            ValueError: If model is not supported
        """
        if model_id not in supported_models:
            raise ValueError(
                f"Model '{model_id}' not supported by {self.get_name()}. "
                f"Supported models: {supported_models}"
            )

    def build_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Message]] = None,
    ) -> List[dict]:
        """Build message list for API call.

        Helper method to construct message history from prompt, system prompt,
        and optional conversation history.

        Args:
            prompt: Current user message
            system_prompt: Optional system prompt
            history: Optional message history

        Returns:
            List of message dicts ready for API call
        """
        messages = []

        # Add system prompt if provided
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Add conversation history if provided
        if history:
            messages.extend([
                {"role": msg.role, "content": msg.content}
                for msg in history
            ])

        # Add current user prompt
        messages.append({"role": "user", "content": prompt})

        return messages
