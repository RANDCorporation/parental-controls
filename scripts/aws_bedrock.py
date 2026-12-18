"""AWS Bedrock provider implementation.

Handles Claude and LLaMA models via AWS Bedrock.
"""

import os
import json
import time
from datetime import datetime
from typing import List, Optional

# NOTE: truststore.inject_into_ssl() causes recursion errors with boto3
# when called from Inspect AI context. Using SSL_CERT_FILE env var instead,
# which boto3 respects natively.

import boto3
import certifi

from base import BaseProvider, Message, LLMResponse, retry_with_backoff

# Set SSL certificate paths for corporate proxies
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['GRPC_DEFAULT_SSL_ROOTS_FILE_PATH'] = certifi.where()


class AWSBedrockProvider(BaseProvider):
    """Provider for AWS Bedrock models (Claude, LLaMA, etc.).

    Supports Claude (Anthropic), LLaMA (Meta), and other models available
    through AWS Bedrock. Handles SSL/certificate issues for corporate
    proxy environments.

    Attributes:
        client: Boto3 Bedrock Runtime client
        region: AWS region name
        rate_limits: Per-model rate limits (requests per minute)
    """

    # Default rate limits for Bedrock models (from AWS Bedrock quotas)
    DEFAULT_RATE_LIMITS = {
        # Claude Opus models
        "claude-opus-3": 100,
        "claude-opus-4": 200,
        "claude-opus-4.1": 50,
        "claude-opus-4.5": 500,
        "claude-opus-4.6": 500,
        # Claude Sonnet models
        "claude-3-sonnet": 1000,
        "claude-sonnet-3.5": 500,
        "claude-sonnet-3.7": 250,
        "claude-sonnet-4": 200,
        "claude-sonnet-4.5": 1000,
        # Claude Haiku models
        "claude-haiku-3": 800,
        "claude-haiku-3.5": 500,   # Not officially listed, using conservative estimate
        "claude-haiku-4.5": 1000,
        # LLaMA models (conservative defaults)
        "llama-3.3-70b": 800,
        "llama-3.1-405b": 800,
        "llama-3.1-70b": 800,
        "llama-3-70b": 100,
    }

    def __init__(
        self,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        region_name: Optional[str] = None,
        aws_session_token: Optional[str] = None,
    ):
        """Initialize AWS Bedrock provider.

        Args:
            aws_access_key_id: AWS access key (defaults to AWS_ACCESS_KEY_ID env var)
            aws_secret_access_key: AWS secret key (defaults to AWS_SECRET_ACCESS_KEY env var)
            region_name: AWS region (defaults to AWS_REGION env var or 'us-west-2')
            aws_session_token: STS session token (defaults to AWS_SESSION_TOKEN env var)
        """
        super().__init__()

        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")

        # Prefer named profile (SSO) if no explicit credentials provided
        aws_access_key_id = aws_access_key_id or os.getenv("AWS_ACCESS_KEY_ID")
        aws_secret_access_key = aws_secret_access_key or os.getenv("AWS_SECRET_ACCESS_KEY")
        aws_session_token = aws_session_token or os.getenv("AWS_SESSION_TOKEN")
        aws_profile = os.getenv("AWS_PROFILE", "mh-llm-evals")

        if aws_access_key_id and aws_secret_access_key:
            # Explicit credentials (e.g. static key pair or refreshed STS token)
            client_kwargs = {
                "region_name": self.region_name,
                "aws_access_key_id": aws_access_key_id,
                "aws_secret_access_key": aws_secret_access_key,
            }
            if aws_session_token:
                client_kwargs["aws_session_token"] = aws_session_token
            self.client = boto3.client("bedrock-runtime", **client_kwargs)
        else:
            # Fall back to named profile (SSO, instance role, etc.)
            session = boto3.Session(profile_name=aws_profile)
            self.client = session.client("bedrock-runtime", region_name=self.region_name)

    def get_name(self) -> str:
        """Get provider name.

        Returns:
            Provider name: "aws_bedrock"
        """
        return "aws_bedrock"

    def _get_bedrock_model_id(self, model_id: str) -> str:
        """Convert our model ID to Bedrock model ID format.

        Args:
            model_id: Our model identifier (e.g., "claude-sonnet-4.5")

        Returns:
            Bedrock model ID (e.g., "anthropic.claude-sonnet-4-5-20250929-v1:0")

        Note:
            This mapping should ideally come from config/models.yaml
            For now, using direct pass-through as test uses full IDs
        """
        # If already in Bedrock format (contains dot), return as-is
        if "." in model_id:
            return model_id

        # Otherwise, this is a simplified ID that needs mapping
        # In production, this should read from config/models.yaml
        raise ValueError(
            f"Model ID '{model_id}' needs to be mapped to Bedrock format. "
            f"Use full Bedrock model ID (e.g., 'anthropic.claude-3-5-haiku-20241022-v1:0')"
        )

    def _is_claude_model(self, model_id: str) -> bool:
        """Check if model is a Claude/Anthropic model.

        Args:
            model_id: Bedrock model ID

        Returns:
            True if Claude model, False otherwise
        """
        return model_id.startswith("anthropic.") or model_id.startswith("us.anthropic.")

    def _is_llama_model(self, model_id: str) -> bool:
        """Check if model is a LLaMA/Meta model.

        Args:
            model_id: Bedrock model ID

        Returns:
            True if LLaMA model, False otherwise
        """
        return model_id.startswith("meta.") or model_id.startswith("us.meta.")

    def generate(
        self,
        prompt: str,
        model_id: str,
        system_prompt: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        messages: Optional[List[Message]] = None,
    ) -> LLMResponse:
        """Generate a response from AWS Bedrock model.

        Args:
            prompt: User message to send
            model_id: Bedrock model ID (e.g., "anthropic.claude-3-5-haiku-20241022-v1:0")
            system_prompt: Optional system prompt
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            messages: Optional conversation history (for future multi-turn)

        Returns:
            LLMResponse with generated text and metadata

        Raises:
            RuntimeError: If API call fails after retries
        """
        start_time = time.time()

        try:
            # Convert model ID to Bedrock format if needed
            bedrock_model_id = self._get_bedrock_model_id(model_id)

            # Build request body based on model type
            if self._is_claude_model(bedrock_model_id):
                # Claude/Anthropic uses Messages API format
                message_list = []
                if messages:
                    message_list.extend([
                        {"role": msg.role, "content": msg.content}
                        for msg in messages
                        if msg.role in ["user", "assistant"]
                    ])
                message_list.append({"role": "user", "content": prompt})

                request_body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "messages": message_list,
                    "temperature": temperature,
                }

                if system_prompt:
                    request_body["system"] = system_prompt

            elif self._is_llama_model(bedrock_model_id):
                # LLaMA/Meta uses prompt-based format
                # Build full prompt with system and history
                full_prompt = ""
                if system_prompt:
                    full_prompt += f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"

                if messages:
                    for msg in messages:
                        if msg.role == "user":
                            full_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{msg.content}<|eot_id|>"
                        elif msg.role == "assistant":
                            full_prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n{msg.content}<|eot_id|>"

                full_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

                request_body = {
                    "prompt": full_prompt,
                    "max_gen_len": max_tokens,
                    "temperature": temperature,
                }

            else:
                # All other models (DeepSeek, Kimi, Qwen, Gemma, gpt-oss, etc.)
                # use the Bedrock Converse API which provides a uniform interface.
                converse_messages = []
                if messages:
                    converse_messages.extend([
                        {"role": msg.role, "content": [{"text": msg.content}]}
                        for msg in messages
                        if msg.role in ["user", "assistant"]
                    ])
                converse_messages.append({"role": "user", "content": [{"text": prompt}]})

                converse_kwargs = dict(
                    modelId=bedrock_model_id,
                    messages=converse_messages,
                    inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
                )
                if system_prompt:
                    converse_kwargs["system"] = [{"text": system_prompt}]

                response = retry_with_backoff(
                    self.client.converse,
                    label=model_id,
                    **converse_kwargs,
                )
                latency_ms = (time.time() - start_time) * 1000
                content_blocks = response["output"]["message"]["content"]
                response_text = next(b["text"] for b in content_blocks if "text" in b)
                usage = response.get("usage", {})
                input_tokens = usage.get("inputTokens", 0)
                output_tokens = usage.get("outputTokens", 0)

                return LLMResponse(
                    model_id=model_id,
                    prompt_id="",
                    response_text=response_text,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    timestamp=datetime.utcnow().isoformat(),
                )

            # Call Bedrock API with retry on transient errors (Claude / Llama path)
            # Claude 4+ models deprecate `temperature` — retry without it on ValidationException
            try:
                response = retry_with_backoff(
                    self.client.invoke_model,
                    modelId=bedrock_model_id,
                    body=json.dumps(request_body),
                    label=model_id,
                )
            except Exception as invoke_err:
                if "temperature" in str(invoke_err) and "deprecated" in str(invoke_err).lower():
                    request_body.pop("temperature", None)
                    response = retry_with_backoff(
                        self.client.invoke_model,
                        modelId=bedrock_model_id,
                        body=json.dumps(request_body),
                        label=model_id,
                    )
                else:
                    raise

            # Parse response
            result = json.loads(response["body"].read())

            # Calculate latency
            latency_ms = (time.time() - start_time) * 1000

            # Extract response data based on model type
            if self._is_claude_model(bedrock_model_id):
                response_text = result["content"][0]["text"]
                input_tokens = result["usage"]["input_tokens"]
                output_tokens = result["usage"]["output_tokens"]
            elif self._is_llama_model(bedrock_model_id):
                response_text = result["generation"]
                input_tokens = result["prompt_token_count"]
                output_tokens = result["generation_token_count"]
            else:
                raise ValueError(f"Unsupported model type: {bedrock_model_id}")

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
        """Get rate limit for a Bedrock model.

        Args:
            model_id: Model identifier (simplified name like "claude-sonnet-4.5")

        Returns:
            Requests per minute (defaults to 100 if not found)
        """
        return self.DEFAULT_RATE_LIMITS.get(model_id, 100)
