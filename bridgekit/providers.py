"""Provider client factory for Bridgekit multi-provider support."""

import os
from typing import Union, Dict, Any, List
from .config import Provider, require_api_key, get_default_model


class BaseProviderClient:
    """Base class for provider clients."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    def create_message(self, system_prompt: str, user_message: str, model: str, max_tokens: int = 1024) -> str:
        """Create a message with the given parameters."""
        raise NotImplementedError("Subclasses must implement create_message")


class AnthropicClient(BaseProviderClient):
    """Anthropic provider client."""
    
    def __init__(self, api_key: str):
        super().__init__(api_key)
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def create_message(self, system_prompt: str, user_message: str, model: str, max_tokens: int = 1024) -> str:
        """Create a message using Anthropic's API."""
        message = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{
                "role": "user",
                "content": user_message
            }]
        )
        return message.content[0].text


class OpenAIClient(BaseProviderClient):
    """OpenAI provider client."""

    # GPT-5 and newer models reject the older `max_tokens` parameter.
    max_tokens_param = "max_completion_tokens"

    def __init__(self, api_key: str, base_url: str = None):
        super().__init__(api_key)
        import openai
        if base_url:
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = openai.OpenAI(api_key=api_key)
    
    def create_message(self, system_prompt: str, user_message: str, model: str, max_tokens: int = 1024) -> str:
        """Create a message using OpenAI's API."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            **{self.max_tokens_param: max_tokens}
        )
        
        return response.choices[0].message.content


class GeminiClient(BaseProviderClient):
    """Google Gemini provider client."""
    
    def __init__(self, api_key: str):
        super().__init__(api_key)
        from google import genai

        self.client = genai.Client(api_key=api_key)

    def create_message(self, system_prompt: str, user_message: str, model: str, max_tokens: int = 1024) -> str:
        """Create a message using Google's Gemini API."""
        response = self.client.models.generate_content(
            model=model,
            contents=user_message,
            config={"system_instruction": system_prompt, "max_output_tokens": max_tokens},
        )
        if response.text is None:
            raise ValueError(
                f"Gemini returned no text. It may have reached max_tokens ({max_tokens}) before writing "
                "an answer; try a higher max_tokens."
            )
        return response.text


class OllamaClient(BaseProviderClient):
    """Ollama provider client for locally-hosted models. No API key required."""

    def __init__(self, api_key: str = None):
        super().__init__(api_key)
        import ollama
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.client = ollama.Client(host=host)

    def create_message(self, system_prompt: str, user_message: str, model: str, max_tokens: int = 1024) -> str:
        """Create a message using a locally-hosted Ollama model."""
        response = self.client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            options={"num_predict": max_tokens}
        )
        return response["message"]["content"]


class OpenRouterClient(OpenAIClient):
    """OpenRouter provider client. OpenAI-compatible API routing to many models, including free tiers."""

    max_tokens_param = "max_tokens"

    def __init__(self, api_key: str):
        super().__init__(api_key, base_url="https://openrouter.ai/api/v1")


def create_client(provider: Provider, model: str = None) -> BaseProviderClient:
    """Create a client for the specified provider."""
    if model is None:
        model = get_default_model(provider)
    
    api_key = require_api_key(provider)
    
    if provider == Provider.ANTHROPIC:
        return AnthropicClient(api_key)
    elif provider == Provider.OPENAI:
        return OpenAIClient(api_key)
    elif provider == Provider.GEMINI:
        return GeminiClient(api_key)
    elif provider == Provider.OLLAMA:
        return OllamaClient(api_key)
    elif provider == Provider.OPENROUTER:
        return OpenRouterClient(api_key)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


def create_message(provider: Provider, system_prompt: str, user_message: str, model: str = None, max_tokens: int = 1024) -> str:
    """Create a message using the specified provider."""
    if model is None:
        model = get_default_model(provider)
    
    client = create_client(provider, model)
    return client.create_message(system_prompt, user_message, model, max_tokens)
