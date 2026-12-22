"""Tests for the configured LLM factory interface."""

import inspect
from unittest.mock import Mock


from src.infrastructure.llm import llm_provider


def test_provider_exposes_model_factories():
	assert callable(llm_provider.chat_llm)
	assert callable(llm_provider.router_llm)
	assert callable(llm_provider.extract_llm)


def test_chat_factory_accepts_model_configuration():
	parameters = inspect.signature(llm_provider.chat_llm).parameters
	assert {"model", "base_url", "api_key", "temperature", "max_tokens"} <= set(parameters)


def test_chat_factory_returns_replaceable_model(monkeypatch):
	model = Mock()
	model.invoke.return_value = "test response"
	chat_openai = Mock(return_value=model)
	monkeypatch.setattr(llm_provider, "ChatOpenAI", chat_openai)

	result = llm_provider.chat_llm(api_key="test-key")
	assert result is model
	assert result.invoke("test prompt") == "test response"
	chat_openai.assert_called_once()
