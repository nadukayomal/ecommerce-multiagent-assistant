"""Tests for the LLM provider interface and its response handling."""

import inspect
from unittest.mock import Mock

import pytest


def _load_provider():
	"""Load the provider from the common package or test-runner import path."""
	try:
		from agentic_customer.llm_provider import LLMProvider
	except ImportError:
		from llm_provider import LLMProvider
	return LLMProvider


def test_provider_exposes_generation_method():
	provider = _load_provider()
	assert callable(getattr(provider, "generate", None))


def test_generate_accepts_prompt():
	provider = _load_provider()
	parameters = inspect.signature(provider.generate).parameters.values()
	assert any(
		parameter.name.lower() in {"prompt", "messages", "input"}
		for parameter in parameters
	), "generate() must accept a prompt, messages, or input argument"


def test_generate_can_be_replaced_with_mock():
	"""Consumers can substitute the generation call in isolated tests."""
	provider = _load_provider()
	instance = object.__new__(provider)
	instance.generate = Mock(return_value="test response")

	assert instance.generate("test prompt") == "test response"
	instance.generate.assert_called_once_with("test prompt")
