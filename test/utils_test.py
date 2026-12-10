import os
import yaml

from src.utils import config_utils


def test_load_config_returns_yaml_mapping():
	config = config_utils.load_config()

	assert isinstance(config, dict)
	assert "models" in config


def test_get_model_returns_configured_models():
	models = config_utils.get_model()

	assert models["router"]["provider"] == "openrouter"
	assert models["extractor"]["model"] == "openai/gpt-oss-20b"

def test_get_base_url_returns_provider_urls():
	base_urls = config_utils.get_base_url()

	assert base_urls["openrouter"]["base_url"] == "https://openrouter.ai/api/v1"
	assert base_urls["groq"]["base_url"] == "https://api.groq.com/openai/v1"

def test_get_rag_config_returns_embedding_dimensions():
	rag_config = config_utils.get_rag_config()

	assert rag_config["rag"]["embedding"]["provider"] == "sentence-transformers"
	assert rag_config["rag"]["embedding"]["dimensions"] == 384
	assert rag_config["rag"]["embedding"]["batch_size"] == 64
	assert rag_config["rag"]["retrieval"]["top_k"] == 8
	assert rag_config["rag"]["retrieval"]["score_threshold"] == 0.5


def test_get_path_returns_empty_mapping_when_paths_are_missing():
	assert config_utils.get_path() == {}


def test_get_env_returns_process_or_default_value(monkeypatch):
	monkeypatch.setenv("CONFIG_UTILS_TEST_VALUE", "configured")

	assert config_utils.get_env("CONFIG_UTILS_TEST_VALUE") == "configured"
	assert config_utils.get_env("CONFIG_UTILS_MISSING_VALUE", "fallback") == "fallback"


def test_load_config_returns_empty_mapping_for_invalid_yaml(tmp_path, monkeypatch):
	config_file = tmp_path / "invalid.yaml"
	config_file.write_text("models: [unterminated", encoding="utf-8")
	monkeypatch.setattr(config_utils, "CONFIG_FILE", str(config_file))

	assert config_utils.load_config() == {}