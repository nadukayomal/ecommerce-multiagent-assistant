import logging
import os

import yaml
from dotenv import load_dotenv
from loguru import logger

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "config", "model.yaml")
RAG_CONFIG_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "config", "rag.yaml")
APP_CONFIG_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "config", "config.yaml")
ENV_FILE = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
load_dotenv(ENV_FILE)


def load_config():
	try:
		with open(CONFIG_FILE, "r", encoding="utf-8") as config_file:
			return yaml.safe_load(config_file) or {}
	except (OSError, yaml.YAMLError) as exc:
		logger.error("Error loading configuration: %s", exc)
		return {}


def get_path():
	return load_config().get("paths", {})

def get_model():
	return load_config().get("models", {})

def get_base_url():
	return load_config().get("base_url", {})

def get_rag_config():
	try:
		with open(RAG_CONFIG_FILE, "r", encoding="utf-8") as config_file:
			return yaml.safe_load(config_file) or {}
	except (OSError, yaml.YAMLError) as exc:
		logger.error("Error loading RAG configuration: %s", exc)
		return {}


def get_app_config():
	"""Load the project-wide application configuration from config/config.yaml.

	Args:
		None.

	Returns:
		The parsed YAML mapping, or an empty mapping when loading fails.
	"""
	try:
		with open(APP_CONFIG_FILE, "r", encoding="utf-8") as config_file:
			config = yaml.safe_load(config_file) or {}
		if not isinstance(config, dict):
			raise ValueError("Application config must contain a YAML mapping")
		return config
	except (OSError, yaml.YAMLError, ValueError) as exc:
		logger.error("Error loading application configuration: {}", exc)
		return {}


def get_tavily_config():
	"""Return the Tavily web-search settings from application configuration.

	Args:
		None.

	Returns:
		Tavily settings including timezone, result limit, search depth, and
		preferred domains.

	Raises:
		ValueError: If the ``tavily`` section is missing or is not a mapping.
	"""
	tavily_config = get_app_config().get("tavily")
	if not isinstance(tavily_config, dict):
		raise ValueError(
			"Missing 'tavily' mapping in config/config.yaml"
		)
	return tavily_config


def get_env(key, default=None):
	"""Get a .env/process environment value, optionally using a default."""
	return os.getenv(key, default)
