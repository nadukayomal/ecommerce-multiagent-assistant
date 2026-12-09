import logging
import os

import yaml
from dotenv import load_dotenv
from loguru import logger

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "config", "model.yaml")
RAG_CONFIG_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "config", "rag.yaml")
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

def get_env(key, default=None):
	"""Get a .env/process environment value, optionally using a default."""
	return os.getenv(key, default)
