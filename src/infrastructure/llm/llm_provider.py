import pathlib
import sys

from loguru import logger
from langchain_openai import ChatOpenAI

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_utils import get_base_url, get_env, get_model

models = get_model()
base_urls = get_base_url()

chat_config = models.get("chat", {})
chat_provider = chat_config.get("provider")
chat_model = chat_config.get("model")
chat_temperature = chat_config.get("temperature")
chat_base_url = base_urls.get(chat_provider, {}).get("base_url")

router_config = models.get("router", {})
router_provider = router_config.get("provider")
router_model = router_config.get("model")
router_temperature = router_config.get("temperature")
router_base_url = base_urls.get(router_provider, {}).get("base_url")

extractor_config = models.get("extractor", {})
extractor_provider = extractor_config.get("provider")
extractor_model = extractor_config.get("model")
extractor_temperature = extractor_config.get("temperature")
extractor_base_url = base_urls.get(extractor_provider, {}).get("base_url")


def chat_llm(
            model = chat_model,
            base_url = chat_base_url,
            api_key = get_env("OPENROUTER_API_KEY"),
            temperature = chat_temperature,
            max_tokens: int = 512,
            ) -> ChatOpenAI:
    """This model sepecifically used for chatting function"""

    try:
        return ChatOpenAI(
            model = model,
            base_url = base_url,
            api_key = api_key,
            temperature = temperature,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        logger.error("Cannot provide llm for chat {}", exc)

def router_llm(
                model = router_model,
                base_url = router_base_url,
                api_key = get_env("OPENROUTER_API_KEY"),
                temperature = router_temperature
                ) -> ChatOpenAI:
    """This model is specifically used for routing requests."""

    try:
        return ChatOpenAI(
            model = model,
            base_url = base_url,
            api_key = api_key,
            temperature = temperature,
            max_tokens=512,
        )
    except Exception as exc:
        logger.error("Cannot provide llm for router {}", exc)
        raise

def extract_llm(
                model = extractor_model,
                base_url = extractor_base_url,
                api_key = get_env("GROQ_API_KEY"),
                temperature = extractor_temperature
                ) -> ChatOpenAI:
    """This model is specifically used for extracting structured data."""

    try:
        return ChatOpenAI(
            model = model,
            base_url = base_url,
            api_key = api_key,
            temperature = temperature,
            max_tokens=512,
        )
    except Exception as exc:
        logger.error("Cannot provide llm for extractor {}", exc)
        raise
    