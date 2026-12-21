"""Tests for configured Tavily web search."""

from datetime import datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from src.utils import config_utils


def test_get_tavily_config_loads_settings():
    settings = config_utils.get_tavily_config()

    assert settings["timezone"] == "Asia/Colombo"
    assert settings["max_result"] == 5
    assert settings["search_depth"] == "advanced"
    assert settings["prefer_domains"] == []


def test_get_tavily_config_rejects_missing_section(monkeypatch):
    monkeypatch.setattr(config_utils, "get_app_config", lambda: {})

    with pytest.raises(ValueError, match="Missing 'tavily'"):
        config_utils.get_tavily_config()


def test_web_search_uses_configuration_and_domain_preference(monkeypatch):
    from src.agents.tools import web_search

    client = Mock()
    client.search.return_value = {"results": [{"title": "Result"}]}
    monkeypatch.setattr(web_search, "get_env", lambda name: "test-api-key")
    monkeypatch.setattr(web_search, "TavilyClient", lambda api_key: client)
    monkeypatch.setattr(
        web_search,
        "TAVILY_CONFIG",
        {
            "timezone": "Asia/Colombo",
            "max_result": 3,
            "search_depth": "basic",
            "prefer_domains": ["example.com"],
        },
    )

    tool = web_search.WebSearchTool()
    response = tool.search("  example query  ")

    client.search.assert_called_once_with(
        query="example query",
        max_results=3,
        search_depth="basic",
        include_domains=["example.com"],
        include_domains_mode="prefer",
    )
    assert response["results"] == [{"title": "Result"}]
    timestamp = datetime.fromisoformat(response["searched_at"])
    assert timestamp.utcoffset() == datetime.now(
        ZoneInfo("Asia/Colombo")
    ).utcoffset()


def test_web_search_rejects_empty_query(monkeypatch):
    from src.agents.tools import web_search

    monkeypatch.setattr(web_search, "get_env", lambda name: "test-api-key")
    monkeypatch.setattr(web_search, "TavilyClient", lambda api_key: Mock())
    tool = web_search.WebSearchTool()

    with pytest.raises(ValueError, match="must not be empty"):
        tool.search("   ")
