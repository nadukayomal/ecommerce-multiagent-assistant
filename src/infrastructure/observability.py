# Add tracing with your coding agent
tracing_prompt = """
Install the Langfuse AI skill from github.com/langfuse/skills and use it to add tracing to this 
application with Langfuse following best practices.""".strip()

"""
This is all about centralized langfuse functionalities to reuse 
"""

import os
import sys
import dotenv

from typing import Optional
from turtle import home
from functools import cache
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse import observe as _lf_observe
from langfuse import get_client as _get_lf_client

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

secret_key = os.getenv("LANGFUSE_SECRET_KEY")
public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
base_url = os.getenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com")




def get_langfuse():
    """
    Return a singleton Langfuse client.
    Returns None if observability is disabled or keys are missing.
    """

    if not secret_key or not public_key:
        logger.warning("LangFuse keys not set (LANGFUSE_SECRET_KEY / LANGFUSE_PUBLIC_KEY).")
        return None

    try:
        langfuse_client = Langfuse(
            secret_key = secret_key,
            public_key = public_key,
            host = base_url
        )
        logger.info("Langfuse client initialized")

    except Exception as exc:
        logger.error("Failed to initialise LangFuse: {}", exc)
        return None


def fetch_prompt(
                name : str, 
                fallback : str, 
                cache_ttl_seconds : int = 300, 
                **compile_vars : str):
    """
    Get an AI prompt from LangFuse and fill in its variables.

    If the prompt cannot be retrieved from LangFuse,
    use the default prompt provided in the code.

    This allows us to update prompts from LangFuse
    without changing the application code.

    Args:
        name: Name of the prompt in LangFuse.
        fallback: Default prompt to use if LangFuse fails.
        cache_ttl_seconds: How long to keep the prompt in cache.
        **compile_vars: Values to insert into the prompt.

    Returns:
        A completed prompt string ready to send to the LLM.
    """

    client = get_langfuse()

    if client is not None:
        try:
            prompt_obj = client.get_prompt(
                                            name,
                                            type="text",
                                            cache_ttl_seconds=cache_ttl_seconds
                                            )
            compiled = prompt_obj.compile(**compile_vars) if compile_vars else prompt_obj.compile()
            logger.debug("LangFuse prompt '{}' loaded (version={})", name, getattr(prompt_obj, "version", "?"))
            return compiled

        except Exception as exc:
            logger.debug(
                "LangFuse prompt '{}' not found or fetch failed: {}. Using local fallback.",
                name,
                exc,
            )
    
    # Fallback — compile with Python str.format()
    if compile_vars:
        return fallback.format(**compile_vars)
    return fallback


def observe(name : Optional[str] = None, as_type : Optional[str] = None):
    """
    Wraps langfuse.observe.

    Does nothing if langfuse is missing or observability is disabled.

    Args:
        name: Span name (defaults to function name).
        as_type: "generation" or None (for a normal span).
    """
    def _noop_decorator(fn):
        return fn

    if _lf_observe is None:
        return _noop_decorator
    
    # Build kwargs for the real decorator
    kwargs = {}
    if name is not None:
        kwargs["name"] = name
    if as_type is not None:
        kwargs["as_type"] = as_type

    return _lf_observe(**kwargs)


def update_current_trace(
                        *,
                        user_id: Optional[str] = None,
                        session_id: Optional[str] = None,
                        metadata: Optional[dict] = None,
                        tags: Optional[list] = None,
                        ) -> None:
    """
    Update the current LangFuse trace with user/session info.

    Safe to call even when tracing is disabled (no-op).
    """
    if _get_lf_client is None:
        return
    try:
        client = _get_lf_client()
        kwargs = {}
        if user_id is not None:
            kwargs["user_id"] = user_id
        if session_id is not None:
            kwargs["session_id"] = session_id
        if metadata is not None:
            kwargs["metadata"] = metadata
        if tags is not None:
            kwargs["tags"] = tags
        client.update_current_trace(**kwargs)

    except Exception as exc:
        logger.debug("update_current_trace failed (non-critical): {}", exc)


def update_current_observation(
                                *,
                                input: Optional[str] = None,
                                output: Optional[str] = None,
                                metadata: Optional[dict] = None,
                                usage: Optional[dict] = None,
                                model: Optional[str] = None,
                                ) -> None:
    """
    Update the currently active Langfuse observation with execution details.

    This helper records input, output, and metadata for the current
    operation. It can update either a regular span or an LLM generation.

    The observation type is selected based on the supplied arguments:
    - If `model` or `usage` is provided, it attempts to update the
      current LLM generation using update_current_generation().
    - Otherwise, it updates the current span using update_current_span().

    For LLM generations, token usage is recorded through `usage_details`.

    Args:
        input: Input data received by the operation, such as a user
            query or information passed to an LLM.
        output: Result produced by the operation, such as a database
            result or an LLM-generated response.
        metadata: Additional information describing the operation,
            such as the LangGraph node name or execution context.
        usage: LLM token usage information, typically containing
            input, output, and total token counts.
        model: Name of the LLM used for generation, such as
            "gpt-4o-mini". Providing this selects the generation update.

    Returns:
        None.

    Notes:
        - Requires an active Langfuse observation context.
        - Does nothing if the Langfuse client is unavailable.
        - If a generation update fails, it attempts a span update.
        - Observability errors are treated as non-critical and do not
          interrupt the main application workflow.
    """

    if _get_lf_client is None:
        return
    try:
        client = _get_lf_client()

        # If model or usage provided → generation update
        if usage is not None or model is not None:
            gen_kwargs = {}
            if input is not None:
                gen_kwargs["input"] = input
            if output is not None:
                gen_kwargs["output"] = output
            if metadata is not None:
                gen_kwargs["metadata"] = metadata
            if model is not None:
                gen_kwargs["model"] = model
            if usage is not None:
                # v3 uses usage_details (input, output, total)
                gen_kwargs["usage_details"] = usage
            try:
                client.update_current_generation(**gen_kwargs)
                return
            except Exception:
                pass

        # Otherwise → span update
        span_kwargs = {}
        if input is not None:
            span_kwargs["input"] = input
        if output is not None:
            span_kwargs["output"] = output
        if metadata is not None:
            span_kwargs["metadata"] = metadata
        if span_kwargs:
            client.update_current_span(**span_kwargs)
    except Exception as exc:
        logger.debug("update_current_observation failed (non-critical): {}", exc)


def flush() -> None:
    """Flush pending LangFuse events (call before program exit)."""
    if _get_lf_client is not None :
        try:
            client = _get_lf_client()
            client.flush()
            logger.debug("LangFuse flushed.")
        except Exception as exc:
            logger.debug("LangFuse flush failed: {}", exc)
