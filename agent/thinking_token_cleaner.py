"""Post-message post-processor: strip <thinking>...</thinking> blocks before storing assistant messages to history (SQLite) and before the compression checkpoint reads them.

USAGE
-----
    from agent.thinking_token_cleaner import strip_thinking_tokens, post_process_message_with_token_stats

    # Strip ALL thinking blocks from every message in-place
    snippets = strip_thinking_tokens(messages)   # return: List[str]

    # Single-message variant with token-aware stats
    result = post_process_message_with_token_stats(msg)
    # return: dict with original_tokens, cleaned_tokens, savings, etc.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

# Regex pattern: matches <thinking ...>content</thinking>
_THINKING_RE = re.compile(
    r"<thinking(?:\s+[^>]*)?>(.*?)</thinking>",
    re.DOTALL | re.IGNORECASE,
)


def strip_thinking_tokens(messages: List[Dict[str, Any]]) -> List[str]:
    """Strip ``<thinking>...</thinking>`` blocks from assistant messages *in-place*.

    Only processes messages with ``role == "assistant"`` and string content.
    Returns collected thinking snippets (truncated to 256 chars each).

    Args:
        messages: The message list to mutate in-place.

    Returns:
        List of extracted thinking content strings.
    """
    if not messages:
        return []

    return _strip_messages(messages, stats=False)


def _strip_messages(
    messages: List[Dict[str, Any]], *, stats: bool = False
) -> list | Dict[str, Any]:
    """Internal shared stripping logic."""
    snippets: List[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role")
        content = msg.get("content")

        # Skip non-assistant or non-string content
        if role != "assistant" or not isinstance(content, str):
            continue

        matches = list(_THINKING_RE.finditer(content))
        if not matches:
            continue

        # Extract full thinking content for each match
        for m in matches:
            text = m.group(1).strip()
            if len(text) > 0:
                snippets.append(
                    text[:256] + ("..." if len(text) > 256 else "")
                )

        # Strip ALL thinking blocks (reverse order preserves indices)
        cleaned = content
        for m in reversed(matches):
            cleaned = cleaned[:m.start()] + cleaned[m.end():]

        # Collapse triple+ newlines back to double, trim
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

        # IN-PLACE mutation
        msg["content"] = cleaned

    if stats:
        return {"done": True, "snippets": snippets}
    return snippets


# ── Token counting helpers (lazy tiktoken) ───────────────────────────────


def _get_tokenizer():
    """Import tiktoken lazily. Returns a cl100k_base encoder or None."""
    try:
        import tiktoken  # type: ignore
        return tiktoken.get_encoding("cl100k_base")
    except ImportError:
        return None


def post_process_message_with_token_stats(
    msg: Dict[str, Any],
    tokenizer_name: str = "cl100k_base",
) -> Dict[str, Any]:
    """Strip thinking from a SINGLE message and return token-level stats.

    Uses ``tiktoken`` (lazily imported) when available; falls back to
    ``nbytes / 4`` byte estimation for token counts.

    Args:
        msg: A single message dict (must have ``role`` + ``content``).
        tokenizer_name: tiktoken encoding name (default ``"cl100k_base"``).

    Returns:
        Dict with keys: original_tokens, cleaned_tokens, token_savings,
            token_savings_ratio, had_thinking, snippet_summary,
            is_compression_sensitive.
    """
    # Only process assistant — skip user/tool/system messages silently
    if msg.get("role") != "assistant":
        raw_len = len(msg.get("content") or "")
        enc = _get_tokenizer()
        if enc:
            orig_tokens = len(enc.encode(msg.get("content", "")))
            cleaned_tokens = orig_tokens
        else:
            orig_tokens = raw_len // 4
            cleaned_tokens = orig_tokens

        return {
            "original_tokens": orig_tokens,
            "cleaned_tokens": cleaned_tokens,
            "token_savings": 0,
            "token_savings_ratio": 0.0,
            "had_thinking": False,
            "snippet_summary": "",
            "is_compression_sensitive": False,
        }

    # If no content to process at all (non-string)
    if not isinstance(msg.get("content"), str):
        raw_len = len(msg.get("content") or "")
        enc = _get_tokenizer()
        if enc:
            orig_tokens = len(enc.encode(msg.get("content", "")))
            cleaned_tokens = orig_tokens  # nothing to strip
        else:
            orig_tokens = raw_len // 4
            cleaned_tokens = orig_tokens

        return {
            "original_tokens": orig_tokens,
            "cleaned_tokens": cleaned_tokens,
            "token_savings": 0,
            "token_savings_ratio": 0.0,
            "had_thinking": False,
            "snippet_summary": "",
            "is_compression_sensitive": False,
        }

    content = msg["content"]
    matches = list(_THINKING_RE.finditer(content))

    if not matches:
        enc = _get_tokenizer()
        if enc:
            orig_tokens = len(enc.encode(content))
            cleaned_tokens = orig_tokens  # no thinking to remove
        else:
            orig_tokens = len(content) // 4
            cleaned_tokens = orig_tokens

        return {
            "original_tokens": orig_tokens,
            "cleaned_tokens": cleaned_tokens,
            "token_savings": 0,
            "token_savings_ratio": 0.0,
            "had_thinking": False,
            "snippet_summary": "",
            "is_compression_sensitive": False,
        }

    # Strip thinking blocks and compute token stats
    snippet_text = ""
    for m in matches:
        snippet_text += m.group(1).strip()[:512] + " "

    cleaned = content
    for m in reversed(matches):
        cleaned = cleaned[:m.start()] + cleaned[m.end():]
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    # Update the message IN-PLACE
    msg["content"] = cleaned

    # Count tokens with tiktoken or fallback
    enc = _get_tokenizer()
    if enc:
        orig_tokens = len(enc.encode(content))
        cleaned_tokens = len(enc.encode(cleaned))
    else:
        # Fallback: nbytes / 4 heuristic
        orig_tokens = len(content) // 4
        cleaned_tokens = len(cleaned) // 4

    token_savings = orig_tokens - cleaned_tokens
    token_savings_ratio = token_savings / max(orig_tokens, 1)  # avoid div-by-0

    return {
        "original_tokens": orig_tokens,
        "cleaned_tokens": cleaned_tokens,
        "token_savings": token_savings,
        "token_savings_ratio": round(token_savings_ratio, 4),
        "had_thinking": True,
        "snippet_summary": snippet_text.strip()[:512],
        # If savings > 50%, compression checkpoint should prefer cleaned count
        "is_compression_sensitive": token_savings_ratio > 0.5,
    }
