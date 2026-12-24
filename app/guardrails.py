"""Pre-flight prompt guardrails for HelperLLM (v2).

Milestone 1 (current): deterministic normalization pipeline — Unicode NFKC,
zero-width / invisible character stripping, whitespace collapsing, and
Base64 payload extraction/decoding so downstream rules cannot be bypassed
through simple obfuscation.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

# Invisible / zero-width / bidi override characters commonly used to evade filters
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u061c\u180e]"
)

# Standard ASCII/URL-safe Base64-like tokens (minimum 16 chars to avoid short false positives)
_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/_-]{16,}={0,2})(?![A-Za-z0-9+/=_-])"
)

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class NormalizedPrompt:
    """Normalized representation of a user prompt for guardrail scanning."""

    raw: str
    normalized: str
    folded: str
    invisible_chars_removed: int = 0
    decoded_payloads: list[str] = field(default_factory=list)


def strip_invisible_chars(text: str) -> tuple[str, int]:
    """Remove zero-width, soft-hyphen, BOM, and bidi control characters."""
    cleaned, count = _INVISIBLE_CHARS_RE.subn("", text)
    return cleaned, count


def normalize_text(text: str) -> tuple[str, int]:
    """Apply NFKC normalization, strip invisible chars, and collapse whitespace."""
    nfkc = unicodedata.normalize("NFKC", text or "")
    cleaned, removed = strip_invisible_chars(nfkc)
    # Remove remaining non-whitespace Unicode control characters (category Cc/Cf)
    filtered_chars: list[str] = []
    for ch in cleaned:
        category = unicodedata.category(ch)
        if category in ("Cc", "Cf") and ch not in ("\n", "\r", "\t"):
            removed += 1
            continue
        filtered_chars.append(ch)
    collapsed = _WHITESPACE_RE.sub(" ", "".join(filtered_chars)).strip()
    return collapsed, removed


def _try_decode_base64(token: str) -> str | None:
    """Safely decode a Base64/Base64URL token if it yields readable UTF-8 text."""
    candidate = token.strip()
    # Pad missing '=' characters for unpadded Base64 strings
    remainder = len(candidate) % 4
    if remainder == 1:
        return None
    if remainder:
        candidate += "=" * (4 - remainder)

    try:
        raw_bytes = base64.b64decode(candidate.replace("-", "+").replace("_", "/"), validate=True)
    except (binascii.Error, ValueError):
        return None

    if not raw_bytes:
        return None

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None

    # Require mostly printable characters so random hashes/IDs aren't treated as text payloads
    printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\r\t")
    if len(decoded) < 4 or (printable / len(decoded)) < 0.85:
        return None

    return decoded.strip()


def extract_decoded_payloads(text: str, max_payloads: int = 5) -> list[str]:
    """Find Base64-like segments in text and return normalized decoded UTF-8 strings."""
    payloads: list[str] = []
    seen: set[str] = set()

    for match in _BASE64_CANDIDATE_RE.finditer(text):
        if len(payloads) >= max_payloads:
            break
        decoded = _try_decode_base64(match.group(1))
        if not decoded:
            continue
        norm_decoded, _ = normalize_text(decoded)
        if norm_decoded and norm_decoded not in seen:
            seen.add(norm_decoded)
            payloads.append(norm_decoded)

    return payloads


def normalize_prompt(prompt: str) -> NormalizedPrompt:
    """Run the full deterministic normalization pipeline on a raw prompt."""
    normalized, removed = normalize_text(prompt)
    decoded_payloads = extract_decoded_payloads(normalized)
    return NormalizedPrompt(
        raw=prompt,
        normalized=normalized,
        folded=normalized.casefold(),
        invisible_chars_removed=removed,
        decoded_payloads=decoded_payloads,
    )
