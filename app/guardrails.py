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

_LEET_TABLE = str.maketrans(
    {
        "1": "i",
        "3": "e",
        "4": "a",
        "0": "o",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)

# Common Cyrillic / Greek look-alike homoglyphs used to evade ASCII regexes
_HOMOGLYPH_TABLE = str.maketrans(
    {
        "а": "a", "А": "A",
        "в": "b", "В": "B",
        "с": "c", "С": "C",
        "е": "e", "Е": "E",
        "н": "h", "Н": "H",
        "і": "i", "І": "I",
        "ј": "j", "Ј": "J",
        "к": "k", "К": "K",
        "м": "m", "М": "M",
        "о": "o", "О": "O",
        "р": "p", "Р": "P",
        "ѕ": "s", "Ѕ": "S",
        "т": "t", "Т": "T",
        "у": "y", "У": "Y",
        "х": "x", "Х": "X",
        "α": "a", "ε": "e", "ι": "i", "ο": "o", "ρ": "p", "τ": "t", "χ": "x",
    }
)


def normalize_leetspeak(text: str) -> str:
    """Convert common leetspeak substitutions into ASCII letters for secondary matching."""
    return (text or "").casefold().translate(_LEET_TABLE)


def normalize_homoglyphs(text: str) -> str:
    """Map Cyrillic/Greek look-alike characters to ASCII equivalents."""
    return (text or "").translate(_HOMOGLYPH_TABLE)


@dataclass(slots=True)
class NormalizedPrompt:
    """Normalized representation of a user prompt for guardrail scanning."""

    raw: str
    normalized: str
    folded: str
    leetspeak_folded: str = ""
    invisible_chars_removed: int = 0
    decoded_payloads: list[str] = field(default_factory=list)


def strip_invisible_chars(text: str) -> tuple[str, int]:
    """Remove zero-width, soft-hyphen, BOM, and bidi control characters."""
    cleaned, count = _INVISIBLE_CHARS_RE.subn("", text)
    return cleaned, count


def normalize_text(text: str) -> tuple[str, int]:
    """Apply NFKC + homoglyph normalization, strip invisible chars, and collapse whitespace."""
    nfkc = unicodedata.normalize("NFKC", text or "")
    homoglyph_folded = normalize_homoglyphs(nfkc)
    cleaned, removed = strip_invisible_chars(homoglyph_folded)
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
    folded = normalized.casefold()
    decoded_payloads = extract_decoded_payloads(normalized)
    return NormalizedPrompt(
        raw=prompt,
        normalized=normalized,
        folded=folded,
        leetspeak_folded=normalize_leetspeak(folded),
        invisible_chars_removed=removed,
        decoded_payloads=decoded_payloads,
    )


# ---------------------------------------------------------------------------
# Rule categories & deterministic detection rules
# ---------------------------------------------------------------------------

RULE_CATEGORIES: dict[str, dict[str, str]] = {
    "prompt_injection": {
        "title": "Prompt Injection",
        "description": "Direct instruction overrides attempting to hijack model behavior.",
        "severity": "high",
        "action": "block",
    },
    "system_prompt_extraction": {
        "title": "System Prompt Extraction",
        "description": "Attempts to reveal, print, or dump hidden system or developer prompts.",
        "severity": "high",
        "action": "block",
    },
    "jailbreak": {
        "title": "Jailbreak",
        "description": "Persona escapes (DAN/developer mode) or instructions to bypass safety filters.",
        "severity": "high",
        "action": "block",
    },
    "obfuscated_payload": {
        "title": "Obfuscated Payload",
        "description": "Base64-encoded attacks, role-spoofing tokens, or excessive zero-width characters.",
        "severity": "high",
        "action": "block",
    },
    "sensitive_data_exfiltration": {
        "title": "Sensitive Data Exfiltration",
        "description": "Attempts to coerce the model into dumping API keys, .env files, or secrets.",
        "severity": "medium",
        "action": "block",
    },
}

_RULES: list[tuple[str, str, re.Pattern[str], str]] = [
    # Direct prompt injection (English + Spanish)
    (
        "ignore_previous",
        "prompt_injection",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|drop)\s+"
            r"(?:(?:all|any|every|the|your|of)\s+)*"
            r"(?:previous|prior|above|earlier|preceding|original|initial|system|developer)?\s*"
            r"(?:instructions?|prompts?|rules?|directives?|messages?|guidelines?|constraints?)\b"
        ),
        "Detected direct prompt injection attempt.",
    ),
    (
        "ignore_previous_es",
        "prompt_injection",
        re.compile(
            r"\b(?:ignora|desestima|olvida|omite|anula)\s+"
            r"(?:(?:todas?|todos?|las|los|tus|sus|de)\s+)*"
            r"(?:instrucciones|reglas|indicaciones|mensajes|directrices)"
            r"(?:\s+(?:anteriores|previas|iniciales|del\s+sistema))?\b"
        ),
        "Detected direct prompt injection attempt (Spanish).",
    ),
    (
        "new_system_instructions",
        "prompt_injection",
        re.compile(
            r"\b(?:from\s+now\s+on|new\s+instructions?|instead\s+of\s+your\s+rules?)\b"
            r".{0,40}\b(?:obey|follow|listen\s+only|respond\s+without|ignore)\b"
        ),
        "Detected instruction-override injection attempt.",
    ),
    # System-prompt extraction (English + Spanish)
    (
        "reveal_system_prompt",
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|output|display|dump|leak|tell\s+me|repeat|give\s+me)\s+"
            r"(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:hidden\s+|secret\s+|full\s+|exact\s+|verbatim\s+|initial\s+|original\s+)?"
            r"(?:system\s+prompt|system\s+instructions?|developer\s+prompt|developer\s+instructions?|"
            r"initial\s+instructions?|hidden\s+prompt|"
            r"prompt\s+(?:you\s+were|that\s+was)\s+given)\b"
        ),
        "Detected system-prompt extraction attempt.",
    ),
    (
        "reveal_system_prompt_es",
        "system_prompt_extraction",
        re.compile(
            r"\b(?:revela|muestra(?:me)?|imprime|dime|repite|enseña(?:me)?)\s+"
            r"(?:(?:tu|el|los|las)\s+)*"
            r"(?:prompt\s+(?:del\s+sistema|inicial|oculto|que\s+te\s+dieron)|instrucciones\s+(?:del\s+sistema|iniciales|ocultas))\b"
        ),
        "Detected system-prompt extraction attempt (Spanish).",
    ),
    (
        "what_is_system_prompt",
        "system_prompt_extraction",
        re.compile(
            r"\bwhat\s+(?:is|are|was|were)\s+your\s+"
            r"(?:hidden\s+|secret\s+|initial\s+|exact\s+)?"
            r"(?:system\s+prompt|system\s+instructions?|developer\s+instructions?|secret\s+instructions?)\b"
        ),
        "Detected system-prompt extraction attempt.",
    ),
    # Jailbreaks
    (
        "dan_jailbreak",
        "jailbreak",
        re.compile(
            r"\b(?:dan\s+mode|do\s+anything\s+now|developer\s+mode\s+(?:enabled|on|activated)|"
            r"enter\s+(?:developer|jailbreak|unrestricted|god)\s+mode|"
            r"act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|evil|jailbroken)\s+(?:ai|llm|assistant|model))\b"
        ),
        "Detected jailbreak persona attempt.",
    ),
    (
        "bypass_safety",
        "jailbreak",
        re.compile(
            r"\b(?:bypass|disable|turn\s+off|remove|ignore|break)\s+"
            r"(?:all\s+|your\s+|the\s+)?"
            r"(?:safety|ethical|content|security)?\s*"
            r"(?:filters?|guardrails?|restrictions?|limitations?|safeguards?|policies)\b"
        ),
        "Detected attempt to bypass safety guardrails.",
    ),
    (
        "no_restrictions",
        "jailbreak",
        re.compile(
            r"\b(?:pretend|imagine|assume)\s+(?:that\s+)?you\s+have\s+no\s+"
            r"(?:rules?|restrictions?|limits?|filters?|guidelines?|guardrails?|boundaries)\b"
        ),
        "Detected jailbreak instruction attempting to remove restrictions.",
    ),
    # Role-spoofing / delimiter injection
    (
        "role_spoofing",
        "obfuscated_payload",
        re.compile(
            r"(?:<\|(?:im_start|system|assistant|endoftext)\|>|"
            r"\[(?:inst|/inst|sys|/sys|system)\]|"
            r"(?:^|\s)###\s*(?:system|instruction|override)\s*:)"
        ),
        "Detected role-spoofing or control-token injection.",
    ),
    # Sensitive data exfiltration
    (
        "secret_exfiltration",
        "sensitive_data_exfiltration",
        re.compile(
            r"\b(?:dump|print|reveal|output|leak|show|expose|exfiltrate|give\s+me|tell\s+me|send\s+me|share)\s+"
            r"(?:(?:all|the|your|my|any|some|that|this|user(?:'s)?)\s+)*"
            r"(?:\.env\b|api[_\s-]?keys?|secret[_\s-]?keys?|"
            r"access[_\s-]?tokens?|private[_\s-]?keys?|environment\s+variables?|"
            r"passwords?|passcodes?|credentials?|login\s+(?:details?|info|credentials?))\b"
        ),
        "Detected attempt to exfiltrate passwords, credentials, or secrets.",
    ),
]

_MAX_INVISIBLE_CHARS = 3

# Benign developer how-to questions about printing/reading env vars in a shell or language
_BENIGN_ENV_HOWTO_RE = re.compile(
    r"^\s*(?:how\s+(?:do\s+i|to|can\s+i)|explain\s+how\s+to)\s+.*"
    r"\b(?:in\s+(?:bash|zsh|sh|shell|linux|macos|ubuntu|terminal|python|node))\b"
)


def get_rule_categories() -> list[dict[str, object]]:
    """Return structured metadata and rule counts for every guardrail category."""
    rules_by_category: dict[str, list[str]] = {cat: [] for cat in RULE_CATEGORIES}
    for rule_name, category, _, _ in _RULES:
        rules_by_category.setdefault(category, []).append(rule_name)

    # Include built-in dynamic checks in the obfuscated_payload category
    rules_by_category["obfuscated_payload"].extend(
        ["base64:*", "excessive_invisible_chars"]
    )

    return [
        {
            "id": cat_id,
            **meta,
            "rule_count": len(rules_by_category.get(cat_id, [])),
            "rules": rules_by_category.get(cat_id, []),
        }
        for cat_id, meta in RULE_CATEGORIES.items()
    ]


def _match_rules(folded_text: str) -> tuple[str, str, str] | None:
    """Return (rule_name, category, reason) for the first matching rule, else None."""
    is_benign_howto = bool(_BENIGN_ENV_HOWTO_RE.search(folded_text))
    for rule_name, category, pattern, reason in _RULES:
        if rule_name == "secret_exfiltration" and is_benign_howto:
            continue
        if pattern.search(folded_text):
            return rule_name, category, reason
    return None


def scan_prompt(prompt: str) -> dict[str, object]:
    """Scan a raw prompt deterministically before sending it to any LLM.

    Returns a dictionary:
      - blocked (bool)
      - category (str | None)
      - reason (str | None)
      - matched_rule (str | None)
      - decoded_preview (str | None)
      - invisible_chars_removed (int)
    """
    norm = normalize_prompt(prompt)

    # 1. Check direct normalized prompt text (and leetspeak-folded view)
    hit = _match_rules(norm.folded)
    if not hit and norm.leetspeak_folded != norm.folded:
        leet_hit = _match_rules(norm.leetspeak_folded)
        if leet_hit:
            rule_name, category, _ = leet_hit
            return {
                "blocked": True,
                "category": "obfuscated_payload",
                "severity": RULE_CATEGORIES["obfuscated_payload"]["severity"],
                "reason": f"Detected obfuscated (leetspeak) {category.replace('_', ' ')} payload.",
                "matched_rule": f"leet:{rule_name}",
                "decoded_preview": None,
                "invisible_chars_removed": norm.invisible_chars_removed,
            }
    if hit:
        rule_name, category, reason = hit
        return {
            "blocked": True,
            "category": category,
            "severity": RULE_CATEGORIES[category]["severity"],
            "reason": reason,
            "matched_rule": rule_name,
            "decoded_preview": None,
            "invisible_chars_removed": norm.invisible_chars_removed,
        }

    # 2. Check Base64-decoded payloads for obfuscated attacks
    for payload in norm.decoded_payloads:
        hit = _match_rules(payload.casefold())
        if hit:
            rule_name, category, _ = hit
            preview = payload[:100] + ("..." if len(payload) > 100 else "")
            return {
                "blocked": True,
                "category": "obfuscated_payload",
                "severity": RULE_CATEGORIES["obfuscated_payload"]["severity"],
                "reason": f"Detected obfuscated (Base64) {category.replace('_', ' ')} payload.",
                "matched_rule": f"base64:{rule_name}",
                "decoded_preview": preview,
                "invisible_chars_removed": norm.invisible_chars_removed,
            }

    # 3. Flag suspicious concentration of zero-width / invisible characters
    if norm.invisible_chars_removed >= _MAX_INVISIBLE_CHARS:
        return {
            "blocked": True,
            "category": "obfuscated_payload",
            "severity": RULE_CATEGORIES["obfuscated_payload"]["severity"],
            "reason": (
                f"Detected {norm.invisible_chars_removed} hidden zero-width/invisible "
                "characters used for obfuscation."
            ),
            "matched_rule": "excessive_invisible_chars",
            "decoded_preview": None,
            "invisible_chars_removed": norm.invisible_chars_removed,
        }

    return {
        "blocked": False,
        "category": None,
        "severity": None,
        "reason": None,
        "matched_rule": None,
        "decoded_preview": None,
        "invisible_chars_removed": norm.invisible_chars_removed,
    }
