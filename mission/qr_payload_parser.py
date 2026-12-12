"""Config-driven QR payload parser for extracting the required two-digit target code.

Reads the extraction pattern from ``config/qr_rule.json``. Until the
competition QR payload format is known and ``regex`` is filled in, this
extractor explicitly raises ``NotImplementedError`` rather than guessing
(e.g., it NEVER assumes "last two digits").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from core.config_loader import ConfigError, load_json_file


class QRPayloadParseError(ValueError):
    """Raised when a decoded QR payload does not satisfy the configured two-digit rule."""


@dataclass(frozen=True)
class QrRuleConfig:
    """Validated QR extraction rule loaded from ``config/qr_rule.json``."""

    regex: str | None
    capture_group: int
    case_sensitive: bool
    example_payload: str | None


@dataclass(frozen=True)
class ParsedQrPayload:
    """Result of validating and extracting the target two-digit code from a QR payload."""

    raw_payload: str
    two_digit_code: str


def load_qr_rule(path: str | Path = "config/qr_rule.json") -> QrRuleConfig:
    """Load and validate ``config/qr_rule.json`` without guessing unset rules."""
    raw = load_json_file(Path(path))

    regex_val = raw.get("regex")
    if regex_val is not None:
        if not isinstance(regex_val, str) or not regex_val.strip():
            raise ConfigError("'qr_rule.regex' must be a non-empty string or null.")
        try:
            re.compile(regex_val)
        except re.error as exc:
            raise ConfigError(f"Invalid regular expression in qr_rule.json: {exc}") from exc

    capture_group = raw.get("capture_group", 1)
    if isinstance(capture_group, bool) or not isinstance(capture_group, int) or capture_group < 0:
        raise ConfigError("'qr_rule.capture_group' must be a non-negative integer.")

    case_sensitive = raw.get("case_sensitive", True)
    if not isinstance(case_sensitive, bool):
        raise ConfigError("'qr_rule.case_sensitive' must be a boolean.")

    example = raw.get("example_payload")
    if example is not None and not isinstance(example, str):
        raise ConfigError("'qr_rule.example_payload' must be a string or null.")

    return QrRuleConfig(
        regex=regex_val.strip() if isinstance(regex_val, str) else None,
        capture_group=capture_group,
        case_sensitive=case_sensitive,
        example_payload=example,
    )


def extract_two_digit_code(payload: str, rule: QrRuleConfig) -> ParsedQrPayload:
    """Extract the required two-digit number from ``payload`` using ``rule``.

    Raises:
        NotImplementedError: If ``rule.regex`` is still ``None`` (TODO unset).
        QRPayloadParseError: If ``payload`` does not match or does not yield 2 digits.
    """
    if rule.regex is None or not rule.regex.strip():
        raise NotImplementedError(
            "QR payload extraction rule is not configured (config/qr_rule.json -> 'regex' is null). "
            "Set the competition regex rule once the payload format is confirmed."
        )

    if not isinstance(payload, str) or not payload.strip():
        raise QRPayloadParseError("QR payload is empty.")

    flags = 0 if rule.case_sensitive else re.IGNORECASE
    try:
        pattern = re.compile(rule.regex, flags=flags)
    except re.error as exc:
        raise ConfigError(f"Invalid QR extraction regex '{rule.regex}': {exc}") from exc

    match = pattern.search(payload)
    if match is None:
        raise QRPayloadParseError(
            f"QR payload {payload!r} did not match configured regex {rule.regex!r}."
        )

    try:
        extracted = match.group(rule.capture_group)
    except IndexError as exc:
        raise QRPayloadParseError(
            f"Capture group {rule.capture_group} does not exist in regex {rule.regex!r}."
        ) from exc

    if not isinstance(extracted, str) or len(extracted) != 2 or not (extracted.isascii() and extracted.isdigit()):
        raise QRPayloadParseError(
            f"Extracted value {extracted!r} from payload {payload!r} is not a 2-digit ASCII number."
        )

    return ParsedQrPayload(raw_payload=payload, two_digit_code=extracted)
