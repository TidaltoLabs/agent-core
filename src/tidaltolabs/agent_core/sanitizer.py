"""通用文本与审计载荷敏感凭据脱敏管线。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SanitizerRule:
    """单条正则脱敏规则。"""

    name: str
    pattern: re.Pattern[str]
    replacement: str = "[REDACTED]"


DEFAULT_SANITIZER_RULES: tuple[SanitizerRule, ...] = (
    SanitizerRule(
        name="bearer_jwt",
        pattern=re.compile(r"Bearer\s+[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+", re.IGNORECASE),
        replacement="Bearer [REDACTED_JWT]",
    ),
    SanitizerRule(
        name="bearer_token",
        pattern=re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
        replacement="Bearer [REDACTED_TOKEN]",
    ),
    SanitizerRule(
        name="api_keys",
        pattern=re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{16,}|token-[A-Za-z0-9_\-]{8,})\b"),
        replacement="[REDACTED_KEY]",
    ),
    SanitizerRule(
        name="dsn_password",
        pattern=re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:\s/]+:)([^@\s/]+)(@)"),
        replacement=r"\1[REDACTED]\3",
    ),
    SanitizerRule(
        name="kv_secret",
        pattern=re.compile(
            r"(?i)\b(password|passwd|secret|api_key|access_token|refresh_token)\b\s*([:=])\s*['\"]?([^\s,'\";\}]+)['\"]?"
        ),
        replacement=r"\1\2[REDACTED]",
    ),
)


class TextSanitizer:
    """可叠加自定义规则的通用凭据与隐私脱敏器。"""

    def __init__(self, extra_rules: Iterable[SanitizerRule] = ()) -> None:
        self._rules: tuple[SanitizerRule, ...] = DEFAULT_SANITIZER_RULES + tuple(extra_rules)

    def sanitize_text(self, text: str | None, *, max_len: int = 0) -> str:
        """对纯文本执行规则脱敏，可选截断长度（max_len <= 0 不截断）。"""
        if not text:
            return ""
        cleaned = str(text)
        for rule in self._rules:
            cleaned = rule.pattern.sub(rule.replacement, cleaned)
        if max_len > 0 and len(cleaned) > max_len:
            return cleaned[:max_len] + "...[已截断]"
        return cleaned

    def sanitize_payload(self, obj: Any, *, max_str_len: int = 2000) -> Any:
        """递归脱敏字典与列表载荷中的字符串值。"""
        if isinstance(obj, str):
            return self.sanitize_text(obj, max_len=max_str_len)
        if isinstance(obj, Mapping):
            return {k: self.sanitize_payload(v, max_str_len=max_str_len) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.sanitize_payload(it, max_str_len=max_str_len) for it in obj]
        if isinstance(obj, tuple):
            return tuple(self.sanitize_payload(it, max_str_len=max_str_len) for it in obj)
        return obj
