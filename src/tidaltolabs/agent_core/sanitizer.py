"""通用文本与审计载荷敏感凭据脱敏管线。"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog

#: 保留 emoji ZWJ（零宽连接符），避免多码点组合 emoji 被拆散
_KEEP_FORMAT_CHARS: frozenset[str] = frozenset({"\u200d"})


def strip_tag_characters(text: str) -> str:
    """剔除 Unicode tag 字符（U+E0000–U+E007F），防止不可见 ASCII 隐形指令注入。"""
    if not text:
        return text
    return "".join(ch for ch in text if not 0xE0000 <= ord(ch) <= 0xE007F)


def sanitize_untrusted_line(text: str, fence_words: Sequence[str] = ()) -> str:
    """将不可信单行文本（记忆、群聊原话、外部摘要）净化后再嵌入围栏上下文。

    - 剔除 Unicode `Cf` 格式控制字符与 `U+E0000–U+E007F` tag 字符（保留 emoji ZWJ `\\u200d`）；
    - 折叠全部空白与换行为单空格，防止伪造 Markdown 标题或分段指令；
    - 半角方括号 `[` / `]` 全角化为 `［` / `］`，结构性封死围栏标记逃逸；
    - 迭代剔除 `fence_words` 至不再变化。
    """
    raw = strip_tag_characters(text or "")
    cleaned = "".join(
        ch for ch in raw if unicodedata.category(ch) != "Cf" or ch in _KEEP_FORMAT_CHARS
    )
    cleaned = " ".join(cleaned.split()).replace("[", "\uff3b").replace("]", "\uff3d")
    words = tuple(w for w in fence_words if w)
    if words:
        previous: str | None = None
        while previous != cleaned:
            previous = cleaned
            for word in words:
                cleaned = cleaned.replace(word, "")
    return cleaned


def fenced_block(
    header: str,
    lines: Sequence[str],
    *,
    notice: str,
    begin: str,
    end: str,
    sanitize: bool = False,
) -> str:
    """使用非指令声明与结构性围栏包裹不可信文本行。"""
    body_lines = (
        [sanitize_untrusted_line(line, (begin, end, f"[{begin}]", f"[{end}]")) for line in lines]
        if sanitize
        else list(lines)
    )
    return "\n".join([header, notice, f"[{begin}]", *body_lines, f"[{end}]"])


@dataclass(frozen=True)
class SanitizerRule:
    """单条正则脱敏规则。"""

    name: str
    pattern: re.Pattern[str]
    replacement: str = "[REDACTED]"


DEFAULT_SENSITIVE_KEY_EXACT: frozenset[str] = frozenset({
    "auth",
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "access_token",
    "refresh_token",
    "id_token",
    "authorization",
    "api_key",
    "apikey",
    "x_api_key",
    "private_key",
    "client_secret",
    "credential",
    "credentials",
    "cookie",
    "set_cookie",
})

DEFAULT_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "private_key",
    "access_key",
    "credential",
    "authorization",
    "auth_header",
    "basic_auth",
    "webhook",
    "dsn",
    "connection_string",
    "jdbc_url",
)

DEFAULT_NON_SECRET_KEYS: frozenset[str] = frozenset({
    "ref_token",
    "input_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "guard_input_tokens",
    "fast_lane_input_tokens",
})

DEFAULT_SANITIZER_RULES: tuple[SanitizerRule, ...] = (
    SanitizerRule(
        name="pem_private_key",
        pattern=re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"
        ),
        replacement="[REDACTED_PRIVATE_KEY]",
    ),
    SanitizerRule(
        name="bearer_jwt",
        pattern=re.compile(r"Bearer\s+[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+", re.IGNORECASE),
        replacement="Bearer [REDACTED_JWT]",
    ),
    SanitizerRule(
        name="bearer_token",
        pattern=re.compile(r"Bearer\s+[A-Za-z0-9._~+/\-]{6,}", re.IGNORECASE),
        replacement="Bearer [REDACTED_TOKEN]",
    ),
    SanitizerRule(
        name="basic_auth",
        pattern=re.compile(r"\b(Basic)\s+[A-Za-z0-9+/]{8,}={0,2}\b", re.IGNORECASE),
        replacement=r"\1 ***",
    ),
    SanitizerRule(
        name="raw_jwt",
        pattern=re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}\b"),
        replacement="[REDACTED_JWT]",
    ),
    SanitizerRule(
        name="api_keys",
        pattern=re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{16,}|token-[A-Za-z0-9_\-]{8,})\b"),
        replacement="[REDACTED_KEY]",
    ),
    SanitizerRule(
        name="webhook_url",
        pattern=re.compile(
            r"https?://(?:oapi\.dingtalk\.com|qyapi\.weixin\.qq\.com|hooks\.slack\.com|"
            r"open\.feishu\.cn|hooks\.feishu\.cn)[^\s\"'<>]*",
            re.IGNORECASE,
        ),
        replacement="[REDACTED_WEBHOOK]",
    ),
    SanitizerRule(
        name="dsn_password",
        pattern=re.compile(
            r"((?:mysql|postgresql|postgres|redis|amqp|mongodb|clickhouse|starrocks|oracle|jdbc:[a-z0-9]+)"
            r"(?:\+[a-z0-9]+)?://[^/\s:@\"']+:)([^@/\s\"']+)(@)",
            re.IGNORECASE,
        ),
        replacement=r"\1[REDACTED]\3",
    ),
    SanitizerRule(
        name="json_secret",
        pattern=re.compile(
            r'(?i)"(password|passwd|pwd|secret|app_secret|token|access_token|refresh_token|'
            r'api_key|x-api-key|authorization)"\s*:\s*"([^"]*)"'
        ),
        replacement=r'"\1":"***"',
    ),
    SanitizerRule(
        name="kv_secret",
        pattern=re.compile(
            r"(?i)\b(password|passwd|pwd|secret|app_secret|api_key|x-api-key|access_token|"
            r"refresh_token|private_key)\b\s*([:=])\s*['\"]?([^\s,;\"'&\}]+)['\"]?"
        ),
        replacement=r"\1\2[REDACTED]",
    ),
)


class TextSanitizer:
    """可叠加自定义规则与敏感键字典的通用凭据与隐私脱敏器。"""

    def __init__(
        self,
        extra_rules: Iterable[SanitizerRule] = (),
        *,
        extra_sensitive_keys: Iterable[str] = (),
        extra_non_secret_keys: Iterable[str] = (),
        truncate_suffix: str | None = None,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._explicit_truncate_suffix: str | None = truncate_suffix
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._rules: tuple[SanitizerRule, ...] = DEFAULT_SANITIZER_RULES + tuple(extra_rules)
        self._sensitive_exact: frozenset[str] = DEFAULT_SENSITIVE_KEY_EXACT | frozenset(
            str(k).strip().lower().replace("-", "_") for k in extra_sensitive_keys if str(k).strip()
        )
        self._non_secret_exact: frozenset[str] = DEFAULT_NON_SECRET_KEYS | frozenset(
            str(k).strip().lower().replace("-", "_") for k in extra_non_secret_keys if str(k).strip()
        )
        self._truncate_suffix = (
            truncate_suffix if truncate_suffix is not None else self._catalog.sanitizer_truncate_suffix
        )

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时自动绑定控制平面提示词目录。"""
        if self._explicit_catalog is None:
            self._catalog = catalog
            if self._explicit_truncate_suffix is None:
                self._truncate_suffix = catalog.sanitizer_truncate_suffix

    def is_sensitive_key(self, key: str) -> bool:
        """判断字典键名是否属于凭据/密钥字段（排除已知 Token 计数字段）。"""
        low = str(key).strip().lower().replace("-", "_")
        if low in self._non_secret_exact:
            return False
        if low in self._sensitive_exact:
            return True
        return any(sub in low for sub in DEFAULT_SENSITIVE_KEY_SUBSTRINGS)

    def sanitize_text(self, text: str | None, *, max_len: int = 0) -> str:
        """对纯文本执行规则脱敏，可选截断长度（max_len <= 0 不截断）。"""
        if not text:
            return ""
        cleaned = str(text)
        for rule in self._rules:
            cleaned = rule.pattern.sub(rule.replacement, cleaned)
        if max_len > 0 and len(cleaned) > max_len:
            suffix = self._truncate_suffix
            if len(suffix) >= max_len:
                return cleaned[:max_len]
            return cleaned[: max_len - len(suffix)] + suffix
        return cleaned

    def sanitize_payload(
        self,
        obj: Any,
        *,
        max_str_len: int = 2000,
        max_depth: int = 6,
        max_items: int = 50,
        redact_sensitive_keys: bool = True,
        _depth: int = 0,
    ) -> Any:
        """递归脱敏字典与列表载荷，执行敏感键整值掩码、深度熔断与容器元素数限幅。"""
        if obj is None or isinstance(obj, bool):
            return obj
        if isinstance(obj, int):
            return obj
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, str):
            return self.sanitize_text(obj, max_len=max_str_len)
        if _depth >= max_depth:
            return "[...]"
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for idx, (k, v) in enumerate(obj.items()):
                if idx >= max_items:
                    out["_truncated"] = self._catalog.sanitizer_truncated_mapping(len(obj))
                    break
                ks = str(k)
                if redact_sensitive_keys and self.is_sensitive_key(ks):
                    out[ks] = "***"
                else:
                    out[ks] = self.sanitize_payload(
                        v,
                        max_str_len=max_str_len,
                        max_depth=max_depth,
                        max_items=max_items,
                        redact_sensitive_keys=redact_sensitive_keys,
                        _depth=_depth + 1,
                    )
            return out
        if isinstance(obj, (list, tuple, set)):
            seq = list(obj)
            items = [
                self.sanitize_payload(
                    it,
                    max_str_len=max_str_len,
                    max_depth=max_depth,
                    max_items=max_items,
                    redact_sensitive_keys=redact_sensitive_keys,
                    _depth=_depth + 1,
                )
                for it in seq[:max_items]
            ]
            if len(seq) > max_items:
                items.append(self._catalog.sanitizer_omitted_items(len(seq) - max_items))
            return tuple(items) if isinstance(obj, tuple) else items
        return self.sanitize_text(str(obj), max_len=max_str_len)
