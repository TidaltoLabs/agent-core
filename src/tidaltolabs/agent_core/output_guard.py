"""输出重试策略、终态表面脱敏守卫与结构化防外溢兜底构建器。"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from tidaltolabs.agent_protocol import strip_dangling_chart_placeholders

from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog, clone_and_bind_prompt_catalog
from tidaltolabs.agent_core.sanitizer import TextSanitizer

#: 默认英文中性内部推理草稿与未闭合工具协议标记
DEFAULT_INTERNAL_DRAFT_MARKERS: tuple[str, ...] = DEFAULT_PROMPT_CATALOG.internal_draft_markers
DEFAULT_UNCLOSED_TOOL_TAG_MARKERS: tuple[str, ...] = DEFAULT_PROMPT_CATALOG.unclosed_tool_tag_markers


@dataclass(frozen=True)
class DraftInspection:
    """单步无工具调用输出草稿的质检结果。"""

    is_empty: bool
    is_malformed_draft: bool
    reason: str = ""


@dataclass(frozen=True)
class OutputRetryPolicy:
    """可控的模型空输出 / 内部草稿重试策略（支持外部配置开关热控）。"""

    enabled: bool = True
    max_retries: int = 2
    draft_markers: tuple[str, ...] | None = None
    tool_tag_markers: tuple[str, ...] | None = None
    prompt_catalog: PromptCatalog | None = None

    @property
    def _catalog(self) -> PromptCatalog:
        return self.prompt_catalog or DEFAULT_PROMPT_CATALOG

    def inspect_draft(self, text: str | None) -> DraftInspection:
        """检查文本是否为空、包含未闭合工具协议标签或误输出内部执行摘要。"""
        stripped = (text or "").strip()
        if not stripped:
            return DraftInspection(is_empty=True, is_malformed_draft=False, reason="empty_output")
        low = stripped.lower()
        tag_markers = (
            self.tool_tag_markers
            if self.tool_tag_markers is not None
            else self._catalog.unclosed_tool_tag_markers
        )
        draft_markers = (
            self.draft_markers if self.draft_markers is not None else self._catalog.internal_draft_markers
        )
        if any(tag in low for tag in tag_markers):
            return DraftInspection(is_empty=False, is_malformed_draft=True, reason="unclosed_tool_tag")
        if any(marker.lower() in low for marker in draft_markers):
            return DraftInspection(is_empty=False, is_malformed_draft=True, reason="internal_draft_marker")
        return DraftInspection(is_empty=False, is_malformed_draft=False, reason="")

    def should_retry(
        self,
        inspection: DraftInspection,
        *,
        retry_count: int,
        has_remaining_step_budget: bool = True,
    ) -> bool:
        """结合开关状态、剩余步数与已重试次数判断是否应当触发模型重生成。"""
        if not self.enabled or not has_remaining_step_budget:
            return False
        if retry_count >= max(0, int(self.max_retries)):
            return False
        return inspection.is_empty or inspection.is_malformed_draft

    def build_retry_instruction(
        self,
        inspection: DraftInspection,
        *,
        executed_tool_steps: int,
    ) -> str:
        """根据异常草稿原因与是否已取证生成聚焦纠偏提示，严禁注入冗余上下文。"""
        cat = self._catalog
        if inspection.is_malformed_draft and executed_tool_steps <= 0:
            return cat.retry_malformed_zero_steps
        if inspection.is_malformed_draft:
            return cat.retry_malformed_with_steps
        return cat.retry_empty_output


class OutputSurfaceGuard:
    """终态表面净化器：剥离含内部痕迹的 CoT 前言、草稿标签、悬空占位符与技术术语映射。"""

    def __init__(
        self,
        *,
        strip_cot_preamble: bool = True,
        draft_header_pattern: re.Pattern[str] | None = None,
        prelude_boundary_pattern: re.Pattern[str] | None = None,
        prelude_tech_signal_pattern: re.Pattern[str] | None = None,
        mode_term_replacements: Mapping[str, Mapping[str, str]] | None = None,
        mode_term_default_replacement: Mapping[str, str] | None = None,
        mode_term_patterns: Mapping[str, re.Pattern[str]] | None = None,
        sanitizer: TextSanitizer | None = None,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._explicit_draft_header_re = draft_header_pattern
        self._explicit_prelude_boundary_re = prelude_boundary_pattern
        self._explicit_prelude_tech_signal_re = prelude_tech_signal_pattern
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._strip_cot_preamble = strip_cot_preamble
        self._draft_header_re = draft_header_pattern or self._catalog.draft_header_pattern
        self._prelude_boundary_re = prelude_boundary_pattern or self._catalog.prelude_boundary_pattern
        self._prelude_tech_signal_re = prelude_tech_signal_pattern or self._catalog.prelude_tech_signal_pattern
        self._mode_term_replacements: dict[str, dict[str, str]] = {
            k: {tk.lower(): tv for tk, tv in v.items()}
            for k, v in (mode_term_replacements or {}).items()
        }
        self._mode_term_default_replacement: dict[str, str] = dict(mode_term_default_replacement or {})
        self._mode_term_patterns: dict[str, re.Pattern[str]] = dict(mode_term_patterns or {})
        self._sanitizer = (
            clone_and_bind_prompt_catalog(sanitizer, prompt_catalog)
            if (sanitizer is not None and prompt_catalog is not None)
            else sanitizer
        )

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时绑定目录并同步未锁定的默认正则与脱敏器副本（显式锁定绝不穿透）。"""
        if self._explicit_catalog is not None:
            return
        self._catalog = catalog
        if self._explicit_draft_header_re is None:
            self._draft_header_re = catalog.draft_header_pattern
        if self._explicit_prelude_boundary_re is None:
            self._prelude_boundary_re = catalog.prelude_boundary_pattern
        if self._explicit_prelude_tech_signal_re is None:
            self._prelude_tech_signal_re = catalog.prelude_tech_signal_pattern
        if self._sanitizer is not None:
            self._sanitizer = clone_and_bind_prompt_catalog(self._sanitizer, catalog)

    def clean(self, text: str | None, *, mode: str = "default") -> str:
        """执行终态正文清洗：剥离 CoT 过渡前言与草稿标头，按模式脱敏偶发技术标识符。"""
        cleaned = str(text or "")
        if not cleaned.strip():
            return cleaned

        if self._strip_cot_preamble:
            for match in self._prelude_boundary_re.finditer(cleaned):
                prefix = cleaned[: match.start()]
                suffix = cleaned[match.end() :].lstrip()
                if prefix.strip() and len(suffix) >= 40 and self._prelude_tech_signal_re.search(prefix):
                    cleaned = suffix
                    break

        cleaned = self._draft_header_re.sub("", cleaned).strip()

        term_map = self._mode_term_replacements.get(mode)
        term_re = self._mode_term_patterns.get(mode)
        if term_re is not None:
            default_term = self._mode_term_default_replacement.get(mode, self._catalog.default_service_label)
            mapping_ref = term_map or {}
            cleaned = term_re.sub(
                lambda m: mapping_ref.get(m.group(0).lower(), default_term),
                cleaned,
            )
        elif term_map:
            for raw_term, friendly_term in term_map.items():
                escaped = re.escape(raw_term)
                pat = rf"\b{escaped}\b" if (raw_term.isascii() and raw_term.replace("_", "").isalnum()) else escaped

                # 使用字面量返回函数，防止替换文本含 \1 / \g 时触发 re.sub 转义报错
                def _literal_replace(_m: re.Match[str], _rep: str = friendly_term) -> str:
                    return _rep

                cleaned = re.sub(pat, _literal_replace, cleaned, flags=re.IGNORECASE)

        if self._sanitizer is not None:
            cleaned = self._sanitizer.sanitize_text(cleaned)
        return cleaned

    def strip_dangling_placeholders(
        self,
        text: str,
        valid_ids: Collection[str],
        *,
        placeholder_pattern: re.Pattern[str] | None = None,
    ) -> str:
        """清除未匹配到真实已签发 ID 的悬空占位符，保持段落整洁。"""
        if not text:
            return text
        if placeholder_pattern is None:
            return strip_dangling_chart_placeholders(text, valid_ids)
        valid_set = {str(cid) for cid in valid_ids if cid}

        def _replace(match: re.Match[str]) -> str:
            cid = match.group(1) if match.lastindex else ""
            return match.group(0) if cid in valid_set else ""

        cleaned = placeholder_pattern.sub(_replace, text)
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


@dataclass(frozen=True)
class ModeFallbackProfile:
    """按运行模式隔离的收口总结约束与兜底文案配置（未填字段在渲染期动态回落至当前 PromptCatalog）。"""

    mode: str
    completed_label: str | None = None
    partial_data_template: str | None = None
    checked_scope_template: str | None = None
    empty_abort_template: str | None = None
    reason_section_title: str | None = None
    next_step_suggestion: str | None = None
    forbid_raw_identifiers: bool = False


def build_default_fallback_profile(
    mode: str = "default",
    catalog: PromptCatalog | None = None,
) -> ModeFallbackProfile:
    """依据 PromptCatalog 生成中性默认 ModeFallbackProfile。"""
    cat = catalog or DEFAULT_PROMPT_CATALOG
    return ModeFallbackProfile(
        mode=mode,
        completed_label=cat.fallback_completed_label,
        partial_data_template=cat.fallback_partial_data_template,
        checked_scope_template=cat.fallback_checked_scope_template,
        empty_abort_template=cat.fallback_empty_abort_template,
        reason_section_title=cat.fallback_reason_section_title,
        next_step_suggestion=cat.fallback_next_step_suggestion,
        forbid_raw_identifiers=False,
    )


class StructuredFallbackBuilder:
    """模式隔离的收口总结指令与中性防外溢兜底文本构建器。"""

    def __init__(
        self,
        *,
        profiles: Mapping[str, ModeFallbackProfile] | None = None,
        default_profile: ModeFallbackProfile | None = None,
        surface_guard: OutputSurfaceGuard | None = None,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._explicit_catalog: PromptCatalog | None = prompt_catalog
        self._explicit_default_profile = default_profile
        self._explicit_surface_guard = surface_guard
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._profiles = dict(profiles or {})
        self._default_profile = default_profile or build_default_fallback_profile("default", self._catalog)
        self._surface_guard = (
            clone_and_bind_prompt_catalog(surface_guard, prompt_catalog)
            if (surface_guard is not None and prompt_catalog is not None)
            else (surface_guard or OutputSurfaceGuard(prompt_catalog=self._catalog))
        )

    def bind_prompt_catalog(self, catalog: PromptCatalog) -> None:
        """在未显式指定 prompt_catalog 时绑定目录并刷新未锁定的默认档案与净化器副本（显式锁定绝不穿透）。"""
        if self._explicit_catalog is not None:
            return
        self._catalog = catalog
        if self._explicit_default_profile is None:
            self._default_profile = build_default_fallback_profile("default", catalog)
        self._surface_guard = clone_and_bind_prompt_catalog(self._surface_guard, catalog)

    def _resolve_profile(self, mode: str) -> ModeFallbackProfile:
        return self._profiles.get(mode, self._default_profile)

    def build_synthesis_prompt(
        self,
        *,
        user_message: str,
        mode: str,
        stop_reason: str,
        resolved_entities: Sequence[str] = (),
        outcome_summaries: Sequence[str] = (),
        checked_scopes: Sequence[str] = (),
        failure_reasons: Sequence[str] = (),
        has_table: bool = False,
        chart_ids: Sequence[str] = (),
        extra_hard_rules: Sequence[str] = (),
    ) -> str:
        """构建结合本轮真实进展与受阻原因的强制收口总结指令。"""
        cat = self._catalog
        profile = self._resolve_profile(mode)
        if stop_reason == "circuit_breaker":
            stop_desc = cat.synth_stop_circuit_breaker
        elif stop_reason == "empty_reply":
            stop_desc = cat.synth_stop_empty_reply
        else:
            stop_desc = cat.synth_stop_max_steps

        lines: list[str] = [
            cat.synth_header(stop_desc),
            cat.synth_user_goal_line(user_message.strip()[:300]),
        ]
        if resolved_entities:
            joined_entities = "; ".join(e for e in resolved_entities if e)
            lines.append(cat.synth_resolved_entities_line(joined_entities))
        if outcome_summaries:
            joined_outcomes = "; ".join(outcome_summaries)
            lines.append(cat.synth_outcomes_line(joined_outcomes))
        elif checked_scopes:
            joined_scopes = ", ".join(dict.fromkeys(checked_scopes))
            lines.append(cat.synth_checked_scopes_line(joined_scopes))
        if has_table:
            lines.append(cat.synth_has_table_note)
        if chart_ids:
            markers = ", ".join(f"[[chart:{cid}]]" for cid in chart_ids)
            lines.append(cat.synth_chart_ids_line(markers))

        if failure_reasons:
            dedup_reasons = list(dict.fromkeys(r for r in failure_reasons if r))
            if dedup_reasons:
                lines.append(cat.synth_failure_reasons_block("\n  * ".join(dedup_reasons)))

        hard_rules: list[str] = [
            cat.synth_rule_no_tools,
            cat.synth_rule_no_draft,
            cat.synth_rule_partial_and_reasons,
        ]
        next_idx = 4
        if profile.forbid_raw_identifiers:
            hard_rules.append(f"{next_idx}. {cat.synth_rule_forbid_raw_identifiers}")
            next_idx += 1
        for rule in extra_hard_rules:
            if rule and rule.strip():
                hard_rules.append(f"{next_idx}. {rule.strip()}")
                next_idx += 1
        lines.append(f"{cat.synth_rules_header}\n" + "\n".join(hard_rules))
        return "\n".join(lines)

    def build_fallback_text(
        self,
        *,
        user_message: str,
        mode: str,
        outcome_summaries: Sequence[str] = (),
        checked_scopes: Sequence[str] = (),
        failure_reasons: Sequence[str] = (),
        has_table: bool = False,
        chart_ids: Sequence[str] = (),
    ) -> str:
        """在总结模型调用失败或仍产出内部草稿时，生成模式隔离的中性兜底回复。"""
        cat = self._catalog
        profile = self._resolve_profile(mode)
        raw_q = user_message.strip()
        q_preview = raw_q[:60] + ("..." if len(raw_q) > 60 else "")

        completed_label = (
            profile.completed_label if profile.completed_label is not None else cat.fallback_completed_label
        )
        partial_tpl = (
            profile.partial_data_template
            if profile.partial_data_template is not None
            else cat.fallback_partial_data_template
        )
        checked_tpl = (
            profile.checked_scope_template
            if profile.checked_scope_template is not None
            else cat.fallback_checked_scope_template
        )
        empty_tpl = (
            profile.empty_abort_template
            if profile.empty_abort_template is not None
            else cat.fallback_empty_abort_template
        )
        reason_title = (
            profile.reason_section_title
            if profile.reason_section_title is not None
            else cat.fallback_reason_section_title
        )
        next_step = (
            profile.next_step_suggestion
            if profile.next_step_suggestion is not None
            else cat.fallback_next_step_suggestion
        )

        parts: list[str] = []
        if has_table or chart_ids or outcome_summaries:
            done_items = list(dict.fromkeys(item for item in outcome_summaries if item))
            done_desc = ", ".join(done_items) if done_items else completed_label
            parts.append(partial_tpl.format(question=q_preview, done_desc=done_desc))
            if chart_ids:
                parts.extend(f"[[chart:{cid}]]" for cid in chart_ids)
        elif checked_scopes:
            scope_items = list(dict.fromkeys(sc for sc in checked_scopes if sc))
            scope_desc = ", ".join(scope_items) if scope_items else cat.fallback_default_scope_label
            parts.append(checked_tpl.format(question=q_preview, scope_desc=scope_desc))
        else:
            parts.append(empty_tpl.format(question=q_preview))

        if failure_reasons:
            dedup_reasons = list(dict.fromkeys(r for r in failure_reasons if r))[:2]
            if dedup_reasons:
                parts.append(f"**{reason_title}**: " + "; ".join(dedup_reasons) + ".")

        if next_step:
            parts.append(f"**{cat.fallback_next_step_label}**: {next_step}")

        raw_text = "\n\n".join(parts)
        return self._surface_guard.clean(raw_text, mode=mode)
