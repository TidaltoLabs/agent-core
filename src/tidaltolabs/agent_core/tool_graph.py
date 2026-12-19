"""确定性工具关联图谱：零 LLM/零向量推导 ID 生产-消费边、读写配对、参数提示编译与图增强检索。"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tidaltolabs.agent_core.context import thaw_json_value
from tidaltolabs.agent_core.policy import ToolRiskLevel
from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog
from tidaltolabs.agent_core.tools import ToolSpec

#: 识别 `<entity>_id` / `<entity>_ids` 参数命名模式
_ID_PARAM_RE = re.compile(r"^(?P<entity>[a-z][a-z0-9_]*?)_ids?$")
#: 允许作为实体 ID 产出源的返回规模
_PRODUCER_SCALES = frozenset({"paged", "bounded"})


@dataclass(frozen=True)
class ToolGraph:
    """不可变工具关系图（进程启动或工具同步后构建，后续只读）。"""

    by_domain: dict[str, tuple[str, ...]]
    id_producers: dict[str, tuple[str, ...]]
    id_consumers: dict[str, tuple[str, ...]]
    read_write_pairs: dict[str, tuple[str, ...]]
    unresolved_id_params: tuple[str, ...]
    meta_tools: frozenset[str] = field(default_factory=frozenset)

    def producers_of(self, entity: str) -> tuple[str, ...]:
        """返回可产出指定实体 ID 的只读工具名元组。"""
        return self.id_producers.get(entity, ())

    def neighbors(self, tool_name: str) -> dict[str, tuple[str, ...]]:
        """按边类型返回指定工具在图上的邻居集合（`same_domain` / `writes`）。"""
        out: dict[str, tuple[str, ...]] = {}
        for names in self.by_domain.values():
            if tool_name in names:
                out["same_domain"] = tuple(n for n in names if n != tool_name)
                break
        if tool_name in self.read_write_pairs:
            out["writes"] = self.read_write_pairs[tool_name]
        return out


def extract_consumed_entities(spec: ToolSpec) -> list[str]:
    """提取工具 parameters_schema 中消费的 `<entity>_id` / `<entity>_ids` 实体名称列表。"""
    props = spec.parameters_schema.get("properties") if isinstance(spec.parameters_schema, Mapping) else None
    if not isinstance(props, Mapping):
        return []
    entities: list[str] = []
    for param_name in props:
        match = _ID_PARAM_RE.match(str(param_name))
        if match:
            entities.append(match.group("entity"))
    return entities


_extract_consumed_entities = extract_consumed_entities


def build_tool_graph(
    tools: Sequence[ToolSpec],
    *,
    entity_domain_alias: Mapping[str, str] | None = None,
    known_no_producer: Mapping[str, str] | None = None,
) -> ToolGraph:
    """基于 `ToolSpec` 元数据构建确定性工具关联图。"""
    alias = dict(entity_domain_alias or {})
    known_missing = set((known_no_producer or {}).keys())

    by_domain: dict[str, list[str]] = defaultdict(list)
    consumers: dict[str, list[str]] = defaultdict(list)
    consumed_by_tool: dict[str, set[str]] = {}
    meta_tools: set[str] = set()
    domain_readers: dict[str, list[str]] = defaultdict(list)
    domain_writers: dict[str, list[str]] = defaultdict(list)

    for spec in tools:
        if spec.is_meta:
            meta_tools.add(spec.name)
        eff_domain = (spec.domain or spec.pack or "").strip()
        if eff_domain:
            by_domain[eff_domain].append(spec.name)
            if spec.risk_level == ToolRiskLevel.READ:
                domain_readers[eff_domain].append(spec.name)
            else:
                domain_writers[eff_domain].append(spec.name)

        ents = extract_consumed_entities(spec)
        consumed_by_tool[spec.name] = set(ents)
        for ent in ents:
            if spec.name not in consumers[ent]:
                consumers[ent].append(spec.name)

    producers: dict[str, list[str]] = defaultdict(list)
    for spec in tools:
        if spec.is_meta or spec.not_a_producer:
            continue
        for ent in spec.produces_entities:
            if ent and spec.name not in producers[ent]:
                producers[ent].append(spec.name)
        if spec.risk_level != ToolRiskLevel.READ or spec.result_scale not in _PRODUCER_SCALES:
            continue
        eff_domain = (spec.domain or spec.pack or "").strip()
        if not eff_domain:
            continue
        for ent in consumers:
            mapped_domain = alias.get(ent, ent)
            if mapped_domain != eff_domain:
                continue
            if ent in consumed_by_tool.get(spec.name, set()):
                continue
            if spec.name not in producers[ent]:
                producers[ent].append(spec.name)

    read_write_pairs: dict[str, tuple[str, ...]] = {}
    for dom, readers in domain_readers.items():
        writers = tuple(domain_writers.get(dom, ()))
        if writers:
            for r in readers:
                read_write_pairs[r] = writers

    unresolved = tuple(
        sorted(ent for ent in consumers if ent not in producers and ent not in known_missing)
    )

    return ToolGraph(
        by_domain={k: tuple(v) for k, v in by_domain.items()},
        id_producers={k: tuple(v) for k, v in producers.items()},
        id_consumers={k: tuple(v) for k, v in consumers.items()},
        read_write_pairs=read_write_pairs,
        unresolved_id_params=unresolved,
        meta_tools=frozenset(meta_tools),
    )


def annotate_tool_parameters(
    spec: ToolSpec,
    graph: ToolGraph,
    *,
    hint_template: str | None = None,
    prompt_catalog: PromptCatalog | None = None,
) -> dict[str, Any]:
    """返回参数描述注入了 ID 获取指引的 `parameters_schema` 深拷贝（不改动原 Spec）。"""
    cat = prompt_catalog or DEFAULT_PROMPT_CATALOG
    tpl = hint_template if hint_template is not None else cat.tool_graph_id_hint_template
    schema: dict[str, Any] = thaw_json_value(spec.parameters_schema)
    props = schema.get("properties")
    if not isinstance(props, dict):
        return schema

    for param_name, prop_def in props.items():
        if not isinstance(prop_def, dict):
            continue
        match = _ID_PARAM_RE.match(str(param_name))
        if not match:
            continue
        entity = match.group("entity")
        prod = graph.producers_of(entity)
        if not prod:
            continue
        hint = tpl.format(producers=", ".join(prod))
        existing_desc = str(prop_def.get("description") or "").strip()
        if hint not in existing_desc:
            prop_def["description"] = f"{existing_desc}{hint}" if existing_desc else hint.strip(" ()")
    return schema


def _tokenize(text: str) -> list[str]:
    lowered = text.lower()
    raw = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", lowered)
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for item in raw:
        _add(item)
        if "_" in item:
            for part in item.split("_"):
                _add(part)
        elif "\u4e00" <= item[0] <= "\u9fff" and len(item) >= 3:
            for idx in range(len(item) - 1):
                _add(item[idx : idx + 2])
    return tokens


def rank_tools(
    query: str,
    tools: Sequence[ToolSpec],
    graph: ToolGraph | None = None,
    *,
    limit: int = 10,
) -> list[ToolSpec]:
    """按查询关键词精确/部分命中与 ToolGraph 邻域传播对候选工具排序。"""
    cap = max(1, int(limit))
    candidates = [t for t in tools if not t.is_meta]
    if not query.strip():
        return candidates[:cap]

    q_lower = query.strip().lower()
    q_tokens = _tokenize(q_lower)
    base_scores: dict[str, float] = {}
    spec_by_name = {t.name: t for t in candidates}

    for spec in candidates:
        score = 0.0
        name_low = spec.name.lower()
        title_low = (spec.display_title or spec.title or "").lower()
        desc_low = spec.description.lower()
        dom_low = (spec.domain or spec.pack or "").lower()

        if q_lower == name_low:
            score += 20.0
        elif q_lower in name_low:
            score += 10.0
        if q_lower in title_low:
            score += 8.0
        if q_lower in desc_low:
            score += 4.0

        for tok in q_tokens:
            if tok in name_low:
                score += 4.0
            if tok in title_low:
                score += 3.0
            if tok in dom_low:
                score += 3.0
            if tok in desc_low:
                score += 1.5
        base_scores[spec.name] = score

    final_scores = dict(base_scores)
    if graph is not None:
        for name, sc in base_scores.items():
            if sc <= 0:
                continue
            neighbors = graph.neighbors(name)
            for wr in neighbors.get("writes", ()):
                if wr in final_scores:
                    final_scores[wr] += sc * 0.25
            spec = spec_by_name[name]
            for ent in extract_consumed_entities(spec):
                for prod in graph.producers_of(ent):
                    if prod in final_scores:
                        final_scores[prod] += sc * 0.35

    ranked = sorted(
        (t for t in candidates if final_scores.get(t.name, 0.0) > 0),
        key=lambda t: (final_scores[t.name], t.name),
        reverse=True,
    )
    return ranked[:cap]
