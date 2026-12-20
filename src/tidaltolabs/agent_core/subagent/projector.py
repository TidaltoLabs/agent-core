"""子代理 SSE 事件帧投影器（实时跟踪 running 卡片并在超时时自动闭合）。"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any

from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.prompts import DEFAULT_PROMPT_CATALOG, PromptCatalog

SubagentEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]

_PASSTHROUGH_EVENTS = frozenset({
    "chart",
    "custom_artifact",
    "evidence_table",
    "evidence_meta",
    "async_task_created",
})
logger = logging.getLogger(__name__)


class SubagentFrameProjector:
    """将同构 `ReconcileLoopKernel` 产出的标准 SSE 帧实时投影为父流的 `subagent_step` 事件。"""

    def __init__(
        self,
        *,
        subagent_id: str,
        subagent_title: str,
        parent_step_id: str,
        event_callback: SubagentEventCallback | None = None,
        emit_phase_changed: bool = True,
        prompt_catalog: PromptCatalog | None = None,
    ) -> None:
        self._subagent_id = subagent_id
        self._subagent_title = subagent_title
        self._parent_step_id = parent_step_id or "subagent"
        self._event_callback = event_callback
        self._emit_phase_changed = emit_phase_changed
        self._catalog: PromptCatalog = prompt_catalog or DEFAULT_PROMPT_CATALOG
        self._step_counters: dict[int, int] = defaultdict(int)
        self._step_id_map: dict[str, str] = {}
        self._step_tool_name: dict[str, str] = {}
        self._step_title: dict[str, str] = {}
        self._step_index: dict[str, int] = {}
        self._step_phase: dict[str, str] = {}
        self._step_category: dict[str, str] = {}
        #: 尚未收到 step_end 的活跃子步骤：raw_id -> (proj_id, tool_name, started_monotonic)
        self._open_steps: dict[str, tuple[str, str, float]] = {}
        self._content_parts: list[str] = []
        self.steps: int = 0
        self.llm_calls: int = 0
        self.finish_reason: str = "stop"
        self.usage: dict[str, int] = {
            "promptTokens": 0,
            "completionTokens": 0,
            "totalTokens": 0,
            "cachedTokens": 0,
            "reasoningTokens": 0,
        }
        self.observations: list[str] = []
        self.failed: bool = False
        self.error_code: str | None = None
        self.error_message: str | None = None

    async def close_open_steps(
        self,
        *,
        status: str = "error",
        summary: str = "",
        error_code: str = "SUBAGENT_TIMEOUT",
    ) -> None:
        """超时或异常中止时，向父流补发全部未闭合 running `subagent_step` 的终态帧。"""
        if not self._open_steps:
            return
        pending = list(self._open_steps.items())
        self._open_steps.clear()
        if self._event_callback is None:
            return
        norm_status = status if status in {"running", "ok", "error", "cached", "blocked", "warn"} else "error"
        now = time.monotonic()
        for raw_id, (proj_id, tool_name, started_at) in pending:
            end_ev: dict[str, Any] = {
                "parentStepId": self._parent_step_id,
                "subagentId": self._subagent_id,
                "subagentTitle": self._subagent_title,
                "stepId": proj_id,
                "status": norm_status,
                "title": self._step_title.get(raw_id) or self._catalog.subagent_step_end_title(tool_name),
                "summary": summary[:120],
                "toolName": tool_name,
                "latencyMs": int((now - started_at) * 1000),
                "ok": norm_status == "ok",
                "errorCode": error_code,
            }
            if raw_id in self._step_index:
                end_ev["stepIndex"] = self._step_index[raw_id]
            if raw_id in self._step_phase:
                end_ev["phase"] = self._step_phase[raw_id]
            if raw_id in self._step_category:
                end_ev["category"] = self._step_category[raw_id]
            try:
                await self._event_callback("subagent_step", end_ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "[agent-core] Failed to emit closing subagent_step for %s (isolated)",
                    proj_id,
                    exc_info=True,
                )

    async def handle_frame(self, frame: SseEventFrame) -> None:
        """消费单帧 SSE 事件并按需投影至父代理事件通道。"""
        ev = frame.event
        data = frame.payload.model_dump(by_alias=True, exclude_none=True)

        if ev == "content_delta":
            delta = str(data.get("delta") or "")
            if delta:
                self._content_parts.append(delta)
            return

        if ev == "content_reset":
            self._content_parts.clear()
            return

        if ev == "step_start":
            raw_step_idx = data.get("stepIndex")
            # 过滤 bool 与负数，避免 int(True)/int(-1) 污染步骤序号
            if isinstance(raw_step_idx, bool) or raw_step_idx is None:
                step_idx = max(1, self.steps)
            elif isinstance(raw_step_idx, int) and raw_step_idx >= 0:
                step_idx = raw_step_idx
            else:
                try:
                    parsed = int(raw_step_idx)
                    step_idx = parsed if parsed >= 0 else max(1, self.steps)
                except (TypeError, ValueError):
                    step_idx = max(1, self.steps)
            raw_id = str(data.get("stepId") or f"step_{step_idx}")
            self.steps = max(self.steps, step_idx)
            self._step_counters[max(1, step_idx)] += 1
            ordinal = self._step_counters[max(1, step_idx)]
            proj_id = f"{self._subagent_id}_s{max(1, step_idx)}_{ordinal}"
            self._step_id_map[raw_id] = proj_id
            tool_name = str(data.get("toolName") or "")
            title = str(data.get("title") or self._catalog.subagent_step_start_title(tool_name))
            self._step_tool_name[raw_id] = tool_name
            self._step_title[raw_id] = title
            self._step_index[raw_id] = step_idx
            phase_val = str(data.get("phase") or "")
            if phase_val:
                self._step_phase[raw_id] = phase_val
            cat_val = str(data.get("category") or "")
            if cat_val:
                self._step_category[raw_id] = cat_val
            self._open_steps[raw_id] = (proj_id, tool_name, time.monotonic())

            if self._event_callback is not None:
                start_ev: dict[str, Any] = {
                    "parentStepId": self._parent_step_id,
                    "subagentId": self._subagent_id,
                    "subagentTitle": self._subagent_title,
                    "stepId": proj_id,
                    "status": "running",
                    "title": title,
                    "toolName": tool_name,
                    "stepIndex": step_idx,
                }
                if phase_val:
                    start_ev["phase"] = phase_val
                if cat_val:
                    start_ev["category"] = cat_val
                if data.get("argsSummary") is not None:
                    start_ev["argsSummary"] = data["argsSummary"]
                await self._event_callback("subagent_step", start_ev)
            return

        if ev == "step_end":
            raw_id = str(data.get("stepId") or "")
            self._open_steps.pop(raw_id, None)
            proj_id = self._step_id_map.get(raw_id, raw_id)
            tool_name = self._step_tool_name.get(raw_id, "")
            status = str(data.get("status") or ("ok" if data.get("ok") else "error"))
            norm_status = status if status in {"running", "ok", "error", "cached", "blocked", "warn"} else "error"
            if self._event_callback is not None:
                end_ev: dict[str, Any] = {
                    "parentStepId": self._parent_step_id,
                    "subagentId": self._subagent_id,
                    "subagentTitle": self._subagent_title,
                    "stepId": proj_id,
                    "status": norm_status,
                    "title": self._step_title.get(raw_id) or self._catalog.subagent_step_end_title(tool_name),
                    "summary": str(data.get("summary") or "")[:120],
                    "toolName": tool_name,
                    "latencyMs": int(data.get("latencyMs") or 0),
                    "ok": bool(data.get("ok", norm_status == "ok")),
                }
                if raw_id in self._step_index:
                    end_ev["stepIndex"] = self._step_index[raw_id]
                if raw_id in self._step_phase:
                    end_ev["phase"] = self._step_phase[raw_id]
                if raw_id in self._step_category:
                    end_ev["category"] = self._step_category[raw_id]
                if isinstance(data.get("resultSummary"), dict):
                    end_ev["resultSummary"] = dict(data["resultSummary"])
                if data.get("errorCode"):
                    end_ev["errorCode"] = data["errorCode"]
                await self._event_callback("subagent_step", end_ev)
            return

        if ev in _PASSTHROUGH_EVENTS and self._event_callback is not None:
            proj_ev = dict(data)
            proj_ev.pop("seq", None)
            await self._event_callback(ev, proj_ev)
            return

        if ev == "phase_changed":
            if self._emit_phase_changed and self._event_callback is not None:
                proj_phase = dict(data)
                proj_phase.pop("seq", None)
                proj_phase["isSubagent"] = True
                proj_phase["subagentId"] = self._subagent_id
                await self._event_callback("phase_changed", proj_phase)
            return

        if ev == "error":
            self.failed = True
            self.finish_reason = "error"
            self.error_code = str(data.get("errorCode") or "SUBAGENT_ERROR")
            self.error_message = str(data.get("message") or self._catalog.subagent_error_fallback)
            await self.close_open_steps(
                status="error",
                summary=self.error_message,
                error_code=self.error_code,
            )
            return

        if ev == "done":
            self.finish_reason = str(data.get("finishReason") or "stop")
            self.steps = int(data.get("totalSteps") or self.steps)
            raw_usage = data.get("usage") or {}
            self.usage = {
                "promptTokens": int(raw_usage.get("promptTokens") or 0),
                "completionTokens": int(raw_usage.get("completionTokens") or 0),
                "totalTokens": int(raw_usage.get("totalTokens") or 0),
                "cachedTokens": int(raw_usage.get("cachedTokens") or 0),
                "reasoningTokens": int(raw_usage.get("reasoningTokens") or 0),
            }
            telem = data.get("telemetry") or {}
            if isinstance(telem.get("llmCalls"), int):
                self.llm_calls = int(telem["llmCalls"])
            obs = telem.get("subagentObservations")
            if isinstance(obs, list):
                self.observations = [str(x) for x in obs]

    @property
    def final_text(self) -> str:
        return "".join(self._content_parts).strip()
