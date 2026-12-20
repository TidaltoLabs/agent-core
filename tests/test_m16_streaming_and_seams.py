"""M16 `agent-core` 零内存文件产物契约、任务发射去重与终态覆写接缝单测。"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from tidaltolabs.agent_llm import LlmKitConfig, LlmRouter, ModelSpec, ProviderConfig, RouterOptions, SlotBinding
from tidaltolabs.agent_protocol import InvalidTransitionError

from tidaltolabs.agent_core import (
    AgentContext,
    AgentRuntimeApp,
    ArtifactResult,
    ModeSpec,
    TurnFinalizeOutcome,
    TurnInput,
    TurnSummary,
)


def test_artifact_result_mutual_exclusion_and_empty_bytes(tmp_path: Path) -> None:
    """验证 ArtifactResult 保持前 4 参兼容性、允许 b'' 空字节且强制 content/file_path 互斥。"""
    # 1. 前 4 位置参数兼容
    pos_res = ArtifactResult("a.txt", "text/plain", b"hello", {"rows": 1})
    assert pos_res.content == b"hello"
    assert pos_res.file_path is None
    assert pos_res.is_file_backed is False

    # 2. b"" 属于合法非空字节产物，不可被 falsy 误判
    empty_bytes_res = ArtifactResult(filename="empty.txt", mime_type="text/plain", content=b"")
    assert empty_bytes_res.content == b""
    assert empty_bytes_res.is_file_backed is False

    # 3. file_path 支持 str/Path 自动归一化
    f = tmp_path / "export.xlsx"
    f.write_bytes(b"xlsx")
    file_res = ArtifactResult(
        filename="export.xlsx",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        file_path=str(f),  # type: ignore[arg-type]
        delete_source_after_save=True,
    )
    assert isinstance(file_res.file_path, Path)
    assert file_res.is_file_backed is True
    assert file_res.delete_source_after_save is True

    # 4. 非法组合拦截
    with pytest.raises(ValueError, match="either content or file_path"):
        ArtifactResult(filename="missing.bin", mime_type="application/octet-stream")
    with pytest.raises(ValueError, match="mutually exclusive"):
        ArtifactResult(filename="both.bin", mime_type="application/octet-stream", content=b"1", file_path=f)
    with pytest.raises(ValueError, match="delete_source_after_save"):
        ArtifactResult(
            filename="bad_flag.bin",
            mime_type="application/octet-stream",
            content=b"1",
            delete_source_after_save=True,
        )


async def test_emitted_task_uids_dedupe_and_terminal_phase_override() -> None:
    """验证 emitted_task_uids 对重复 async_task_created 自动去重，及 terminal_phase_override 合法覆写与非法拦截。"""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "初始收口"}}]})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = LlmRouter(
        LlmKitConfig(
            providers={"p": ProviderConfig(id="p", base_url="http://mock.local/v1")},
            models={"p/c": ModelSpec(id="p/c", provider="p", model_name="c", kind="chat", api="openai-completions")},
            slots={"chat.main": SlotBinding(slot="chat.main", kind="chat", primary="p/c")},
        ),
        options=RouterOptions(http_client=http_client),
    )

    class _ParkAndDedupeFinalizer:
        order = 10

        def __init__(self, override_phase: str) -> None:
            self._override_phase = override_phase

        async def finalize_turn(
            self,
            summary: TurnSummary,
            turn: TurnInput,
            mode: ModeSpec,
            ctx: AgentContext,
        ) -> TurnFinalizeOutcome:
            _ = (summary, turn, mode)
            # 先经 ctx.emit_event 实时发射一次 task_1（登记进 ctx.emitted_task_uids）
            await ctx.emit_event(
                "async_task_created",
                {
                    "taskUid": "tsk_dup_1",
                    "taskType": "export",
                    "title": "导出1",
                    "status": "queued",
                    "summaryPayload": {},
                },
            )
            return TurnFinalizeOutcome(
                extra_events=[
                    {
                        "event": "async_task_created",
                        "data": {
                            "taskUid": "tsk_dup_1",
                            "taskType": "export",
                            "title": "导出1重复",
                            "status": "queued",
                            "summaryPayload": {},
                        },
                    },
                    {
                        "event": "async_task_created",
                        "data": {
                            "taskUid": "tsk_new_2",
                            "taskType": "export",
                            "title": "导出2",
                            "status": "queued",
                            "summaryPayload": {},
                        },
                    },
                ],
                terminal_phase_override=self._override_phase,  # type: ignore[arg-type]
            )

    app = AgentRuntimeApp(llm=router)
    app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    app.register_hook(_ParkAndDedupeFinalizer("parked_hitl"))

    frames = [f async for f in app.run_turn(TurnInput(message="跑一轮"), user_id="u1")]
    task_frames = [f for f in frames if f.event == "async_task_created"]
    assert [getattr(f.payload, "task_uid", "") for f in task_frames] == ["tsk_dup_1", "tsk_new_2"]
    done_frames = [f for f in frames if f.event == "done"]
    assert len(done_frames) == 1
    assert getattr(done_frames[0].payload, "telemetry", {}).get("phase") == "parked_hitl"

    # 非法终态覆写（如退回 ingress）必须受 ALLOWED_TRANSITIONS 严格拦截，且先校验不泄露半截终结器事件
    bad_app = AgentRuntimeApp(llm=LlmRouter(router.config, options=RouterOptions(http_client=http_client)))
    bad_app.register_mode(ModeSpec(name="default", system_prompt="sys"))
    bad_app.register_hook(_ParkAndDedupeFinalizer("ingress"))
    leaked_frames: list[object] = []
    with pytest.raises(InvalidTransitionError):
        async for ev in bad_app.run_turn(TurnInput(message="非法覆写"), user_id="u1"):
            leaked_frames.append(ev)
    assert all(getattr(getattr(f, "payload", None), "task_uid", "") != "tsk_new_2" for f in leaked_frames)
    assert all(getattr(f, "event", "") != "content_reset" for f in leaked_frames)

    await bad_app.aclose()
    await app.aclose()
