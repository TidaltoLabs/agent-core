"""异步协程实时事件队列桥接工具（供阶段处理器与工具钩子共享）。"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from tidaltolabs.agent_protocol import SseEventFrame

from tidaltolabs.agent_core.context import AgentContext


def make_queue_sink(
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
) -> Callable[[str, dict[str, Any]], Awaitable[None]]:
    """构造绑定独立异步队列的事件推送回调。"""

    async def _sink(ev_name: str, ev_payload: dict[str, Any]) -> None:
        await queue.put((ev_name, ev_payload))

    return _sink


async def iter_coro_with_event_sink(
    coro: Awaitable[Any],
    ctx: AgentContext,
    next_frame: Callable[[str, dict[str, Any]], SseEventFrame],
    result_box: list[Any],
    *,
    step_id: str | None = None,
) -> AsyncIterator[SseEventFrame]:
    """在执行协程期间挂载独立队列 sink 实时产出 SSE 帧，并将返回值写入 result_box。"""
    stage_q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    prev_sink = ctx.event_sink
    prev_step_id = ctx.current_step_id
    ctx.event_sink = make_queue_sink(stage_q)
    if step_id is not None:
        ctx.current_step_id = step_id

    async def _runner() -> Any:
        try:
            return await coro
        finally:
            await stage_q.put(None)

    task = asyncio.create_task(_runner())
    try:
        while True:
            item = await stage_q.get()
            if item is None:
                break
            yield next_frame(item[0], item[1])
        result_box.append(await task)
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        ctx.event_sink = prev_sink
        ctx.current_step_id = prev_step_id
