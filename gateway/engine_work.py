# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from typing import TypeVar

from .admission import EngineWork
from .multimodal import MediaPayloads


_T = TypeVar("_T")
_current_work: ContextVar[tuple[str, EngineWork] | None] = ContextVar("engine_work", default=None)


def estimate_input_tokens(value: str | Sequence[int]) -> int:
    if isinstance(value, str) and not value.isascii():
        return len(value.encode("utf-8"))
    return len(value)


def encoded_media_bytes(media: MediaPayloads | None, images: Sequence[str] = ()) -> int:
    if media is None:
        return sum(len(image) for image in images)
    return sum(len(item.data) for group in (media.images, media.videos, media.audios, media.pdfs) for item in group)


def estimate_engine_work(
    value: str | Sequence[int], *, output_tokens: int = 0,
    media: MediaPayloads | None = None, images: Sequence[str] = (),
) -> EngineWork:
    return EngineWork(estimate_input_tokens(value) + output_tokens, encoded_media_bytes(media, images))


def effective_engine_work(model: str, fallback: EngineWork) -> EngineWork:
    current = _current_work.get()
    return current[1] if current is not None and current[0] == model else fallback


@contextmanager
def engine_work_scope(model: str, work: EngineWork):
    binding = _current_work.set((model, work))
    try:
        yield
    finally:
        _current_work.reset(binding)


async def stream_with_engine_work(source: AsyncIterator[_T], model: str, work: EngineWork) -> AsyncIterator[_T]:
    async with aclosing(source):
        while True:
            try:
                with engine_work_scope(model, work):
                    event = await anext(source)
            except StopAsyncIteration:
                return
            yield event
