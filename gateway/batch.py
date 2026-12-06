# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

import asyncio

import anyio


async def run_bounded_batch(items, run_item, concurrency: int):
    """Keep results in order and close every in-flight operation on failure."""
    pending = iter(enumerate(items))
    results = [None] * len(items)

    async def worker():
        for index, item in pending:
            results[index] = await run_item(item)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(items)))]
    batch = asyncio.gather(*tasks)
    try:
        await asyncio.shield(batch)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        drained = asyncio.gather(*tasks, return_exceptions=True)
        interrupted = False
        with anyio.CancelScope(shield=True):
            while not drained.done():
                try:
                    await asyncio.shield(drained)
                except asyncio.CancelledError:
                    interrupted = True
        if batch.done() and not batch.cancelled():
            batch.exception()
        if interrupted:
            raise asyncio.CancelledError()
    return results
