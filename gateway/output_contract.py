# SPDX-License-Identifier: Apache-2.0
"""Normalize the declared backend framing and prompt echo."""
from typing import Literal

from fastapi import HTTPException

from .generation_metadata import GenerationMetadataError

StreamFraming = Literal["delta", "cumulative", "legacy"]


def strip_declared_prompt_echo(text: str, prompt: str) -> str:
    if not text.startswith(prompt):
        raise HTTPException(502, "Backend returned a different prompt echo than declared")
    return text[len(prompt):]


class StreamOutputDecoder:
    def __init__(self, framing: StreamFraming, *, echo_prompt: str = ""):
        self.framing = framing
        self.echo_prompt = echo_prompt
        self.echo_offset = 0
        self.snapshot = ""

    def feed(self, packet: str) -> str:
        if not packet:
            return ""
        if self.framing == "delta":
            delta = packet
        elif packet.startswith(self.snapshot):
            delta = packet[len(self.snapshot):]
            self.snapshot = packet
        elif self.framing == "cumulative":
            raise GenerationMetadataError("Cumulative Triton stream revised previously emitted text")
        else:
            # Older backends may emit snapshots or deltas without declaring one.
            self.snapshot += packet
            delta = packet

        count = min(len(delta), len(self.echo_prompt) - self.echo_offset)
        expected = self.echo_prompt[self.echo_offset:self.echo_offset + count]
        delta = strip_declared_prompt_echo(delta, expected)
        self.echo_offset += count
        return delta

    def finish(self) -> None:
        if self.echo_offset < len(self.echo_prompt):
            raise HTTPException(502, "Backend ended before its declared prompt echo completed")
