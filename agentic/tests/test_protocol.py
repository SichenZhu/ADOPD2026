# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

from adopd_agentic.protocol import OpenAIGroupingClient, parse_groups


def test_parse_groups_requires_complete_unique_zero_based_partition() -> None:
    assert parse_groups("notes\nFINAL: [[0,1],[2]]", 3) == [[0, 1], [2]]
    assert parse_groups("FINAL: [[0,1]]", 3) is None
    assert parse_groups("FINAL: [[0],[0,1],[2]]", 3) is None
    assert parse_groups("FINAL: [[1],[2],[3]]", 3) is None
    assert parse_groups("FINAL: [[0.0],[1],[2]]", 3) is None


class _Message:
    def __init__(self, content: str, reasoning_content: str = "") -> None:
        self.content = content
        self.reasoning_content = reasoning_content

    def model_dump(self, exclude_none: bool = True):
        return {"content": self.content, "reasoning_content": self.reasoning_content}


class _Completions:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = iter(outputs)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=_Message(next(self.outputs)))])


class _Client:
    def __init__(self, outputs: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_Completions(outputs))


def test_two_pass_protocol_preserves_reasoning_and_prefilled_final() -> None:
    fake = _Client(["I will group adjacent lines.", "0,1],[2]]"])
    client = OpenAIGroupingClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        retries=1,
        client=fake,
    )
    response = client.group("data:image/png;base64,AAAA", 3)
    assert response.status == "ok"
    assert response.groups == ((0, 1), (2,))
    assert "I will group adjacent lines" in response.reasoning
    assert response.final_text == "FINAL: [[0,1],[2]]"
    assert fake.chat.completions.calls[1]["extra_body"]["continue_final_message"] is True


def test_invalid_response_is_retried() -> None:
    fake = _Client([
        "first reasoning",
        "0]]",
        "second reasoning",
        "0],[1]]",
    ])
    client = OpenAIGroupingClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        retries=2,
        backoff_seconds=0,
        client=fake,
    )
    response = client.group("data:image/png;base64,AAAA", 2)
    assert response.status == "ok"
    assert response.attempts == 2
    assert response.groups == ((0,), (1,))
