# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible two-pass grouping protocol used by the paper workflow."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence


GROUP_PROMPT = (
    "The image is a document page with detected boxes drawn and NUMBERED in red. "
    "Detectors often OVER-SPLIT one real text block into several boxes, for example "
    "when one paragraph or one column is cut into per-line or per-item pieces.\n\n"
    "Group the numbered boxes so that each group is ONE text block that a human would "
    "annotate together: the same column, contiguous lines or items, and one coherent "
    "block. A box that already represents a complete block stays in a group of one. "
    "Do not merge boxes from different columns or clearly separate blocks.\n\n"
    "Include every numbered box exactly once. On the final line, output all groups as "
    "JSON in exactly this form:\n\nFINAL: [[0,1,2],[3],[4,5]]"
)


def _balanced_json_array(text: str, start: int) -> str | None:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def parse_groups(text: str, box_count: int) -> list[list[int]] | None:
    """Parse and validate the final zero-based JSON grouping."""
    if not text or "FINAL:" not in text or box_count <= 0:
        return None
    tail = text.rsplit("FINAL:", 1)[1]
    start = tail.find("[")
    if start < 0:
        return None
    encoded = _balanced_json_array(tail, start)
    if encoded is None:
        return None
    try:
        value = json.loads(encoded)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, list):
        return None
    groups: list[list[int]] = []
    seen: set[int] = set()
    for group in value:
        if not isinstance(group, list) or not group:
            return None
        normalized: list[int] = []
        for item in group:
            if isinstance(item, bool) or not isinstance(item, int):
                return None
            if item < 0 or item >= box_count or item in seen:
                return None
            seen.add(item)
            normalized.append(item)
        groups.append(normalized)
    if seen != set(range(box_count)):
        return None
    return groups


@dataclass(frozen=True)
class GroupingResponse:
    status: str
    groups: tuple[tuple[int, ...], ...]
    reasoning: str
    final_text: str
    attempts: int
    error: str | None = None
    thinking_message: dict[str, Any] | None = None
    final_message: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def skipped(cls, status: str) -> "GroupingResponse":
        return cls(status, (), "", "", 0)


def _message_dict(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {
        "content": getattr(message, "content", None),
        "reasoning_content": getattr(message, "reasoning_content", None),
    }


def _message_text(message: Any) -> tuple[str, str]:
    content = getattr(message, "content", None) or ""
    reasoning = getattr(message, "reasoning_content", None) or ""
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(reasoning), str(content)


class OpenAIGroupingClient:
    """Call a local or remote OpenAI-compatible multimodal endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 180.0,
        retries: int = 3,
        backoff_seconds: float = 2.0,
        temperature: float = 0.0,
        thinking_max_tokens: int = 1600,
        final_max_tokens: int = 600,
        token_parameter: str = "max_completion_tokens",
        single_pass: bool = False,
        client: Any | None = None,
    ) -> None:
        if token_parameter not in {"max_completion_tokens", "max_tokens"}:
            raise ValueError("token_parameter must be max_completion_tokens or max_tokens")
        if client is None:
            from openai import OpenAI

            api_key = os.environ.get(api_key_env)
            if not api_key and base_url.startswith(("http://127.0.0.1", "http://localhost")):
                api_key = "EMPTY"
            if not api_key:
                raise RuntimeError(f"API key environment variable {api_key_env!r} is not set")
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.client = client
        self.model = model
        self.retries = max(1, retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        self.temperature = temperature
        self.thinking_max_tokens = thinking_max_tokens
        self.final_max_tokens = final_max_tokens
        self.token_parameter = token_parameter
        self.single_pass = single_pass

    def _complete(self, messages: Sequence[dict[str, Any]], max_tokens: int, **kwargs: Any):
        parameters: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "n": 1,
            self.token_parameter: max_tokens,
        }
        parameters.update(kwargs)
        return self.client.chat.completions.create(**parameters)

    def _base_messages(self, image_data_url: str, box_count: int) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": GROUP_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"There are {box_count} numbered boxes (0..{box_count - 1}). Group them.",
                    },
                    {"type": "image_url", "image_url": {"url": image_data_url, "detail": "high"}},
                ],
            },
        ]

    def group(self, image_data_url: str, box_count: int) -> GroupingResponse:
        if box_count < 2:
            return GroupingResponse.skipped("not_needed")
        errors: list[str] = []
        last_response: GroupingResponse | None = None
        for attempt in range(1, self.retries + 1):
            try:
                response = self._group_once(image_data_url, box_count, attempt)
                if response.status == "ok":
                    return response
                last_response = response
                errors.append(response.error or response.status)
            except Exception as error:  # noqa: BLE001 - API surfaces heterogeneous exceptions
                errors.append(f"{type(error).__name__}: {error}")
            if attempt < self.retries:
                time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
        if last_response is not None:
            return GroupingResponse(
                status=last_response.status,
                groups=last_response.groups,
                reasoning=last_response.reasoning,
                final_text=last_response.final_text,
                attempts=self.retries,
                error=" | ".join(errors),
                thinking_message=last_response.thinking_message,
                final_message=last_response.final_message,
            )
        return GroupingResponse(
            status="api_error",
            groups=(),
            reasoning="",
            final_text="",
            attempts=self.retries,
            error=" | ".join(errors),
        )

    def _group_once(self, image_data_url: str, box_count: int, attempt: int) -> GroupingResponse:
        messages = self._base_messages(image_data_url, box_count)
        reasoning = ""
        thinking_message = None
        if not self.single_pass:
            thinking = self._complete(
                messages,
                self.thinking_max_tokens,
                stop=["</think>"],
            )
            message = thinking.choices[0].message
            separate_reasoning, content = _message_text(message)
            reasoning = separate_reasoning or content
            thinking_message = _message_dict(message)
            if "<think>" not in reasoning:
                reasoning = "<think>\n" + reasoning
            if "</think>" not in reasoning:
                reasoning += "\n</think>"

        prefix = "FINAL: [["
        assistant_prefix = (reasoning + "\n" if reasoning else "") + prefix
        prefill_messages = [*messages, {"role": "assistant", "content": assistant_prefix}]
        try:
            completion = self._complete(
                prefill_messages,
                self.final_max_tokens,
                extra_body={"continue_final_message": True, "add_generation_prompt": False},
            )
            final_message = completion.choices[0].message
            _, suffix = _message_text(final_message)
            final_text = prefix + suffix
        except Exception:
            fallback_messages = [
                *messages,
                *([{"role": "assistant", "content": reasoning}] if reasoning else []),
                {"role": "user", "content": "Now output the required FINAL line."},
            ]
            completion = self._complete(fallback_messages, self.final_max_tokens)
            final_message = completion.choices[0].message
            _, final_text = _message_text(final_message)
        groups = parse_groups(final_text, box_count)
        if groups is None:
            return GroupingResponse(
                status="invalid_response",
                groups=(),
                reasoning=reasoning,
                final_text=final_text,
                attempts=attempt,
                error="response does not contain a complete, unique grouping",
                thinking_message=thinking_message,
                final_message=_message_dict(final_message),
            )
        return GroupingResponse(
            status="ok",
            groups=tuple(tuple(group) for group in groups),
            reasoning=reasoning,
            final_text=final_text,
            attempts=attempt,
            thinking_message=thinking_message,
            final_message=_message_dict(final_message),
        )
