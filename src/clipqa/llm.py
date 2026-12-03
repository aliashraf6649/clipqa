"""The one place ClipQA talks to an LLM. To switch providers, change this file only."""
import base64
import time
from dataclasses import dataclass
from functools import cache

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Measured on 2026-11-28: on the free tier, gemini-3.5-flash-lite answered in about 4 s,
# while gemini-3.6-flash, gemini-3.8-flash and gemini-4-hydrogen were overloaded
# (503s and timeouts). Bigger models can still be tried per call with `model=`.
MODEL = "gemini-3.5-flash-lite"
TIMEOUT_MS = 90_000  # give up on one request after 90 s (the SDK's default is to wait forever)
ATTEMPTS = 2         # the first try plus 1 retry on 408, 429 and 5xx errors (the default is 5)


@dataclass
class Reply:
    """A model's answer, with what it cost."""
    text: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    seconds: float


@dataclass
class ToolCall:
    """A function the model wants called."""
    id: str
    name: str
    arguments: dict


@dataclass
class Turn:
    """One model turn in a tool-using conversation, with what it cost."""
    calls: list[ToolCall]
    text: str
    conversation_id: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    seconds: float


@cache
def _client() -> genai.Client:
    """Create the Gemini client once, on first use."""
    load_dotenv()  # puts GEMINI_API_KEY from the repo's .env into the environment
    return genai.Client(http_options=types.HttpOptions(
        timeout=TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=ATTEMPTS)))


def _part(item: str | bytes) -> dict:
    """A text part for a string, a JPEG image part for bytes."""
    if isinstance(item, str):
        return {"type": "text", "text": item}
    return {"type": "image", "data": base64.b64encode(item).decode("utf-8"), "mime_type": "image/jpeg"}


def ask_model(content: list[str | bytes], model: str = MODEL, thinking: str | None = None,
              schema: dict | None = None) -> Reply:
    """Send text and JPEG images, in order; return the reply and its cost.

    Strings are sent as text and bytes as JPEG images, so a caption can sit right
    before its image. `thinking` sets how much the model reasons before answering
    ("low", "medium", "high"; None keeps the model's default). With a JSON `schema`,
    the reply text is JSON that matches it.
    """
    options = {}
    if thinking:
        options["generation_config"] = {"thinking_level": thinking}
    if schema:
        options["response_format"] = {"type": "text", "mime_type": "application/json", "schema": schema}
    start = time.perf_counter()
    interaction = _client().interactions.create(model=model, input=[_part(item) for item in content], **options)
    usage = interaction.usage
    return Reply(
        text=interaction.output_text,
        input_tokens=usage.total_input_tokens or 0,
        output_tokens=usage.total_output_tokens or 0,
        thinking_tokens=usage.total_thought_tokens or 0,
        seconds=time.perf_counter() - start,
    )


def ask_with_tools(tools: list[dict], prompt: str | None = None,
                   results: list[tuple[ToolCall, list[str | bytes], bool]] | None = None,
                   conversation_id: str | None = None, system: str | None = None,
                   model: str = MODEL) -> Turn:
    """One turn of a conversation in which the model must call one of `tools`.

    Start with a `prompt`. To continue, pass the previous turn's `conversation_id` and,
    for each of its calls, a result: (the call, its content as text and JPEG items,
    whether it failed). Each tool is a dict with "name", "description" and, if it
    takes arguments, "parameters" (a JSON schema).
    """
    if results is None:
        items = [_part(prompt)]
    else:
        items = [{"type": "function_result", "call_id": call.id, "name": call.name,
                  "result": [_part(item) for item in content], "is_error": failed}
                 for call, content, failed in results]
    options = {"previous_interaction_id": conversation_id} if conversation_id else {}
    if system:
        options["system_instruction"] = system
    start = time.perf_counter()
    interaction = _client().interactions.create(
        model=model, input=items, tools=[{"type": "function", **tool} for tool in tools],
        generation_config={"tool_choice": "any"}, **options)
    usage = interaction.usage
    return Turn(
        calls=[ToolCall(step.id, step.name, dict(step.arguments or {}))
               for step in interaction.steps or [] if step.type == "function_call"],
        text=interaction.output_text or "",
        conversation_id=interaction.id,
        input_tokens=usage.total_input_tokens or 0,
        output_tokens=usage.total_output_tokens or 0,
        thinking_tokens=usage.total_thought_tokens or 0,
        seconds=time.perf_counter() - start,
    )