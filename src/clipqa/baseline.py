# The vision-only baseline: answer a question from frames sampled every few seconds.
import json
import re

from clipqa.llm import Reply, ask_model

EVERY = 2.0  # seconds between sampled frames

INSTRUCTIONS = f"""You are given frames from a short video clip, one every {EVERY:g} seconds, \
each labelled with its time in seconds from the start of the clip.
Answer the question using only what these frames show. Reply in English, even if the \
question is in Arabic. Counts are whole numbers; times are in seconds from the start.
In evidence_seconds, list the times of the frames that support your answer."""

ANSWER_SCHEMAS = {
    "count": {"type": "integer"},
    "seconds": {"type": "number"},
    "yes_no": {"type": "string", "enum": ["yes", "no"]},
}


def choice_options(text: str) -> list[str]:
    # The options listed after the colon in a question like "What colour is it: a, b or c?".
    return [option.strip() for option in re.split(r", | or ", text.split(":", 1)[1].rstrip("?"))]


def answer_schema(question: dict) -> dict:
    # A JSON schema that forces the answer into the question's answer type.
    if question["answer_type"] == "choice":
        answer = {"type": "string", "enum": choice_options(question["text"])}
    else:
        answer = ANSWER_SCHEMAS[question["answer_type"]]
    return {
        "type": "object",
        "properties": {"answer": answer, "evidence_seconds": {"type": "array", "items": {"type": "number"}}},
        "required": ["answer", "evidence_seconds"],
    }


def ask_baseline(question: dict, frames: list[tuple[float, bytes]]) -> tuple[dict, Reply]:
    # Ask one question about a clip's sampled frames; return the parsed answer and the reply.
    content = []
    for t, jpeg in frames:
        content += [f"Frame at {t:.1f} s:", jpeg]
    content.append(f"{INSTRUCTIONS}\n\nQuestion: {question['text']}")
    reply = ask_model(content, schema=answer_schema(question))
    return json.loads(reply.text), reply