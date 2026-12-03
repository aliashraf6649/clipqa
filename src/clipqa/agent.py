"""The ClipQA agent: an LLM answers a question about a clip by calling tools in a loop."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import polars as pl

from clipqa.answer_key import yolo_tracks
from clipqa.baseline import answer_schema
from clipqa.llm import ToolCall, ask_with_tools
from clipqa.track_tools import count_at, count_crossings, count_objects, drop_short_tracks, first_seen
from clipqa.video import read_frame

MAX_TURNS = 8  # stop a model that never calls final_answer

LABELS = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
LABELS_PARAM = {
    "type": "array",
    "items": {"type": "string", "enum": LABELS},
    "description": 'Object classes to include, e.g. ["person"], or ["car", "bus", "truck"] for any vehicle.',
}

TOOLS = [
    {"name": "clip_info",
     "description": "The clip's length in seconds, its frame size in pixels, and how many tracks of each object class it has."},
    {"name": "count_objects",
     "description": "How many different tracked objects of these classes appear between t_from and t_to "
                    "(seconds; the whole clip if left out).",
     "parameters": {"type": "object", "required": ["labels"],
                    "properties": {"labels": LABELS_PARAM, "t_from": {"type": "number"}, "t_to": {"type": "number"}}}},
    {"name": "count_at",
     "description": "How many tracked objects of these classes are in the frame closest to time t (seconds).",
     "parameters": {"type": "object", "required": ["labels", "t"],
                    "properties": {"labels": LABELS_PARAM, "t": {"type": "number"}}}},
    {"name": "count_crossings",
     "description": "How many tracked objects of these classes cross the vertical line at x "
                    "(pixels from the left edge) in the given direction.",
     "parameters": {"type": "object", "required": ["labels", "x", "direction"],
                    "properties": {"labels": LABELS_PARAM, "x": {"type": "number"},
                                   "direction": {"type": "string", "enum": ["left_to_right", "right_to_left"]}}}},
    {"name": "first_seen",
     "description": "The time (seconds) when an object of these classes is first tracked, or null if never.",
     "parameters": {"type": "object", "required": ["labels"], "properties": {"labels": LABELS_PARAM}}},
    {"name": "look_at",
     "description": "See the actual video frame at time t (seconds). Use it for colours, clothes and what "
                    "something is, and to check the tracking tools' results.",
     "parameters": {"type": "object", "required": ["t"], "properties": {"t": {"type": "number"}}}},
]

INSTRUCTIONS = """You answer questions about a short video clip by calling tools. You cannot see the video except through look_at.
Before you were called, an object detector and tracker (YOLO) found the people, bicycles, cars, motorcycles, buses and trucks in every frame and gave each object a track ID. The counting tools work on those tracks: they are fast but can be wrong, for example by missing small, distant objects or by splitting one object into several tracks. look_at shows you the real frame, so you can check.
Times are in seconds from the start of the clip; positions are in pixels, with x growing to the right.
When you are confident, call final_answer. Write the answer in English, even if the question is in Arabic."""


@dataclass
class Clip:
    """Everything the tools need about one clip."""
    name: str
    video: Path
    tracks: pl.DataFrame
    info: dict


def load_clip(name: str) -> Clip:
    """Load a clip's video path, its YOLO tracks (tracks under 0.5 s dropped) and basic facts."""
    video = Path("data/clips") / f"{name}.mp4"
    tracks = drop_short_tracks(yolo_tracks(name))
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    info = {
        "duration_seconds": round(capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps, 2),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "tracks_per_label": dict(tracks.group_by("label").agg(pl.col("track_id").n_unique()).sort("label").iter_rows()),
    }
    capture.release()
    return Clip(name, video, tracks, info)


def run_tool(clip: Clip, call: ToolCall) -> list[str | bytes]:
    """Run one tool call on a clip; return its result as text and JPEG items."""
    args = call.arguments
    unknown = set(args.get("labels", [])) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown labels {sorted(unknown)}; use only {LABELS}")
    if call.name == "clip_info":
        return [json.dumps(clip.info)]
    if call.name == "count_objects":
        return [str(count_objects(clip.tracks, args["labels"], args.get("t_from", 0.0), args.get("t_to")))]
    if call.name == "count_at":
        return [str(count_at(clip.tracks, args["labels"], args["t"]))]
    if call.name == "count_crossings":
        return [str(count_crossings(clip.tracks, args["labels"], args["x"], args["direction"]))]
    if call.name == "first_seen":
        return [json.dumps(first_seen(clip.tracks, args["labels"]))]
    if call.name == "look_at":
        return [f"Frame at {args['t']:.2f} s:", read_frame(clip.video, args["t"])]
    raise ValueError(f"unknown tool {call.name!r}")


def final_answer_tool(question: dict) -> dict:
    """The tool the model calls to finish, shaped by the question's answer type."""
    return {"name": "final_answer",
            "description": "Give your final answer, with the times (seconds) that support it.",
            "parameters": answer_schema(question)}


@dataclass
class AgentResult:
    """The agent's answer, how it got there, and what it cost."""
    answer: object = None
    evidence_seconds: list = field(default_factory=list)
    trace: list = field(default_factory=list)  # one entry per tool call: tool, arguments, result
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    seconds: float = 0.0


def run_agent(question: dict, clip: Clip, ask=ask_with_tools, max_turns: int = MAX_TURNS) -> AgentResult:
    """Let the model answer one question by calling tools; return its answer and how it got there.

    `ask` is the function that talks to the model. Tests can pass a stand-in.
    """
    tools = TOOLS + [final_answer_tool(question)]
    result = AgentResult()
    turn = ask(tools, prompt=f"Question: {question['text']}", system=INSTRUCTIONS)
    while True:
        result.turns += 1
        result.input_tokens += turn.input_tokens
        result.output_tokens += turn.output_tokens
        result.thinking_tokens += turn.thinking_tokens
        result.seconds += turn.seconds
        tool_results = []
        for call in turn.calls:
            if call.name == "final_answer":
                result.answer = call.arguments.get("answer")
                result.evidence_seconds = call.arguments.get("evidence_seconds", [])
                return result
            try:
                content, failed = run_tool(clip, call), False
            except Exception as error:  # tell the model what went wrong, so it can try again
                content, failed = [f"Error: {error}"], True
            shown = content[0] if len(content) == 1 else f"{content[0]} <image>"
            result.trace.append({"tool": call.name, "arguments": call.arguments, "result": shown})
            tool_results.append((call, content, failed))
        if not tool_results:
            raise RuntimeError("the model called no tool")
        if result.turns == max_turns:
            raise RuntimeError(f"no final answer after {max_turns} turns")
        turn = ask(tools, results=tool_results, conversation_id=turn.conversation_id, system=INSTRUCTIONS)