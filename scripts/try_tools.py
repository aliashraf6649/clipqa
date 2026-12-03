"""Check tool calling end to end, including a frame sent back as a tool result.

Run from the repo root. Gemini can only answer by calling look_at, then final_answer.
"""
from pathlib import Path

from clipqa.llm import ask_with_tools
from clipqa.video import read_frame

VIDEO = Path("data/clips/MOT17-04.mp4")
TOOLS = [
    {"name": "look_at", "description": "See the video frame at time t (seconds).",
     "parameters": {"type": "object", "properties": {"t": {"type": "number"}}, "required": ["t"]}},
    {"name": "final_answer", "description": "Give the final answer.",
     "parameters": {"type": "object", "required": ["answer"],
                    "properties": {"answer": {"type": "string", "enum": ["black", "silver", "white", "red"]}}}},
]

turn = ask_with_tools(TOOLS, prompt="Look at the frame at 30 seconds. "
                                    "What colour is the parked car: black, silver, white or red?")
for _ in range(4):
    print(f"calls: {turn.calls} ({turn.seconds:.1f} s, {turn.input_tokens} input tokens)")
    if not turn.calls or any(call.name == "final_answer" for call in turn.calls):
        break
    results = [(call, [f"Frame at {call.arguments['t']} s:", read_frame(VIDEO, call.arguments["t"])], False)
               for call in turn.calls]
    turn = ask_with_tools(TOOLS, results=results, conversation_id=turn.conversation_id)