"""Run the agent on every eval question, then score it. Run from the repo root.

Each answer, with the agent's tool calls, is appended to evals/results/agent-<model>.jsonl
as soon as it arrives, so a rerun asks only the questions still missing (failed ones
included) and costs nothing for the rest.
"""
import json
from collections import Counter
from pathlib import Path

from clipqa.agent import load_clip, run_agent
from clipqa.answer_key import ground_truth, is_correct, load_questions, true_answer
from clipqa.llm import MODEL

RESULTS = Path(f"evals/results/agent-{MODEL}.jsonl")

questions = load_questions(Path("evals/questions.toml"))
done = {}
if RESULTS.exists():
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        done[record["id"]] = record

RESULTS.parent.mkdir(parents=True, exist_ok=True)
clips = {}  # clip name -> loaded clip, loaded once
with RESULTS.open("a", encoding="utf-8") as out:
    for q in questions:
        if q["id"] in done:
            continue
        if q["clip"] not in clips:
            clips[q["clip"]] = load_clip(q["clip"])
        try:
            result = run_agent(q, clips[q["clip"]])
        except Exception as error:  # free-tier hiccups or a stuck agent: report, skip, retry next run
            print(f"{q['id']}: failed ({type(error).__name__}: {str(error)[:80]}), will retry next run")
            continue
        record = {"id": q["id"], "answer": result.answer, "evidence_seconds": result.evidence_seconds,
                  "turns": result.turns, "trace": result.trace, "input_tokens": result.input_tokens,
                  "output_tokens": result.output_tokens, "thinking_tokens": result.thinking_tokens,
                  "seconds": round(result.seconds, 1)}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
        done[q["id"]] = record
        tools = ", ".join(step["tool"] for step in result.trace) or "no tools"
        print(f"{q['id']}: {result.answer} ({result.turns} turns: {tools}; {record['seconds']} s)")

right, by_type = 0, Counter()
print(f"\n{'id':8} {'type':8} {'truth':>16} {'agent':>16}")
for q in questions:
    truth = true_answer(q, ground_truth(q["clip"]))
    record = done.get(q["id"])
    ok = record is not None and is_correct(q, record["answer"], truth)
    right += ok
    by_type[q["answer_type"], ok] += 1
    shown = "(missing)" if record is None else record["answer"]
    print(f"{q['id']:8} {q['answer_type']:8} {truth!s:>16} {shown!s:>16} {'✓' if ok else '✗'}")

print(f"\nCorrect: {right}/{len(questions)} ({len(done)} answered)")
for kind in sorted({kind for kind, _ in by_type}):
    print(f"  {kind:8} {by_type[kind, True]}/{by_type[kind, True] + by_type[kind, False]}")
if done:
    records = list(done.values())
    print(f"Per question: {sum(r['seconds'] for r in records) / len(records):.1f} s, "
          f"{sum(r['turns'] for r in records) / len(records):.1f} turns, "
          f"{sum(r['input_tokens'] for r in records) / len(records):,.0f} input tokens")