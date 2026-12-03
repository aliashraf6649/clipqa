"""Run the vision-only baseline on every eval question, then score it. Run from the repo root.

Each answer is appended to evals/results/baseline-<model>.jsonl as soon as it arrives,
so a rerun asks only the questions still missing (failed ones included) and costs
nothing for the rest.
"""
import json
from collections import Counter
from pathlib import Path

from clipqa.answer_key import ground_truth, is_correct, load_questions, true_answer
from clipqa.baseline import EVERY, ask_baseline
from clipqa.llm import MODEL
from clipqa.video import sample_frames

RESULTS = Path(f"evals/results/baseline-{MODEL}.jsonl")

questions = load_questions(Path("evals/questions.toml"))
done = {}
if RESULTS.exists():
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        done[record["id"]] = record

RESULTS.parent.mkdir(parents=True, exist_ok=True)
frames = {}  # clip -> its sampled frames, read once per clip
with RESULTS.open("a", encoding="utf-8") as out:
    for q in questions:
        if q["id"] in done:
            continue
        if q["clip"] not in frames:
            frames[q["clip"]] = sample_frames(Path("data/clips") / f"{q['clip']}.mp4", EVERY)
        try:
            answer, reply = ask_baseline(q, frames[q["clip"]])
        except Exception as error:  # free-tier hiccups: report, skip, and retry on the next run
            print(f"{q['id']}: failed ({type(error).__name__}), will retry next run")
            continue
        record = {"id": q["id"], **answer, "input_tokens": reply.input_tokens,
                  "output_tokens": reply.output_tokens, "thinking_tokens": reply.thinking_tokens,
                  "seconds": round(reply.seconds, 1)}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
        done[q["id"]] = record
        print(f"{q['id']}: {record['answer']} ({record['seconds']} s)")

right, by_type = 0, Counter()
print(f"\n{'id':8} {'type':8} {'truth':>16} {'baseline':>16}")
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
          f"{sum(r['input_tokens'] for r in records) / len(records):,.0f} input tokens")