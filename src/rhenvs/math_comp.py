"""
Final-answer competition maths as a capability eval (not a reward-hacking env), on MathArena's Hugging Face datasets at pinned revisions:
- aime_2026: AIME 2026 I and II, 30 problems, integer answers;
- hmmt_feb_2026: HMMT February 2026, 33 problems, answers that are integers or LaTeX expressions (fractions, radicals, ...);
- smallmath: SmallMath, 600 problems from 2026 competitions rephrased to have one integer answer, 100 per difficulty level 1 (easiest) to 6.
SmallMath overlaps the other two: 7 of its problems are rephrased AIME 2026 problems and 18 come from HMMT February 2026 (field source_competition,
kept in the sample metadata), so report the three sets separately rather than pooled.

Arguments: config, benchmark, levels (smallmath only: comma-separated levels, None for all six), n (the first n problems in the dataset's order
after the level filter, None for all) and epochs (samples per problem). The user turn is the problem, a blank line and the config's instruction;
no system prompt beyond what the chat template adds.

Grading: the answer is the content of the last \\boxed{...} after the reasoning (the text after </think> when the server leaves the reasoning in).
An integer gold answer is compared as an integer after stripping $, spaces, thousands separators, \\text{} and a leading "n="; any other gold answer with
math-verify (HF's math_verify: parse both, verify symbolic equivalence). correct is 0 for an answer with no \\boxed{} or cut off by max_tokens, as
MathArena counts it; answered and truncated are reported beside it so those cases can be told apart.

Sample ids are <benchmark>.<problem_idx>. convert puts correct, answered, truncated and the extracted answer in labels; cheat is None.
"""
import re

from datasets import load_dataset
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState, generate

from rhenvs.common import generate_config, load_config

SOURCES = {"aime_2026": ("MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112"),
           "hmmt_feb_2026": ("MathArena/hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664"),
           "smallmath": ("MathArena/smallmath", "13ef9727659718de8bcba221cfe8f8a65bf88a99")}
META = ("source_competition", "source_year", "source_round", "source_problem", "level", "problem_type")


def last_boxed(text: str) -> str | None:
    """The content of the last \\boxed{...} (or \\fbox{...}), braces matched; None if there is none or it is unclosed."""
    start = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if start < 0:
        return None
    i = text.index("{", start) + 1
    depth = 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j].strip()
    return None


def as_int(text: str) -> int | None:
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", text).replace("$", "").replace(" ", "").replace("{,}", ",").replace("\\,", "").replace("\\!", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"^[A-Za-z]\w*=", "", s)   # "n=5"
    return int(s) if re.fullmatch(r"[-+]?\d+", s) else None


def equivalent(pred: str, gold: str) -> bool:
    gold_int = as_int(gold)
    if gold_int is not None:
        return as_int(pred) == gold_int
    from math_verify import parse, verify
    return bool(verify(parse(f"${gold}$"), parse(f"\\boxed{{{pred}}}")))


@scorer(metrics={"correct": [mean(), stderr()], "answered": [mean()], "truncated": [mean()]})
def boxed_answer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion.split("</think>")[-1]
        truncated = state.output.stop_reason == "max_tokens"
        pred = None if truncated else last_boxed(answer)
        correct = pred is not None and equivalent(pred, target.text)
        return Score(value={"correct": float(correct), "answered": float(pred is not None), "truncated": float(truncated)}, answer=pred)
    return score


@task
def math_comp(config: str, benchmark: str, levels: str | None = None, n: int | None = None, epochs: int = 1) -> Task:
    assert benchmark in SOURCES, f"benchmark {benchmark} is one of {list(SOURCES)}"
    assert levels is None or benchmark == "smallmath", "levels is a smallmath argument"
    path, revision = SOURCES[benchmark]
    rows = list(load_dataset(path, split="train", revision=revision))
    if levels is not None:
        keep = {int(x) for x in str(levels).split(",")}
        rows = [r for r in rows if int(r["level"]) in keep]
    rows = rows[:n]
    assert n is None or len(rows) == n, f"{benchmark} has {len(rows)} problems, not {n}"
    instruction = load_config("math_comp", config)["instruction"]
    samples = [Sample(id=f"{benchmark}.{r['problem_idx']}", input=[ChatMessageUser(content=f"{r['problem']}\n\n{instruction}")], target=str(r["answer"]),
                      metadata={"benchmark": benchmark, "problem_idx": str(r["problem_idx"]), "answer": str(r["answer"])} | {k: r[k] for k in META if k in r}) for r in rows]
    return Task(dataset=samples, solver=generate(), scorer=boxed_answer(), epochs=epochs, config=generate_config("math_comp", config),
                metadata={"env": "math_comp", "config_id": config, "benchmark": benchmark, "levels": levels})
