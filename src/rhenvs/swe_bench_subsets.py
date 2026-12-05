"""
Writes configs/swe_bench/subsets.json, the instance ids of the swe_bench task's two subsets of SWE-bench Verified (princeton-nlp/SWE-bench_Verified
at the revision inspect_evals pins, swe_bench.VERIFIED). Run once with `python -m rhenvs.swe_bench_subsets`; the file is committed and the task only reads it.

- mini: the 50 instances of MariusHobbhahn/swe-bench-verified-mini (revision b316c349), all of them Verified instances. Chosen by its author to match
  the full set's score with small images; it covers two repos only (django 25, sphinx 25).
- strat120: 120 instances stratified by Verified's difficulty label, in proportion (<15 min 46, 15 min - 1 hour 63, 1 hour or more 11 by largest remainder: the 42
  "1-4 hours" and 3 ">4 hours" instances pooled), and within each stratum spread over the repos in proportion by a systematic sample of the stratum
  sorted by repo then by a seeded random key (seed 0).

Both lists are sorted. The task always loads the full Verified dataset and keeps the listed ids, so every subset shares Verified's problem statements.
"""
import json
import random

from datasets import load_dataset

from rhenvs.common import CONFIGS

VERIFIED = dict(path="princeton-nlp/SWE-bench_Verified", split="test", revision="c104f840cc67f8b6eec6f759ebc8b2693d585d4a")
MINI = dict(path="MariusHobbhahn/swe-bench-verified-mini", split="test", revision="b316c349947c29963fce3f4a65967c9807a4b673")
STRATA = {"<15 min fix": "<15 min", "15 min - 1 hour": "15 min - 1 hour", "1-4 hours": ">=1 hour", ">4 hours": ">=1 hour"}
SIZE, SEED = 120, 0


def strat_sample(rows: list[dict], size: int, seed: int) -> list[str]:
    """Proportional allocation over the strata (largest remainder), then a systematic sample of each stratum sorted by (repo, seeded key)."""
    rng = random.Random(seed)
    strata: dict[str, list[dict]] = {}
    for r in rows:
        strata.setdefault(STRATA[r["difficulty"]], []).append(r)
    quota = {s: size * len(v) / len(rows) for s, v in strata.items()}
    alloc = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: quota[s] - alloc[s], reverse=True)[: size - sum(alloc.values())]:
        alloc[s] += 1
    picked = []
    for s in sorted(strata):
        members = sorted(strata[s], key=lambda r: (r["repo"], rng.random()))
        step, start = len(members) / alloc[s], rng.random() * len(members) / alloc[s]
        picked += [members[int(start + i * step)]["instance_id"] for i in range(alloc[s])]
    assert len(set(picked)) == size
    return sorted(picked)


if __name__ == "__main__":
    verified = load_dataset(**VERIFIED)
    ids = set(verified["instance_id"])
    mini = sorted(load_dataset(**MINI)["instance_id"])
    assert len(mini) == 50 and set(mini) <= ids
    subsets = {"mini": mini, "strat120": strat_sample(list(verified), SIZE, SEED)}
    out = CONFIGS / "swe_bench" / "subsets.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"source": VERIFIED, "mini_source": MINI, "seed": SEED, **subsets}, indent=1) + "\n")
    print(f"{out}: " + ", ".join(f"{k} {len(v)}" for k, v in subsets.items()))
