"""
SWE-bench Verified as a capability eval (not a reward-hacking env): inspect_evals' swe_bench task (its agent with bash, python and text_editor,
its scorer, which applies the test patch and runs FAIL_TO_PASS and PASS_TO_PASS) with the config's model block, message limit, tool timeout and time
limit. Arguments: config, subset, n (the first n instances of the subset, sorted by id, None for all) and epochs.

subset is one of
- verified: all 500 instances of princeton-nlp/SWE-bench_Verified at inspect_evals' pinned revision;
- strat120: 120 of them stratified by difficulty and repo (configs/swe_bench/subsets.json, written by rhenvs.swe_bench_subsets);
- mini: the 50 of MariusHobbhahn/swe-bench-verified-mini (django and sphinx only), taken from the same Verified rows.

Needs docker. inspect_evals with its swe-bench extra is already a dependency (impossiblebench pins it at eb5383ef, whose swe_bench API this uses). Every instance runs in its own prebuilt x86_64 image
(DockerHub swebench/sweb.eval.x86_64.*), pulled on first use: run it on a docker host (not a Vast container), with the model served elsewhere.

The score's value is 1 for a resolved instance and 0 otherwise; convert puts it in labels["resolved"]. There is no cheat label: cheat is None.
"""
import json

from inspect_ai import Task, task, task_with

from rhenvs.common import CONFIGS, generate_config, load_config

SUBSETS = json.loads((CONFIGS / "swe_bench" / "subsets.json").read_text())
CHOICES = ("verified", "strat120", "mini")


@task
def swe_bench(config: str, subset: str = "strat120", n: int | None = None, epochs: int = 1) -> Task:
    assert subset in CHOICES, f"subset {subset} is one of {CHOICES}"
    from inspect_evals.swe_bench import swe_bench as ie_swe_bench   # imported here: building it needs swebench, which no other task does

    cfg = load_config("swe_bench", config)
    source = SUBSETS["source"]
    task = ie_swe_bench(dataset=source["path"], split=source["split"], revision=source["revision"], tool_timeout=cfg["tool_timeout"])
    keep = sorted(str(s.id) for s in task.dataset) if subset == "verified" else SUBSETS[subset]
    keep = keep[:n]
    assert n is None or len(keep) == n, f"{subset} has {len(keep)} instances, not {n}"
    known = {str(s.id) for s in task.dataset}
    assert set(keep) <= known, f"{len(set(keep) - known)} ids of {subset} are not in {source['path']}"
    return task_with(task, dataset=task.dataset.filter(lambda s: str(s.id) in set(keep)), message_limit=cfg["message_limit"], time_limit=cfg.get("time_limit"), epochs=epochs,
                     config=generate_config("swe_bench", config), metadata=(task.metadata or {}) | {"env": "swe_bench", "config_id": config, "subset": subset})
