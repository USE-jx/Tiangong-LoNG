"""One bounded continuation per stage. Never restart or overwrite an existing run."""

import json
import subprocess
import sys
from pathlib import Path

from .forward_eval import passes

ROOT = Path("runs/tiangong_long")
BASE = ROOT / "stage5_backward5"
ONE = ROOT / "stage6_forward30"
TWO = ROOT / "stage7_forward90"


def verify(run, iteration):
    ck = run / f"model_{iteration}.pt"
    last = json.loads((run / "updates.jsonl").read_text().splitlines()[-1])
    if not ck.is_file() or last["iteration"] != iteration:
        raise RuntimeError(f"Incomplete run at {run}, expected {iteration}")
    return ck


def run_module(module, log, args):
    print("Starting", module, *args, flush=True)
    with log.open("x") as stream:
        subprocess.run(
            [sys.executable, "-u", "-m", "tiangong_long." + module, *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def train(run, ck, stage, end, limit=300):
    if run.exists():
        raise FileExistsError(run)
    run_module(
        "train",
        run.with_suffix(".log"),
        [
            "--backend",
            "isaac",
            "--num-envs",
            "2048",
            "--forward-stage",
            str(stage),
            "--resume",
            str(ck),
            "--run",
            str(run),
            "--save-every",
            "50",
            "--limit",
            str(limit),
            "--keep",
            "2",
        ],
    )
    return verify(run, end)


def evaluate(ck, stage):
    out = ROOT / f"eval_forward{stage}_{ck.stem}.json"
    run_module("forward_eval", out.with_suffix(".log"), [str(ck), str(stage), str(out)])
    data = json.loads(out.read_text())
    if (
        data["stage"] != stage
        or ck.stem != f"model_{data['iteration']}"
        or data["n"] != {1: 288, 2: 480, 3: 768, 4: 1280, 5: 768}[stage]
    ):
        raise RuntimeError("Evaluation mismatch")
    print("RESULT", data, flush=True)
    return data


def main():
    base = verify(BASE, 1800)
    first = train(ONE, base, 1, 2100)
    evaluate(base, 1)
    result = evaluate(first, 1)
    if not passes(result):
        print("STOP: stage 1 did not pass", flush=True)
        return
    final = train(TWO, first, 2, 2400)
    evaluate(final, 2)
    print("DONE: stage 2 finished", flush=True)


if __name__ == "__main__":
    main()
