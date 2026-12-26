"""Bounded long-distance continuation, then single-pillar practice if qualified."""

import shutil

from .forward_chain import ROOT, evaluate, passes, run_module, train, verify


def ready(result):
    far = [v["arrival_rate"] for k, v in result["cases"].items() if k.endswith("/8.0")]
    return (
        len(far) == 8
        and passes(result)
        and result["arrival_rate"] >= 0.90
        and min(far) >= 0.50
        and sum(far) / 8 >= 0.85
    )


def main():
    ck = verify(ROOT / "night360_1500", 1500)
    ck = train(ROOT / "long8_1800", ck, 4, 1800)
    if not ready(evaluate(ck, 4)):
        print("STOP: long-distance gate not met", flush=True)
        return
    if shutil.disk_usage(ROOT).free < 512 * 2**20:
        print("STOP: insufficient checkpoint space", flush=True)
        return
    evaluate(ck, 5)
    run = ROOT / "pillar_2100"
    run_module(
        "train",
        run.with_suffix(".log"),
        [
            "--backend",
            "isaac",
            "--num-envs",
            "2048",
            "--families",
            "pillar",
            "--levels",
            "1",
            "--pools",
            "128",
            "--resume",
            str(ck),
            "--run",
            str(run),
            "--save-every",
            "50",
            "--limit",
            "300",
            "--keep",
            "2",
        ],
    )
    ck = verify(run, 2100)
    evaluate(ck, 5)
    evaluate(ck, 4)
    print("DONE: pillar and flat regression tests complete", flush=True)


if __name__ == "__main__":
    main()
