"""Export only the policy and the metadata needed by play and benchmark."""

import argparse
from pathlib import Path


def export(src, dst):
    import torch

    from .model import Actor
    from .robot import NECK

    ck = torch.load(src, map_location="cpu", weights_only=True)
    policy = Actor(107, 31, 256, 512, NECK)
    weights = {k[6:]: v for k, v in ck["model"].items() if k.startswith("actor.")}
    policy.load_state_dict(weights, strict=True)
    if len(ck["joints"]) != 31 or not all(torch.isfinite(t).all() for t in weights.values()):
        raise ValueError("Invalid joint count or nonfinite weights")
    payload = dict(
        iteration=int(ck["iteration"]),
        joints=list(ck["joints"]),
        escape_curriculum=bool(ck.get("escape_curriculum", False)),
        model={"actor." + k: v.detach().clone() for k, v in policy.state_dict().items()},
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as f:
        torch.save(payload, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
