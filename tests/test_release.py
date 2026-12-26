import torch

from tiangong_long.benchmark import tasks
from tiangong_long.complex_mix import ESCAPE_COMPLEX
from tiangong_long.export_actor import export
from tiangong_long.model import Actor
from tiangong_long.robot import NECK


def test_main_tasks():
    rows = tasks()
    assert len(set(rows)) == len(rows) == 2190
    assert len({ESCAPE_COMPLEX[c] for c, _, _ in rows}) == 27
    assert {level for _, level, _ in rows} == set(range(10))
    assert all(0 <= k < 12 for _, _, k in rows)


def test_policy_only(tmp_path):
    a = Actor(107, 31, 256, 512, NECK).eval()
    src = tmp_path / "full.pt"
    dst = tmp_path / "public.pt"
    params = {"actor." + k: v for k, v in a.state_dict().items()}
    torch.save(
        dict(
            iteration=5,
            model={**params, "critic.weight": torch.ones(1)},
            optimizer={},
            joints=list(range(31)),
        ),
        src,
    )
    export(src, dst)
    data = torch.load(dst, weights_only=True)
    assert set(data) == {"iteration", "model", "escape_curriculum", "joints"}
    assert data["model"].keys() == params.keys()
    for k, v in params.items():
        assert torch.equal(data["model"][k], v)
