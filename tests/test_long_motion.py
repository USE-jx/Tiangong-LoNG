import torch

from tiangong_long.motion_metrics import MotionMetrics


def test_walk_and_slide(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    m = MotionMetrics(3, "cpu", 0.02)
    s = dict(
        body_pos=torch.zeros(3, 1, 3),
        body_vel=torch.zeros(3, 1, 3),
        goal=torch.tensor([[5.0, 0.0]] * 3),
        foot_pos=torch.zeros(3, 2, 3),
        foot_force=torch.zeros(3, 2, 3),
        yaw=torch.zeros(3),
        gravity=torch.tensor([[0.0, 0.0, -1.0]] * 3),
    )
    info = dict(
        walking=torch.tensor([True, True, False]),
        done=torch.zeros(3, dtype=torch.bool),
        terminated=torch.zeros(3, dtype=torch.bool),
    )
    m.reset(torch.arange(3), s)
    s["body_vel"][:, 0, 0] = torch.tensor([1.0, 0.0, 9.0])
    s["foot_force"][:, :, 2] = 50
    for _ in range(2):
        m.observe(s, info)
    assert m.flush()["gait/step_frequency"] == 0
    for i in range(4):
        j = i % 2
        s["foot_force"][0, j, 2] = 0
        for _ in range(3):
            m.observe(s, info)
        s["foot_force"][0, j, 2] = 50
        s["foot_pos"][0, j, 0] = (i + 1) * 0.375
        s["foot_pos"][1, :, 0] = (i + 1) * 0.375
        s["body_pos"][:, 0, 0] = (i + 1) * 0.3
        for _ in range(2):
            m.observe(s, info)
    for i in range(10):
        info["done"][:] = i == 9
        m.observe(s, info)
    m.reset(torch.tensor([0]), {k: v[:1] for k, v in s.items()})
    stats = m.flush()
    assert stats["motion/forward_walk_1m_rate"] == 0.5
    assert stats["motion/body_forward_velocity"] == 0.5
    assert {
        k: stats[k]
        for k in (
            "motion/goal_velocity",
            "gait/step_frequency",
            "gait/step_length",
            "motion/walk_1m_rate",
        )
    } == {
        "motion/goal_velocity": 0.5,
        "gait/step_frequency": 2.5,
        "gait/step_length": 0.375,
        "motion/walk_1m_rate": 0.5,
    }
    assert not m.reached.any()
    with SummaryWriter(str(tmp_path)) as writer:
        for k, v in stats.items():
            writer.add_scalar(k, v, 1)
    events = EventAccumulator(str(tmp_path)).Reload()
    for k, v in stats.items():
        assert abs(events.Scalars(k)[0].value - v) < 1e-6
