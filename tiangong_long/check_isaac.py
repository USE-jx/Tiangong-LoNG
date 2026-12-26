"""Inspect contacts on a zero-action roll-out before collecting PPO samples."""

from isaaclab.app import AppLauncher


def check():

    from .env import LongEnv

    e = LongEnv(8, "cuda:0", 42, "isaac", families=["flat"], levels=1, randomize=False)
    e.reset()
    sim = e.sim
    r = e.robot
    print("initial xyz", sim.read()["torso"][:2].tolist(), flush=True)
    print(
        "force matrix",
        sim.sensor.data.force_matrix_w.shape if sim.sensor.data.force_matrix_w is not None else None,
        flush=True,
    )
    for i in range(25):
        s = sim.step(r.q0.expand(4, 8, -1), e.gain, e.strength, 1.0, e._loads())
        if i not in [0, 1, 5, 10, 24]:
            continue

        def show(names, v):
            return {name: round(x, 2) for name, x in zip(names, v.tolist()) if x > 0.1}

        print(
            i,
            "contacts",
            show(r.body, sim.f.norm(dim=-1).amax((0, 1))),
            "net",
            show(sim.sensor.body_names, sim.sensor.data.net_forces_w.norm(dim=-1).amax(0)),
            "z",
            s["torso"][:, 2].tolist(),
            "fail",
            s["forbidden"].sum().item(),
            flush=True,
        )
    if not (s["foot_force"].norm(dim=-1).sum(1) > 1).all() or s["forbidden"].any():
        raise RuntimeError("Unexpected standing contacts")


if __name__ == "__main__":
    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        check()
        print("Standing contacts OK", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close(skip_cleanup=True)
