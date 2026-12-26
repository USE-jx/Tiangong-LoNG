"""Keep the original flat columns first so their seed, origin and level still match."""

from .flat_mix import MIX

# Relative counts in a 2048-environment batch. Repeated columns vary map seeds.
GROUPS = (
    (512, MIX),
    (410, ("rough_fine", "rough_coarse") * 2),
    (410, ("pyramid_up", "pyramid_down", "ledge_up", "ledge_down", "open_up", "open_down", "islands")),
    (205, ("boxes", "steps")),
    (102, ("stones", "gaps")),
    (205, ("barrier_u", "barrier_v", "barrier_l", "barrier_staggered")),
    (204, ("maze",) * 4),
)
COMPLEX = MIX + tuple("terrain_" + name for _, group in GROUPS[1:] for name in group)

# Keep column ids and seeds stable, including the old U/V slots and the 23
# terrain columns. The extra flat slots come from clear, posts and walls.
ESCAPE_SLOTS = {2: "barrier_u", 4: "side_exit", 5: "barrier_u", 6: "barrier_v", 10: "barrier_v"}
ESCAPE_MIX = tuple(ESCAPE_SLOTS.get(i, name) for i, name in enumerate(MIX))
ESCAPE_COMPLEX = ESCAPE_MIX + COMPLEX[len(MIX) :]
UV_NAMES = ("barrier_u", "barrier_v")


def assign_columns(n, device, escape=False):
    import torch

    if n % 4:
        raise ValueError("Complex mix requires a multiple of four environments")
    parts = []
    offset = start = cumulative = 0
    for weight, group in GROUPS:
        cumulative += weight
        end = round(n * cumulative / 2048)
        parts.append(offset + torch.arange(end - start, device=device) % len(group))
        offset += len(group)
        start = end
    cols = torch.cat(parts)
    if escape:
        # Only use whole 20-column repeats for the two extra U and V pairs.
        # Keep the last partial repeat's clear/posts/walls tasks in their family.
        flat_n = len(parts[0])
        tail = cols[flat_n - flat_n % len(MIX) : flat_n]
        for col in ESCAPE_SLOTS:
            if ESCAPE_MIX[col] in UV_NAMES:
                tail[tail == col] = ESCAPE_MIX.index(MIX[col])
    return cols


def restore_levels(level, saved, levels):
    if saved["level"].shape != level.shape:
        raise ValueError("Cannot preserve curriculum with a different environment count")
    count = len(level) if saved.get("complex_mix", False) else len(level) // 4
    level[:count].copy_(saved["level"][:count].clamp(0, levels - 1))
    level[count:].zero_()


def reset_new_side_exits(level, mask, saved):
    """Only resume gate difficulty for slots previously assigned to the gate."""
    prev = saved.get("side_exit_mask")
    if prev is not None and prev.shape == mask.shape:
        mask = mask & ~prev
    level[mask] = 0


def reset_new_escape_tasks(level, mask, saved):
    """Migrate once from the old barrier curriculum, including integrated U/V."""
    if not saved.get("escape_curriculum", False):
        level[mask] = 0


# Per map, in ESCAPE_COMPLEX order. Do not change the atlas or its map seeds.
REBALANCED_COUNTS = (
    16,
    16,
    28,
    16,
    26,
    28,
    28,
    26,
    11,
    11,
    28,
    10,
    28,
    28,
    10,
    10,
    28,
    28,
    12,
    32,
    28,
    66,
    28,
    66,
    100,
    120,
    120,
    144,
    80,
    88,
    48,
    48,
    64,
    96,
    80,
    72,
    72,
    24,
    32,
    63,
    63,
    63,
    63,
)


def rebalance_escape(saved, counts=REBALANCED_COUNTS):
    """Map each slot to an original slot. Preserve IDs and stratify per-map levels."""
    import torch

    if not saved.get("escape_curriculum") or not saved.get("complex_mix"):
        raise ValueError("Need an escape complex checkpoint")
    level = saved["level"].cpu()
    if level.shape != (2048,) or not ((level >= 0) & (level < 10)).all():
        raise ValueError("Expected 2048 valid levels")
    old = assign_columns(2048, "cpu", True)
    if "terrain_columns" in saved:
        old = saved["terrain_columns"].cpu()
    source = torch.arange(2048)
    free, extra = [], []
    for col, count in enumerate(counts):
        ids = (old == col).nonzero().flatten()
        ids = ids[level[ids].argsort(stable=True)]
        n = len(ids)
        if not n:
            raise ValueError("Missing map in checkpoint")
        if n == count:
            continue
        k = count if count < n else count - n
        sample = ((2 * torch.arange(k) + 1) * n) // (2 * k)
        if count < n:
            unused = torch.ones(n, dtype=torch.bool)
            unused[sample] = False
            free.append(ids[unused])
        else:
            extra.append(ids[sample])
    if free:
        slots, donors = torch.cat(free), torch.cat(extra)
        order = torch.randperm(len(slots), generator=torch.Generator().manual_seed(42))
        source[slots[order]] = donors
    cols = old[source]
    if cols.bincount().tolist() != list(counts):
        raise ValueError("Invalid allocation")
    if not torch.equal(saved["side_exit_mask"].cpu(), (cols == 4) | (cols == 7)):
        raise ValueError("Unexpected side exit reassignment")
    return cols, source
