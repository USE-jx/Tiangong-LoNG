"""Checked routes only set time limits, never policy inputs."""

import numpy as np
import torch

from .terrain import CLEARANCE, _clear, _pairs, time_budget


def graph(tile):
    # Maze cell centres and inflated wall corners provide connections from
    # positions that are not on the originally sampled route.
    if tile.kind == "maze":
        nodes = np.array([(x, y) for y in (-3, -1, 1, 3) for x in (-3, -1, 1, 3)], float)
    else:
        pts = [tile.route]
        for x, y, box_length, w, a in tile._hazards:
            c, s = np.cos(a), np.sin(a)
            corner = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * (
                np.array([box_length, w]) / 2 + CLEARANCE + 0.09
            )
            pts.append(corner @ np.array([[c, s], [-s, c]]) + [x, y])
        nodes = np.vstack(pts)
    n = len(nodes)
    edges = np.stack((np.repeat(nodes, n, 0), np.tile(nodes, (n, 1))), 1)
    clear = _clear(edges, tile._hazards).reshape(n, n)
    dist = np.where(clear, np.linalg.norm(nodes[:, None] - nodes, axis=2), np.inf)
    nxt = np.tile(np.arange(n), (n, 1))
    for k in range(n):
        via = dist[:, k, None] + dist[None, k, :]
        nxt = np.where(via < dist, nxt[:, k, None], nxt)
        dist = np.minimum(via, dist)
    return nodes, dist, nxt


def rejoin(tile, start, goal):
    if not hasattr(tile, "_budget_graph"):
        tile._budget_graph = graph(tile)
    nodes, dist, nxt = tile._budget_graph

    def links(point, margin):
        edges = np.stack((np.broadcast_to(point, nodes.shape), nodes), 1)
        return np.where(
            _clear(edges, tile._hazards, margin), np.linalg.norm(nodes - point, axis=1), np.inf
        )

    last = links(goal, CLEARANCE)
    # A robot already beside a wall may start inside the inflated margin.
    for margin in (CLEARANCE, 0.18, 0.0):
        if _clear(np.array([[start, goal]]), tile._hazards, margin)[0]:
            return np.array([start, goal])
        costs = links(start, margin)[:, None] + dist + last[None, :]
        i, j = np.unravel_index(costs.argmin(), costs.shape)
        if np.isfinite(costs[i, j]):
            path = [start, nodes[i]]
            while i != j:
                i = nxt[i, j]
                path.append(nodes[i])
            path = np.array(path + [goal])
            return path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]
    return None


def adjust_budget(atlas, tid, slot, xy, yaw, goals, budget, switch):
    mask = atlas.detour[tid]
    rows = (
        torch.cat(
            (tid[:, None], slot[:, None], xy - atlas.offsets[tid, :2], yaw[:, None], goals[:, 2:3]), 1
        )[mask]
        .cpu()
        .numpy()
    )
    values = []
    for t, k, x, y, heading, final in rows:
        tile = atlas.tiles[int(t)]
        path = atlas.routes[int(t)][int(k)].copy()
        start = np.array([x, y, 0.0, heading])
        goal = np.r_[path[-1], 0.0, final]
        path[0] = start[:2]
        if switch or not _clear(_pairs(path[:2]), tile._hazards)[0]:
            path = rejoin(tile, start[:2], goal[:2])
        if path is None:
            if not switch:
                raise RuntimeError("No route from sampled spawn")
            values.append(-1.0)  # reject unreachable replacement and retain original goal
        else:
            values.append(time_budget(start, goal, path, tile.kind))
    budget[mask] = budget.new_tensor(values)
    return budget
