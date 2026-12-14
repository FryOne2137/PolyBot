"""Use public movement legality to repair a rejected conservative particle."""

from __future__ import annotations

from collections import Counter
from math import isqrt

import numpy as np

from ..models.policy_value_belief import TERRAIN_FEATURE, WATER_TERRAIN


_MOUNTAIN = 3
_WARRIOR = 1
_MAX_REPAIR_TRIALS = 24


def _movement_edits(observed, world, player, diagnostic):
    """Propose single hidden-tile explanations for extra moves by one unit."""
    if diagnostic["reason"] != "legal_action_mismatch" or diagnostic.get("missing_actions"):
        return
    actions = diagnostic.get("extra_actions", ())
    tiles = len(observed)
    width = isqrt(tiles)
    if not actions or width * width != tiles or player not in (0, 1):
        return
    if any(action.get("type_fullname", action.get("type")) != "move" for action in actions):
        return
    sources = {int(action.get("source_index", -1)) for action in actions}
    targets = {int(action.get("target_index", -1)) for action in actions}
    if len(sources) != 1 or any(not 0 <= tile < tiles for tile in sources | targets):
        return

    coordinates = np.stack(np.divmod(np.arange(tiles), width), axis=1)
    source, = sources
    from_source = np.abs(coordinates - coordinates[source]).max(axis=1)
    hidden_empty = (
        (observed[:, 0] == 0) & (world[:, 4] == -1) & (world[:, 6] == -1)
        & (world[:, 7] == 0) & (world[:, 8] == 0) & (world[:, 14] == 0) & (world[:, 18] == 0)
    )
    land = np.isin(world[:, TERRAIN_FEATURE], (2, 4))
    edits = Counter()
    for target in sorted(targets):
        to_target = np.abs(coordinates - coordinates[target]).max(axis=1)
        route = np.flatnonzero((from_source + to_target == from_source[target]) & (from_source > 0) & (to_target > 0))
        if not len(route):
            continue
        # A terrain change can close a hidden segment. An enemy next to
        # a segment can stop the mover there by projecting zone of control.
        for tile in route[hidden_empty[route]]:
            for terrain in (_MOUNTAIN, WATER_TERRAIN):
                if world[tile, TERRAIN_FEATURE] != terrain:
                    edits[int(tile), terrain] += 1
        near_route = (np.abs(coordinates[:, None] - coordinates[route]).max(axis=2) <= 1).any(axis=1)
        for tile in np.flatnonzero(hidden_empty & land & near_route):
            edits[int(tile), None] += 1

    # Test the edits relevant to the most mismatches first. Prefer changing
    # terrain to placing a unit when equally supported by the public packet.
    for tile, terrain in sorted(edits, key=lambda edit: (
        -edits[edit], edit[1] is None, edit[0], edit[1] or 0,
    )):
        token = world[tile].copy()
        if terrain is None:
            token[[2, 3, 4, 5, 21, 22]] = (10, 1 - player, _WARRIOR, 0, 10, -1)
        else:
            token[TERRAIN_FEATURE] = terrain
        yield tile, token


def repair_extra_movement(pool, request, worlds, diagnostics):
    """Replace a particle only when PolyEnv accepts the exact public action list.

    Input worlds are rejected conservative hypotheses. The bounded search
    reads the public observer packet and its own hypothetical maps only.
    Failed trials leave the original particle unchanged.
    """
    repaired = np.zeros(len(worlds), dtype=bool)
    if not diagnostics:
        return repaired, 0
    observed = request["map_tokens"]
    players = request["to_play"]
    state_ids = np.ascontiguousarray(request["state_id"], dtype=np.uint64)
    options = {
        row: _movement_edits(observed[row], worlds[row], int(players[row]), diagnostic)
        for diagnostic in diagnostics
        if 0 <= (row := int(diagnostic["env_id"])) < len(worlds)
    }
    proposal = np.ascontiguousarray(worlds).copy()
    trials = 0
    for _ in range(_MAX_REPAIR_TRIALS):
        candidates = {row: edit for row, edits in options.items() if (edit := next(edits, None)) is not None}
        if not candidates:
            break
        for row, (tile, token) in candidates.items():
            proposal[row, tile] = token
        accepted = np.asarray(pool.belief_acceptance_mask(state_ids, proposal), dtype=bool)
        if accepted.shape != state_ids.shape:
            raise RuntimeError("PolyEnv movement repair did not return one verdict per slot")
        trials += len(candidates)
        for row, (tile, _) in candidates.items():
            if accepted[row]:
                worlds[row, tile] = proposal[row, tile]
                repaired[row] = True
                del options[row]
            else:
                proposal[row, tile] = worlds[row, tile]
    return repaired, trials
