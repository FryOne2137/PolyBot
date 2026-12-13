from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polybot.config import MCTSConfig, ModelConfig, TrainingConfig
from polybot.models.policy_value_belief import PolicyValueBeliefNet
from polybot.training import routed_self_play_pool as routed
from polybot.training.persistent_reanalysis import ReanalysePosition, reanalysis_fingerprint
from polybot.training.replay_buffer import ReplayBuffer, TrainingExample


def example(actions=1):
    return TrainingExample(
        map_tokens=np.zeros((1, 24), dtype=np.int64),
        global_features=np.zeros(9, dtype=np.float32),
        event_features=np.zeros(12, dtype=np.float32),
        action_categorical=np.zeros((actions, 12), dtype=np.int64),
        action_continuous=np.zeros((actions, 4), dtype=np.float32),
        policy_target=np.full(actions, 1 / actions, dtype=np.float32),
        full_map_target=np.zeros((1, 24), dtype=np.int64),
        hidden_mask=np.ones(1, dtype=bool),
        player_id=0,
    )


def test_policy_targets_require_visits_in_supported_public_actions():
    request = {
        "action_id": np.tile([7, 9, -1], (4, 1)),
        "action_mask": np.tile([1, 1, 0], (4, 1)),
    }
    root = {
        "action_id": np.array([[9, 7, -1], [7, 9, -1], [7, 9, -1], [7, 8, -1]]),
        "action_mask": request["action_mask"],
        "visit_count": np.array([[2, 1, 0], [0, 0, 0], [1, 1, 0], [2, 2, 0]]),
        "policy": np.array([[1, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, 0.5, 0]]),
    }
    targets, valid = routed._population_visit_targets(request, root, np.array([1, 1, 0, 1]))
    np.testing.assert_array_equal(valid, [True, False, False, False])
    np.testing.assert_array_equal(targets[0], [0, 1, 0])
    assert not targets[1:].any()


def test_balanced_replay_leaves_room_for_constraints_and_ordinary_rows():
    groups = {name: [example() for _ in range(count)] for name, count in (
        ("critical_priority", 50), ("reanalysis_priority", 15),
        ("bridge_priority", 12), ("engine_action_constraint_priority", 12),
    )}
    replay = ReplayBuffer(128)
    for flag, cohort in groups.items():
        for row in cohort:
            setattr(row, flag, True)
            if row.reanalysis_priority:
                row.critical_priority = True
        replay.extend(cohort)
    replay.extend([example() for _ in range(20)])

    rows = replay.sample(
        32, np.random.default_rng(42), bridge_fraction=0.25, critical_fraction=1.0,
        reanalysis_fraction=0.50, engine_action_constraint_fraction=0.25, balance_reservations=True,
    )

    assert len({id(row) for row in rows}) == 32
    assert sum(not row.critical_priority for row in rows) >= 8
    for flag in groups:
        assert any(getattr(row, flag) for row in rows)


@pytest.mark.parametrize("failure", ["nonfinite", "invalid_screen", "regression"])
def test_population_rollback_restores_weights_adamw_and_retained_updates(monkeypatch, failure):
    config = ModelConfig(d_model=32, attention_heads=4, transformer_layers=1)
    candidate, opponent, anchor = [PolicyValueBeliefNet(config) for _ in range(3)]
    training = TrainingConfig(device="cpu", batch_size=1)
    attempts = []
    kept = {}
    entropy = []
    scores = iter((0.75, 0.75, None if failure == "invalid_screen" else 0.50))

    def screen(*args, **kwargs):
        torch.manual_seed(991)
        score = next(scores)
        return {"valid": score is not None, "model_a_score": score}

    def optimise(model, optimiser, batch, config):
        attempts.append(optimiser)
        entropy.append(torch.rand(()).item())
        optimiser.zero_grad(set_to_none=True)
        parameter = next(model.parameters())
        parameter.sum().backward()
        optimiser.step()
        if len(attempts) == 2:
            kept["parameter"] = parameter.detach().clone()
            kept["moment"] = optimiser.state[parameter]["exp_avg"].clone()
        return {"loss": float("nan") if len(attempts) == 4 and failure == "nonfinite" else 1.0}

    monkeypatch.setattr(routed, "evaluate_direct_matches", screen)
    monkeypatch.setattr(routed, "train_batch", optimise)
    monkeypatch.setattr(routed, "stack_examples", lambda *args: {})
    run = SimpleNamespace(write_config=lambda **kwargs: None, log=lambda **kwargs: None, finish=lambda summary: "")
    result = routed.train_population_pool(
        training, config, MCTSConfig(), games=0, updates_per_game=0, candidate=candidate,
        opponent_models=[opponent], opponent_weights=[1], anchor_model=anchor,
        replay_examples=[example()], extra_replay_updates=4, optimisation_block_updates=2,
        optimisation_screen_games=4, run=run,
    )

    parameter = next(candidate.parameters())
    state = attempts[0].state[parameter]
    torch.testing.assert_close(parameter, kept["parameter"])
    torch.testing.assert_close(state["exp_avg"], kept["moment"])
    assert state["step"].item() == result["population_pool_updates"] == 2
    assert result["population_pool_optimisation_attempted"] == 4
    assert result["population_pool_optimisation_rollbacks"] == 1
    generator = torch.Generator().manual_seed(training.seed)
    assert entropy == torch.rand(4, generator=generator).tolist()


def test_reanalysis_aligns_routed_visits_with_saved_action_ids(monkeypatch):
    training = TrainingConfig(device="cpu")
    request = {
        "action_id": np.array([[7, 9]], dtype=np.int32),
        "action_mask": np.ones((1, 2), dtype=np.uint8),
        "action_features": np.zeros((1, 2, 17), dtype=np.int32),
        "terminated": np.zeros(1, dtype=np.uint8),
        "to_play": np.zeros(1, dtype=np.int32),
    }
    old = ReanalysePosition(
        example(2), 9, (), 0, legal_action_ids=(9, 7),
        public_fingerprint=reanalysis_fingerprint(request, 0), opponent_fingerprint="frozen",
    )
    old.example.value_target = 0.6
    candidate = torch.nn.Linear(1, 1)
    opponent = torch.nn.Linear(1, 1)

    class Planner:
        def __init__(self, _training, _mcts, models, **kwargs):
            assert models == (candidate, opponent)
            assert kwargs["leaf_value_scale"] == 0.25

        def reset(self, seeds, assignments):
            np.testing.assert_array_equal(assignments, [[0, 1]])
            return request

        def direct_policy_value(self, request, rows):
            return np.array([[0.9, 0.1]]), None

        def search(self, request, active, **kwargs):
            return {**request, "visit_count": np.array([[0, 5]]), "policy": np.array([[0., 1.]])}

    monkeypatch.setattr(routed, "RoutedPoolSearch", Planner)
    rows, failed = routed._reanalyse_critical_positions(
        [old], candidate=candidate, training=training, mcts=MCTSConfig(), device=torch.device("cpu"),
        minimum_score=0.01, visible_action_history=0, opponents={"frozen": opponent}, leaf_value_scale=0.25,
    )

    assert failed == 0
    assert len(rows) == old.refreshes == 1
    np.testing.assert_array_equal(rows[0].policy_target, [1, 0])
    assert rows[0].value_target == 0.6


@pytest.mark.parametrize("transition", ["partial_rung", "promotion"])
def test_mcts_league_revalidates_advanced_weights_before_continuing(tmp_path, monkeypatch, transition):
    import json

    from polybot.infrastructure.model_io import save_model
    from polybot.training import league

    config = ModelConfig(d_model=32, attention_heads=4, transformer_layers=1)
    training = TrainingConfig(device="cpu")
    mcts = MCTSConfig(simulations=8, particles=1)
    champion_path = tmp_path / "teacher.pt"
    apprentice_path = tmp_path / "apprentice.pt"
    checkpoint_dir = tmp_path / "checkpoints"
    model = PolicyValueBeliefNet(config)
    with torch.no_grad():
        next(model.parameters()).zero_()
    save_model(champion_path, model, config)
    save_model(apprentice_path, model, config)
    signature = league._belief_validation_signature(
        training, mcts, visible_action_history=32, belief_retries=1,
        evaluation_seed=league._offset_seed(1000, 17_000_003), evaluation_games=8,
    )
    apprentice_path.with_suffix(".pt.json").write_text(json.dumps({
        "champion_path": str(champion_path.resolve()),
        "champion_fingerprint": league._checkpoint_fingerprint(champion_path),
        "apprentice_fingerprint": league._checkpoint_fingerprint(apprentice_path),
        "held_out_games": 8, "ready": True, "validation_signature": signature,
        "checked_particles": 1000, "rejection_rate": 0.01,
    }))
    raw_result = {
        "games": 2.0, "model_a_wins": 1.0, "model_a_losses": 1.0, "draws": 0.0,
        "model_a_score": 0.5, "worst_score": 0.5, "model_a_city_captures_per_game": 0.4,
        "completion_rate": 1.0, "valid": True, "score_lower_95": 0.4,
    }
    stages = []

    def revision(candidate):
        return round(float(next(candidate.parameters()).detach().view(-1)[0]) * 100)

    def train_pool(_training, _config, planner, **kwargs):
        candidate = kwargs["candidate"]
        if kwargs.get("raw_policy_only"):
            stages.append(("validation", revision(candidate)))
            return {"belief_action_equivalence_checked_particles": 1000,
                "belief_action_equivalence_rejected_particles": 10}
        stages.append(("training", revision(candidate)))
        with torch.no_grad():
            next(candidate.parameters()).add_(0.01)
        return {"population_pool_games": kwargs["games"], "population_pool_updates": 1}

    def search_result(candidate, opponent, config, planner, games, **kwargs):
        generation = revision(candidate)
        if transition == "partial_rung" and planner.simulations == 8 and generation >= 2:
            score = 0.40
        else:
            score = 0.50 if generation == 0 else 0.65
        seeds = kwargs.get("map_seeds")
        if seeds is None:
            seeds = [config.seed + index // 2 for index in range(games)]
        return {**raw_result, "games": games, "model_a_score": score,
            "score_lower_95": 0.55 if score >= 0.65 else 0.4,
            "evaluated_map_seeds": list(seeds)}

    run = SimpleNamespace(directory=tmp_path, write_config=lambda **kwargs: None,
        log=lambda **kwargs: None, finish=lambda summary: tmp_path, set_metric_sink=lambda sink: None)
    run.child = lambda name: run
    monkeypatch.setattr(league, "require_routed_self_play_pool", lambda: None)
    monkeypatch.setattr(league, "evaluate_direct_matches", lambda *args, **kwargs: raw_result)
    monkeypatch.setattr(league, "evaluate_direct_population_matches", lambda *args, **kwargs: raw_result)
    monkeypatch.setattr(league, "evaluate_matches_pool", search_result)
    monkeypatch.setattr(league, "train_population_pool", train_pool)
    result = league.train_promotion_league(
        training, champion_in=champion_path, training_stage="mcts", checkpoint_dir=checkpoint_dir,
        rounds=2, promotion_games=2, promotion_score=0.55, promotion_lower_bound=0.50,
        evaluation_seed=1000, evaluation_seed_stride=1000033, round_seed_stride=10000019,
        checkpoint_prefix="c", mcts=mcts, num_envs=2, steps=0, updates=0, num_threads=1,
        max_pending_leaves=1, visible_action_history=32, belief_retries=1,
        belief_apprentice_path=apprentice_path, database_path=tmp_path / "league.sqlite",
        population_games=4, population_updates_per_game=1, population_mcts_reanalyse_positions=0,
        value_bootstrap_games=0, champion_mode="mcts", mcts_probe_games=0,
        mcts_simulation_ladder=(4, 8) if transition == "partial_rung" else (8,),
        historical_games=2, mcts_gate_games=2, run=run,
    )

    if transition == "partial_rung":
        assert stages[:4] == [("training", 0), ("training", 1), ("validation", 1), ("training", 1)]
        assert result["league_promotions"] == 0
    else:
        assert stages[:3] == [("training", 0), ("validation", 1), ("training", 1)]
        assert result["league_promotions"] >= 1


@pytest.mark.parametrize("mode,expected", [("terminal", (1.0, 1.0, 0.0)), ("td-lambda", (0.7, 0.9, 0.05))])
def test_frozen_collection_has_an_explicit_value_target(monkeypatch, mode, expected):
    config = ModelConfig(d_model=32, attention_heads=4, transformer_layers=1)
    candidate = PolicyValueBeliefNet(config)
    opponent = PolicyValueBeliefNet(config)
    training = TrainingConfig(device="cpu", batch_size=1, td_lambda=0.7, reward_discount=0.9)
    settings = {}
    run = SimpleNamespace(write_config=lambda **kwargs: settings.update(kwargs["stage"]),
        log=lambda **kwargs: None, finish=lambda summary: "")
    monkeypatch.setattr(routed, "train_batch", lambda *args: {"loss": 0.0})
    monkeypatch.setattr(routed, "stack_examples", lambda *args: {})
    result = routed.train_population_pool(
        training, config, MCTSConfig(), games=0, updates_per_game=0, candidate=candidate,
        opponent_models=[opponent], opponent_weights=[1], replay_examples=[example()],
        extra_replay_updates=1, offline_collection=True, value_target_kind=mode, run=run,
    )
    keys = ("value_target_td_lambda", "value_target_reward_discount", "value_target_shaping_weight")
    assert tuple(settings[key] for key in keys) == expected
    assert tuple(result[key] for key in keys) == expected
