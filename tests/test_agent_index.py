import numpy as np
import pandas as pd
import pytest

from arena_rank.models.agent_index import (
    SignalConfig,
    _table,
    agent_leaderboard,
    combine_scores,
    fit_signal,
    index_scores,
    observation_weights,
    release_observations,
)

PLAIN = SignalConfig("plain", min_observations=1, half_life_days=None, count_cap_percentile=None)
DAYS = pd.date_range("2026-11-01", periods=4)


def _observations(rows, columns=("session_id", "day", "model", "y")):
    return pd.DataFrame(rows, columns=list(columns))


def _factorial(interaction_penalty):
    """Noise-free model x harness sessions over four days, with model B missing on the first day."""
    alpha = {"A": 0.0, "B": 1.0, "C": -2.0}
    beta = {"arena": 0.0, "codex": 0.5}
    # Interactions sum to zero over the models and over the harnesses, as the fitted ones do.
    interaction = {("A", "arena"): 0.3, ("A", "codex"): -0.3, ("B", "arena"): -0.3, ("B", "codex"): 0.3}
    rows = [
        (f"{d}{m}{h}", DAYS[d], m, h, gamma + alpha[m] + beta[h] + interaction.get((m, h), 0.0))
        for d, gamma in enumerate([5.0, 0.0, -3.0, 1.0])
        for m in alpha
        for h in beta
        if not (d == 0 and m == "B")
    ]
    observations = _observations(rows, ("session_id", "day", "model", "harness", "y"))
    return fit_signal(observations, PLAIN, components=("model", "harness"), interaction_penalty=interaction_penalty)


def test_single_day_scores_are_group_mean_gaps_with_cluster_robust_se():
    observations = _observations(
        [
            ("s1", DAYS[0], "A", 1.0),
            ("s1", DAYS[0], "A", 1.0),
            ("s2", DAYS[0], "A", 0.0),
            ("s3", DAYS[0], "B", 1.0),
            ("s4", DAYS[0], "B", 0.0),
            ("s5", DAYS[0], "B", 0.0),
        ]
    )

    table = index_scores(fit_signal(observations, PLAIN)).table

    # Means 2/3 and 1/3, so each model sits 1/6 from their average; sigma^2 = 0.3. A session's
    # influence on (alpha_A - alpha_B) / 2 is its summed deviation from its model's mean, over 3,
    # halved: 2/9, -2/9 for A and 2/9, -1/9, -1/9 for B.
    points = 1000 / np.sqrt(0.3)
    assert table.loc["A", "score"] == pytest.approx(1000 + points / 6)
    assert table.loc["B", "score"] == pytest.approx(1000 - points / 6)
    assert table.loc["A", "se"] == pytest.approx(points * np.sqrt(14) / 18)
    assert table.loc["A", ["n_observations", "n_sessions"]].tolist() == [3, 2]


def test_day_effects_remove_a_shift_shared_by_the_models_sampled_that_day():
    # Y = day effect + model effect, with B never sampled on the bad first day.
    effect = {"A": 0.0, "B": 1.0, "C": 3.0}
    rows = [
        (f"{d}{m}", DAYS[d], m, shift + effect[m])
        for d, shift in enumerate([-10.0, 0.0, 2.0])
        for m in effect
        if not (d == 0 and m == "B")
    ]

    fit = fit_signal(_observations(rows), PLAIN)

    alpha = fit.effects("model")
    assert alpha["B"] - alpha["A"] == pytest.approx(1.0)
    assert alpha["C"] - alpha["A"] == pytest.approx(3.0)
    assert fit.effects("day").diff().dropna().tolist() == pytest.approx([10.0, 2.0])


def test_observation_weights_decay_by_age_and_cap_long_sessions():
    frame = _observations(
        [("s1", DAYS[3], "A", 1.0), ("s2", DAYS[1], "A", 1.0)] + [("s3", DAYS[3], "A", 1.0)] * 4,
    )

    weight = observation_weights(frame, SignalConfig("x", half_life_days=1.0, count_cap_percentile=0.5), now=DAYS[3])

    # Two days old at a one-day half-life; the median session has one observation.
    assert weight.tolist() == pytest.approx([1.0, 0.25, 0.25, 0.25, 0.25, 0.25])


def test_lightly_penalized_interactions_recover_the_factorial_effects():
    fit = _factorial(interaction_penalty=1e-6)

    alpha, beta, interaction = fit.effects("model"), fit.effects("harness"), fit.effects("model", "harness")
    configurations = index_scores(fit).table["score"]
    models = index_scores(fit, "model").table["score"]

    assert alpha["B"] - alpha["A"] == pytest.approx(1.0, abs=1e-5)
    assert beta["codex"] - beta["arena"] == pytest.approx(0.5, abs=1e-5)
    assert interaction["A", "arena"] == pytest.approx(0.3, abs=1e-5)
    assert interaction.groupby(level="model").sum().abs().max() == pytest.approx(0.0, abs=1e-5)
    # A component score is the uniform average of its configurations' scores, up to a level.
    by_model = configurations.groupby(level="model").mean()
    assert (by_model - by_model.mean()).to_dict() == pytest.approx((models - models.mean()).to_dict(), abs=1e-3)
    points = 1000 / fit.sigma
    assert configurations["B", "codex"] - configurations["A", "arena"] == pytest.approx(points * 1.5, abs=1e-2)


def _random_factorial(interaction_sd, seed, models=12, harnesses=8, sessions_per_cell=100):
    """Model x harness sessions with unit noise and interactions drawn from N(0, interaction_sd^2)."""
    rng = np.random.default_rng(seed)
    alpha, beta = rng.normal(0, 1, models), rng.normal(0, 0.5, harnesses)
    interaction = rng.normal(0, interaction_sd, (models, harnesses))
    rows = [
        (f"{m}-{h}-{s}", DAYS[s % 4], f"m{m}", f"h{h}", alpha[m] + beta[h] + interaction[m, h] + rng.normal())
        for m in range(models)
        for h in range(harnesses)
        for s in range(sessions_per_cell)
    ]
    return _observations(rows, ("session_id", "day", "model", "harness", "y"))


def test_reml_chooses_the_noise_to_interaction_variance_ratio():
    # kappa = sigma_eps^2 / tau^2 = 1 / 0.2^2 = 25.
    fit = fit_signal(_random_factorial(0.2, seed=3), PLAIN, components=("model", "harness"))

    assert 12.5 < fit.interaction_penalty[("model", "harness")] < 50


def test_reml_leaves_out_interactions_the_data_do_not_show():
    fit = fit_signal(_random_factorial(0.0, seed=0), PLAIN, components=("model", "harness"))

    # Ten times the kappa of interactions with sd 0.2, and next to no interaction left.
    assert fit.interaction_penalty[("model", "harness")] > 250
    assert fit.effects("model", "harness").abs().max() < 0.05


def test_reml_takes_sessions_as_the_independent_units():
    observations = _random_factorial(0.2, seed=3)

    once = fit_signal(observations, PLAIN, components=("model", "harness"))
    repeated = fit_signal(pd.concat([observations] * 5), PLAIN, components=("model", "harness"))

    # Five copies of each session's observation add no information: kappa grows with the sessions'
    # weight, which leaves the interactions as they were.
    assert repeated.interaction_penalty[("model", "harness")] == pytest.approx(
        5 * once.interaction_penalty[("model", "harness")], rel=1e-3
    )
    assert repeated.effects("model", "harness").to_numpy() == pytest.approx(
        once.effects("model", "harness").to_numpy(), abs=1e-4
    )


def test_heavily_penalized_interactions_shrink_to_zero():
    assert _factorial(interaction_penalty=1e9).effects("model", "harness").abs().max() < 1e-6


def test_unpenalized_interactions_leave_main_effects_undetermined():
    with pytest.raises(ValueError, match="undetermined"):
        _factorial(interaction_penalty=0.0)


def test_models_sharing_no_day_with_the_rest_are_left_out():
    linked = [
        ("s1", DAYS[0], "A", 1.0),
        ("s2", DAYS[0], "B", 0.0),
        ("s3", DAYS[1], "A", 1.0),
        ("s4", DAYS[1], "B", 1.0),
    ]
    # C and D only meet each other, on a day A and B do not have.
    apart = [("s5", DAYS[2], "C", 1.0), ("s6", DAYS[2], "D", 0.0)]

    with pytest.warns(UserWarning, match="left out C, D"):
        fit = fit_signal(_observations(linked + apart), PLAIN)

    assert list(fit.effects("model").index) == ["A", "B"]
    assert set(fit.cells["session_id"]) == {"s1", "s2", "s3", "s4"}


def test_later_computation_keeps_the_mean_score_of_its_anchors():
    rng = np.random.default_rng(0)

    def computation(sessions_per_model, shift):
        return _observations(
            [
                (f"{m}{s}", DAYS[s % 4], m, shift + effect + rng.normal())
                for m, (effect, n) in sessions_per_model.items()
                for s in range(n)
            ]
        )

    first = index_scores(fit_signal(computation({"A": (0.0, 80), "B": (1.0, 80), "C": (2.0, 10)}, 0.0), PLAIN))
    # Every outcome moves up by 5 and a strong new model D arrives.
    second = index_scores(
        fit_signal(computation({"A": (0.0, 80), "B": (1.0, 80), "C": (2.0, 10), "D": (4.0, 90)}, 5.0), PLAIN),
        previous=first,
    )

    # C is below the median session count in both computations and D is new.
    assert second.table["anchor"].to_dict() == {"A": True, "B": True, "C": False, "D": False}
    assert second.table.loc[["A", "B"], "score"].mean() == pytest.approx(first.table.loc[["A", "B"], "score"].mean())
    assert first.table["score"].mean() == pytest.approx(1000.0)


def test_later_computation_keeps_the_first_sigma():
    rng = np.random.default_rng(4)
    signals = [SignalConfig("one", min_observations=1, half_life_days=None, count_cap_percentile=None)]

    def computation(spread):
        rows = [
            (f"{m}{s}", DAYS[s % 4], m, spread * (effect + rng.normal()))
            for m, effect in [("A", 0.0), ("B", 1.0)]
            for s in range(40)
        ]
        return _observations(rows).assign(signal="one")

    first = agent_leaderboard(computation(1.0), signals)
    # Every observation is twice as far from the mean, so a refit sigma would hide the larger gap.
    second = agent_leaderboard(computation(2.0), signals, previous=first)

    assert second.fits["one"].sigma == first.fits["one"].sigma
    gap = lambda board: board.signals["one"].table["score"].agg(lambda s: s["B"] - s["A"])  # noqa: E731
    assert gap(second) == pytest.approx(2 * gap(first), rel=0.25)


def test_index_weighs_signals_and_counts_a_shared_session_once():
    rng = np.random.default_rng(1)
    rows = [
        (f"{m}{s}", DAYS[s % 4], m, effect + rng.normal()) for m, effect in [("A", 0.0), ("B", 1.0)] for s in range(50)
    ]
    one = _observations(rows).assign(signal="one")
    signals = [
        SignalConfig("one", weight=1.0, min_observations=1, half_life_days=None, count_cap_percentile=None),
        SignalConfig("two", weight=3.0, min_observations=1, half_life_days=None, count_cap_percentile=None),
    ]

    # Signal `two` repeats `one` on the same sessions, shifted and doubled.
    board = agent_leaderboard(pd.concat([one, one.assign(signal="two", y=3 + 2 * one["y"])]), signals)

    index, signal = board.index.table, board.signals["one"].table
    assert list(index.index) == ["B", "A"]
    assert index.loc["A", "score"] == pytest.approx(signal.loc["A", "score"])
    # A perfectly correlated second signal adds no information, so the SE does not shrink.
    assert index.loc["A", "se"] == pytest.approx(signal.loc["A", "se"])


def test_index_leaves_out_entries_below_the_coverage():
    rng = np.random.default_rng(2)
    rows = [(f"{m}{s}", DAYS[s % 4], m, rng.normal()) for m in "ABC" for s in range(20)]
    one = index_scores(fit_signal(_observations(rows), PLAIN))
    two = index_scores(fit_signal(_observations([r for r in rows if r[2] != "C"]), PLAIN))

    assert list(combine_scores({"one": one, "two": two}, {"one": 1.0, "two": 3.0}).table.index.sort_values()) == [
        "A",
        "B",
    ]
    assert (
        combine_scores({"one": one, "two": two}, {"one": 1.0, "two": 3.0}, min_coverage=0.2).table.loc["C", "coverage"]
        == 0.25
    )
    assert combine_scores({"one": one}, {"one": 1.0, "two": 3.0}).table.empty


def test_rank_range_counts_only_entries_whose_intervals_clear():
    score = pd.Series({"A": 10.0, "B": 9.0, "C": 5.0, "D": 4.5})
    se = pd.Series({"A": 1.0, "B": 1.0, "C": 0.1, "D": 1.0})

    table = _table(score, se, significance_level=0.05)

    # A and B overlap; C (4.8 to 5.2) is clear of both; D overlaps C only.
    assert table["rank"].tolist() == [1, 2, 3, 4]
    assert table["rank_best"].tolist() == [1, 1, 3, 3]
    assert table["rank_worst"].tolist() == [2, 2, 4, 4]


def test_release_observations_codes_y_as_in_the_paper():
    outcomes = pd.DataFrame(
        {
            "session_id": ["s1", "s1", "s1", "s2", "s2"],
            "signal": ["task_outcome_explicit", "steerability", "read_redundancy", "praise_complaint", "steerability"],
            "label": ["failure", "failure", "failure", "success", "ambiguous"],
            # Releases before schema 0.20.0 score read redundancy, minus the share already in context.
            "score": [np.nan, -3.0, -0.4, np.nan, np.nan],
        }
    )
    sessions = pd.DataFrame(
        {"session_id": ["s1", "s2"], "date": pd.to_datetime(["2026-11-01", "2026-11-05"]), "model": ["A", "B"]}
    )

    observations = release_observations(outcomes, sessions)

    # Read efficiency is the share not already in context, 0.6.
    assert observations["y"].tolist() == pytest.approx([0.0, -3.0, 0.6, 1.0, -1.0])
    assert observations["signal"].tolist()[2] == "read_efficiency"
    # From schema 0.20.0 the release ships read efficiency itself.
    renamed = outcomes.assign(signal=outcomes["signal"].replace({"read_redundancy": "read_efficiency"}))
    efficiency = release_observations(renamed.assign(score=[np.nan, -3.0, 0.6, np.nan, np.nan]), sessions)
    assert efficiency["y"].tolist() == pytest.approx([0.0, -3.0, 0.6, 1.0, -1.0])
    assert efficiency["signal"].tolist() == observations["signal"].tolist()
    # From schema 0.18.0 task completion and praise ship their score, 1 or 0.
    scored = outcomes.assign(score=[0.0, -3.0, -0.4, 1.0, -1.0])
    assert release_observations(scored, sessions)["y"].tolist() == pytest.approx([0.0, -3.0, 0.6, 1.0, -1.0])
    tool = outcomes.assign(
        signal="tool_reliability_execute", label=["failure", "success", "failure", "success", "failure"]
    )
    assert release_observations(tool.assign(score=np.nan), sessions)["y"].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]
    # From schema 0.19.0 tool reliability ships 1/0, as in the paper.
    assert release_observations(tool.assign(score=[0.0, 1.0, 0.0, 1.0, 0.0]), sessions)["y"].tolist() == [
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
    ]
    # The day and the model come from `sessions`.
    assert observations["day"].dt.day.tolist() == [1, 1, 1, 5, 5]
    assert observations["model"].tolist() == ["A", "A", "A", "B", "B"]
    with pytest.raises(ValueError, match="sessions has no 'model' column"):
        release_observations(outcomes, sessions.drop(columns="model"))
    with pytest.raises(ValueError, match="2 outcomes belong to sessions not in"):
        release_observations(outcomes, sessions.iloc[:1])
    with pytest.raises(ValueError, match="no score for label 'not_needed'"):
        release_observations(outcomes.assign(label="not_needed"), sessions)
