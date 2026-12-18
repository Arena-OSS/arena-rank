"""Agent Arena Index: scores for the components of an agent, from randomized sessions.

An agent is a configuration of K components (orchestrator model, harness, ...) with one choice per
component, drawn at random for every session. A signal turns a session into observations Y: a task
the user confirmed or rejected, a tool operation that failed or did not. For each signal, the
observations are modeled by a factorial regression,

    Y_i = gamma_{t_i} + f(C_i) + eps_i,
    f(C) = sum_{a in C} alpha_a + sum_{{a, b} in C} lambda_ab,

where t_i is the day session i started and C_i its configuration. The day effects gamma absorb
shifts that hit every configuration sampled on a day, alpha_a is the main effect of choice a, and
lambda_ab the interaction of two choices of different components. The fit is penalized least
squares: main effects are free and the interactions of components k and l carry an L2 penalty
kappa_kl,

    minimize  sum_i w_i (Y_i - gamma_{t_i} - f(C_i))^2 + sum_{k<l} kappa_kl sum_{a, b} lambda_ab^2.

The observation weight w_i is 1 in the plain fit. In practice it is a time decay, 2^(-age / half
life), times a factor that scales a session with more observations than a percentile of sessions
down to that count (`SignalConfig`).

kappa_kl is chosen per signal by restricted maximum likelihood (`reml_penalties`): the L2 penalty
is the posterior mode under a Gaussian prior lambda_ab ~ N(0, tau_kl^2), with kappa_kl =
sigma_eps^2 / tau_kl^2, and REML picks the tau_kl that best explains the data. Its likelihood takes
sessions, not observations, as the independent units, as the standard errors do.

The fit leaves K levels undetermined, one per component's main effects; `fit_signal` pins them at
sum_a alpha_a = 0 within each component. The interactions then sum to zero over each of their
arguments without a constraint, because only they are penalized. Scores are reported on the index
scale, where one point is 1/1000 of sigma, the standard deviation of the signal's observations in
the first computation, held fixed in later ones:

    component score      tau(a) = 1000 / sigma * (alpha_a - mean_{anchors} alpha) + level
    configuration score  the same with f(C) in place of alpha_a, anchored over configurations

On the first computation every entry is an anchor and the level is 1000, so the mean score is 1000.
On later ones the anchors are the entries scored in both the current and the previous computation
with at least the median number of sessions in each, and the level is their mean previous score:
the anchor set keeps its mean score from one computation to the next. With sigma fixed, this is the
offset Delta_k = Delta^0_k + mean_{anchors} (alpha^0_a - alpha_a) of the paper.

Standard errors are cluster-robust with sessions as clusters (the sandwich A^-1 B A^-1 of the
penalized normal equations), computed for the anchored contrast, with the previous computation
taken as fixed. An index (`combine_scores`) is the weighted average of signal scores; its standard
error sums each session's influence across signals first, so signals measured on the same sessions
are not treated as independent.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import jit
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

INDEX_SCALE = 1000.0
INDEX_MEAN = 1000.0
REML: Literal["reml"] = "reml"
"""`interaction_penalty` value that chooses each kappa by restricted maximum likelihood."""
REML_PENALTY_BOUNDS = (1e-3, 1e8)
"""The range REML searches for kappa; the top end leaves the interactions at about zero."""

InteractionPenalty = float | Mapping[tuple[str, str], float] | Literal["reml"]


@dataclass(frozen=True)
class SignalConfig:
    """How one signal's observations are weighted and what the signal weighs in the index.

    Attributes:
        name: signal name, matched against the `signal` column.
        weight: weight in the Agent Arena Index.
        min_observations: choices with fewer observations are left out of the fit.
        half_life_days: half-life of the time decay; None gives every day the same weight.
        count_cap_percentile: percentile of per-session observation counts above which a session's
            observations are scaled down to that count; None disables the cap.
    """

    name: str
    weight: float = 1.0
    min_observations: int = 30
    half_life_days: float | None = 21.0
    count_cap_percentile: float | None = 0.95


AGENT_SIGNALS: tuple[SignalConfig, ...] = (
    SignalConfig("task_outcome_explicit"),
    SignalConfig("praise_complaint"),
    SignalConfig("steerability", min_observations=200),
    SignalConfig("tool_reliability_write_manage", weight=0.170),
    SignalConfig("tool_reliability_execute", weight=0.060),
    SignalConfig("tool_reliability_build_test", weight=0.100),
    SignalConfig("tool_reliability_process_control", weight=0.035),
    SignalConfig("tool_reliability_web_retrieval", weight=0.075),
    SignalConfig("read_efficiency", weight=0.060),
)
"""The nine capability signals of the Agent Arena Index; the six tool-use signals weigh 0.5 together."""

COMPONENT_INDEXES: dict[str, tuple[str, ...]] = {
    "task_outcome": ("task_outcome_explicit", "praise_complaint"),
    "steering": ("steerability",),
    "tool_use": tuple(s.name for s in AGENT_SIGNALS if s.name.startswith(("tool_reliability_", "read_"))),
}
"""The indexes that group the signals; each uses its signals' weights from `AGENT_SIGNALS`."""

RELEASE_LABEL_SCORES: dict[str, dict[str, float]] = {
    "task_outcome_explicit": {"success": 1.0, "failure": 0.0},
    "praise_complaint": {"success": 1.0, "failure": 0.0},
    "steerability": {"not_needed": 0.0, "success": -1.0, "ambiguous": -1.0, "failure": -3.0},
    **{s.name: {"success": 1.0, "failure": 0.0} for s in AGENT_SIGNALS if s.name.startswith("tool_reliability_")},
}
"""Y of an open data release label, coded as in the paper, for rows that ship no `score`.

From schema 0.18.0 every release row has a score; earlier releases leave it out for task completion
and praise.
"""

RELEASE_SIGNAL_NAMES: dict[str, str] = {"read_redundancy": "read_efficiency"}
"""Paper name of a signal an older release names differently.

Releases before schema 0.20.0 publish read efficiency as `read_redundancy`.
"""

RELEASE_SCORE_SHIFTS: dict[str, float] = {"read_redundancy": 1.0}
"""Added to a release `score`, by the release's signal name, to code Y as in the paper.

From schema 0.20.0 every release score is coded as in the paper. Earlier releases score read
efficiency as `read_redundancy`, minus the share of the read bytes already in context, so Y = 1 +
score; before 0.19.0 they also code tool reliability -1/0 rather than 1/0. A constant shift moves no
score: the anchored contrasts and sigma do not depend on it.
"""


@jit
def fit_penalized_least_squares(
    index: jnp.ndarray,
    weight: jnp.ndarray,
    weighted_y: jnp.ndarray,
    penalty: jnp.ndarray,
    pins: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Solves the penalized normal equations from per-cell sums.

    A cell is a group of observations that share a design row: the rows of one session, day and
    configuration. Its design row has a 1 at each parameter in `index` and 0 elsewhere.

    Args:
        index: [cells, J] positions in theta of each cell's day effect, main effects and interactions.
        weight: [cells] sum of the cell's observation weights.
        weighted_y: [cells] sum of weight * Y over the cell.
        penalty: [P] L2 penalty of each parameter: kappa on interactions, 0 elsewhere.
        pins: [P, K] one column per component, 1 on that component's main effects. Adding
            `pins @ pins.T` to the normal equations picks the solution whose main effects sum to
            zero within each component, and changes no contrast the data identify.

    Returns:
        theta [P]; the inverse [P, P] of the pinned, penalized normal matrix; each cell's residual
        sum [cells], weighted_y - weight * fitted; and the eigenvalues [P] of that matrix, which
        show whether the data identify more than the K pinned levels.
    """
    n_params = penalty.shape[0]
    gram = jnp.zeros((n_params, n_params)).at[index[:, :, None], index[:, None, :]].add(weight[:, None, None])
    moment = jnp.zeros(n_params).at[index].add(weighted_y[:, None])
    eigenvalues, eigenvectors = jnp.linalg.eigh(gram + jnp.diag(penalty) + pins @ pins.T)
    inverse = (eigenvectors / eigenvalues) @ eigenvectors.T
    theta = inverse @ moment
    residual = weighted_y - weight * theta[index].sum(axis=1)
    return theta, inverse, residual, eigenvalues


@partial(jit, static_argnames="n_params")
def _normal_equations(
    index: jnp.ndarray, weight: jnp.ndarray, weighted_y: jnp.ndarray, n_params: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns the unpenalized normal matrix [P, P] and moment vector [P] from per-cell sums."""
    gram = jnp.zeros((n_params, n_params)).at[index[:, :, None], index[:, None, :]].add(weight[:, None, None])
    moment = jnp.zeros(n_params).at[index].add(weighted_y[:, None])
    return gram, moment


def reml_penalties(
    index: np.ndarray,
    weight: np.ndarray,
    weighted_y: np.ndarray,
    weighted_y_squared: float,
    n_cells: int,
    pair_slices: Sequence[slice],
    pins: np.ndarray,
) -> np.ndarray:
    """Chooses one interaction penalty per pair of components by restricted maximum likelihood.

    The units of the likelihood are the cells, each the observations of one session, not the
    observations: those of a session are correlated, and a likelihood that took them as
    independent would count the correlation as precision and shrink the interactions too little.
    The penalized fit is the mixed model y = X beta + Z lambda + eps on the cells' weighted means
    y, with the day effects and main effects fixed (X), the interactions random (Z), lambda ~
    N(0, tau^2) per pair and eps ~ N(0, s^2 / w) for a cell of weight w. With kappa = s^2 / tau^2
    and C the penalized normal matrix, profiling s^2 out of the restricted likelihood leaves

        -2 log L_R = (n - p) log(Q / (n - p)) + log det C - sum_pairs q_pair log kappa_pair + const,

    where Q = y'Wy - theta' X'Wy is the penalized residual sum of squares, n the number of cells, p
    the rank of X and q_pair the pair's number of interactions. The pins add a constant to log det
    C, so the criterion is minimized over log kappa within `REML_PENALTY_BOUNDS`.

    Args:
        index, weight, weighted_y, pins: as in `fit_penalized_least_squares`.
        weighted_y_squared: sum over the cells of weight * (weighted mean of Y)^2, which is
            weighted_y^2 / weight.
        n_cells: the number of cells.
        pair_slices: each pair's interactions' positions in theta.

    Returns:
        kappa for each pair, in the order of `pair_slices`.
    """
    n_params = pins.shape[0]
    gram, moment = _normal_equations(jnp.asarray(index), jnp.asarray(weight), jnp.asarray(weighted_y), n_params)
    gram = np.asarray(gram) + pins @ pins.T
    moment = np.asarray(moment)
    random = np.zeros(n_params, dtype=bool)
    for block in pair_slices:
        random[block] = True
    dof = n_cells - (int((~random).sum()) - pins.shape[1])
    if dof <= 0:
        raise ValueError("too few sessions to choose the interaction penalty")
    sizes = np.array([block.stop - block.start for block in pair_slices], dtype=np.float64)

    def criterion(log_kappa: np.ndarray) -> float:
        penalty = np.zeros(n_params)
        for block, value in zip(pair_slices, np.atleast_1d(log_kappa), strict=True):
            penalty[block] = np.exp(value)
        matrix = gram + np.diag(penalty)
        quadratic = weighted_y_squared - np.linalg.solve(matrix, moment) @ moment
        return float(dof * np.log(quadratic / dof) + np.linalg.slogdet(matrix)[1] - sizes @ np.atleast_1d(log_kappa))

    bounds = np.log(REML_PENALTY_BOUNDS)
    if len(pair_slices) == 1:
        return np.exp([minimize_scalar(criterion, bounds=tuple(bounds), method="bounded").x])
    start = np.full(len(pair_slices), np.log(100.0))
    return np.exp(minimize(criterion, start, method="L-BFGS-B", bounds=[tuple(bounds)] * len(pair_slices)).x)


@partial(jit, static_argnames="n_sessions")
def session_influence(
    index: jnp.ndarray,
    session: jnp.ndarray,
    residual: jnp.ndarray,
    loadings: jnp.ndarray,
    n_sessions: int,
) -> jnp.ndarray:
    """Returns each session's influence on a set of contrasts of theta, [n_sessions, M].

    For contrasts `c.T @ theta` with loadings `inverse @ c` [P, M], session s contributes
    `loadings.T @ g_s`, where g_s sums residual * design row over the session's cells. The squared
    column norms are the cluster-robust variances of the contrasts.
    """
    influence = jnp.zeros((n_sessions, loadings.shape[1]))
    for column in index.T:
        influence = influence.at[session].add(residual[:, None] * loadings[column])
    return influence


@dataclass(frozen=True)
class SignalFit:
    """The factorial regression fitted to one signal.

    Attributes:
        signal: signal name.
        components: the components of a configuration, e.g. `("model", "harness")`.
        sigma: standard deviation of the signal's observations.
        cells: one row per session, day and configuration: `session_id`, `day`, one column per
            component, `n` (observations), `weight`, `weighted_y` and `residual`.
        levels: the parameter blocks in the order they sit in theta, each with its labels:
            `("day",)`, then `(component,)` per component, then `(component, component)` per pair.
        slices: each block's positions in theta.
        index: [cells, J] position in theta of each cell's parameter in each block.
        theta: [P] estimates, with each component's main effects summing to zero.
        inverse: [P, P] inverse of the pinned, penalized normal matrix.
        interaction_penalty: kappa of each pair of components, as given or chosen by REML.
    """

    signal: str
    components: tuple[str, ...]
    sigma: float
    cells: pd.DataFrame
    levels: dict[tuple[str, ...], pd.Index]
    slices: dict[tuple[str, ...], slice]
    index: np.ndarray
    theta: np.ndarray
    inverse: np.ndarray
    interaction_penalty: dict[tuple[str, str], float]

    def effects(self, *block: str) -> pd.Series:
        """Returns one block's estimates in the units of Y.

        `effects("day")` are the day effects, `effects("model")` the main effects of the model
        component and `effects("model", "harness")` the interactions of the two.
        """
        return pd.Series(self.theta[self.slices[block]], index=self.levels[block], name=self.signal)


@dataclass(frozen=True)
class Scores:
    """A leaderboard on the index scale and the session influence behind its standard errors.

    Attributes:
        table: one row per entry, best first, indexed by the choice (or by one level per component
            for configurations): `score`, `se`, `ci_lower`, `ci_upper`, `rank`, `rank_best` and
            `rank_worst` (the best and worst ranks consistent with the intervals), and where they
            apply `n_observations`, `n_sessions`, `anchor` and `coverage`.
        influence: sessions x entries; column norms are the standard errors.
    """

    table: pd.DataFrame
    influence: pd.DataFrame


@dataclass(frozen=True)
class AgentLeaderboard:
    """Every signal's fit and scores, and the indexes that average them.

    Attributes:
        fits: signal name to its regression.
        signals: signal name to its scores.
        indexes: `agent_arena` (every signal) and the `COMPONENT_INDEXES`.
    """

    fits: dict[str, SignalFit]
    signals: dict[str, Scores]
    indexes: dict[str, Scores]

    @property
    def index(self) -> Scores:
        """The Agent Arena Index."""
        return self.indexes["agent_arena"]


def observation_weights(frame: pd.DataFrame, config: SignalConfig, now: pd.Timestamp) -> np.ndarray:
    """Returns each observation's weight: the time decay times the session's count cap."""
    weight = np.ones(len(frame))
    if config.half_life_days is not None:
        age_days = (now - frame["day"]).dt.days.clip(lower=0).to_numpy()
        weight *= 0.5 ** (age_days / config.half_life_days)
    if config.count_cap_percentile is not None:
        count = frame.groupby("session_id")["y"].transform("size").to_numpy()
        cap = np.percentile(frame.groupby("session_id").size(), 100 * config.count_cap_percentile)
        weight *= np.minimum(1.0, cap / count)
    return weight


def _linked_through_days(frame: pd.DataFrame, components: Sequence[str], signal: str) -> pd.DataFrame:
    """The observations of the largest group of choices linked through shared days.

    Days and choices are nodes, joined where a choice has an observation on a day. Effects are
    identified relative to each other only within one group, so the observations of every smaller
    group are left out with a warning. Production skips such a signal instead; a sample, such as the
    open data release, can leave a choice with a few observations on days no other choice has.
    """
    codes = [pd.factorize(frame["day"])[0]]
    offset = int(codes[0].max()) + 1
    for component in components:
        code = pd.factorize(frame[component])[0]
        codes.append(offset + code)
        offset += int(code.max()) + 1
    day = np.tile(codes[0], len(components))
    choice = np.concatenate(codes[1:])
    graph = coo_matrix((np.ones(len(day)), (day, choice)), shape=(offset, offset))
    n_groups, group = connected_components(graph, directed=False)
    if n_groups == 1:
        return frame
    row_group = group[codes[0]]
    keep = row_group == np.bincount(row_group).argmax()
    for component in components:
        dropped = sorted(set(frame.loc[~keep, component]) - set(frame.loc[keep, component]))
        if dropped:
            warnings.warn(
                f"{signal}: left out {', '.join(map(str, dropped))} ({component}), whose observations "
                "share no day with the other choices, directly or through other choices",
                stacklevel=3,
            )
    return frame[keep]


def fit_signal(
    observations: pd.DataFrame,
    config: SignalConfig,
    *,
    components: Sequence[str] = ("model",),
    interaction_penalty: InteractionPenalty = REML,
    now: pd.Timestamp | None = None,
    sigma: float | None = None,
) -> SignalFit:
    """Fits the factorial regression to one signal's observations.

    Args:
        observations: one row per observation, with `session_id`, `day` (the day the session
            started), `y` and one column per component. Rows missing any of these are dropped.
        config: the signal's weighting settings.
        components: the columns that make up a configuration.
        interaction_penalty: kappa, for every pair of components or per pair, or `REML` to choose
            it per pair by restricted maximum likelihood (`reml_penalties`).
        now: the day the time decay counts back from; the latest `day` by default.
        sigma: the index scale's standard deviation, held fixed from the first computation; None
            computes it from these observations.

    Raises:
        ValueError: when no choice has enough observations, Y does not vary, or the data identify
            less than the model needs (see the message).
    """
    components = tuple(components)
    frame = observations[["session_id", "day", "y", *components]].dropna()
    frame = frame.assign(day=pd.to_datetime(frame["day"]).dt.normalize())
    for component in components:
        frame = frame[frame.groupby(component)["y"].transform("size") >= config.min_observations]
    if frame.empty:
        raise ValueError(f"{config.name}: no choice has {config.min_observations} observations")
    frame = _linked_through_days(frame, components, config.name)
    y = frame["y"].to_numpy(dtype=np.float64)
    if sigma is None:
        sigma = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    if not sigma > 0:
        raise ValueError(f"{config.name}: the observations do not vary")

    weight = observation_weights(frame, config, frame["day"].max() if now is None else pd.Timestamp(now))
    cells = (
        frame.assign(n=1, weight=weight, weighted_y=weight * y)
        .groupby(["session_id", "day", *components], sort=False)[["n", "weight", "weighted_y"]]
        .sum()
        .reset_index()
    )

    blocks = [("day",), *((c,) for c in components), *combinations(components, 2)]
    levels: dict[tuple[str, ...], pd.Index] = {}
    slices: dict[tuple[str, ...], slice] = {}
    columns = []
    n_params = 0
    for block in blocks:
        keys = cells[block[0]] if len(block) == 1 else pd.MultiIndex.from_frame(cells[list(block)])
        codes, labels = pd.factorize(keys, sort=True)
        levels[block] = pd.Index(labels, name=block[0]) if len(block) == 1 else labels.set_names(list(block))
        slices[block] = slice(n_params, n_params + len(labels))
        columns.append(n_params + codes)
        n_params += len(labels)
    index = np.stack(columns, axis=1)

    pins = np.zeros((n_params, len(components)))
    for k, component in enumerate(components):
        pins[slices[(component,)], k] = 1.0
    pairs = list(combinations(components, 2))
    if interaction_penalty == REML:
        kappas = dict(
            zip(
                pairs,
                reml_penalties(
                    index,
                    cells["weight"].to_numpy(),
                    cells["weighted_y"].to_numpy(),
                    float((cells["weighted_y"] ** 2 / cells["weight"]).sum()),
                    len(cells),
                    [slices[pair] for pair in pairs],
                    pins,
                ).tolist()
                if pairs
                else [],
                strict=True,
            )
        )
    elif isinstance(interaction_penalty, Mapping):
        kappas = {pair: float(interaction_penalty[pair]) for pair in pairs}
    else:
        kappas = dict.fromkeys(pairs, float(interaction_penalty))
    penalty = np.zeros(n_params)
    for pair in pairs:
        penalty[slices[pair]] = kappas[pair]

    theta, inverse, residual, eigenvalues = fit_penalized_least_squares(
        jnp.asarray(index),
        jnp.asarray(cells["weight"].to_numpy()),
        jnp.asarray(cells["weighted_y"].to_numpy()),
        jnp.asarray(penalty),
        jnp.asarray(pins),
    )
    eigenvalues = np.asarray(eigenvalues)
    undetermined = int((eigenvalues <= eigenvalues[-1] * n_params * np.finfo(np.float64).eps).sum())
    if undetermined:
        raise ValueError(
            f"{config.name}: the data leave {undetermined} more level(s) undetermined than one per "
            "component: some choices share no day with the rest, directly or through other choices, "
            "or an interaction penalty is 0"
        )
    return SignalFit(
        signal=config.name,
        components=components,
        sigma=sigma,
        cells=cells.assign(residual=np.asarray(residual)),
        levels=levels,
        slices=slices,
        index=index,
        theta=np.asarray(theta),
        inverse=np.asarray(inverse),
        interaction_penalty=kappas,
    )


def _table(score: pd.Series, se: pd.Series, significance_level: float, **columns: pd.Series) -> pd.DataFrame:
    """Builds a leaderboard table, best first, with intervals and the ranks consistent with them."""
    half_width = float(norm.ppf(1 - significance_level / 2)) * se
    table = pd.DataFrame({"score": score, "se": se, "ci_lower": score - half_width, "ci_upper": score + half_width})
    table = table.assign(**columns).sort_values("score", ascending=False, kind="stable")
    lower, upper = table["ci_lower"].to_numpy(), table["ci_upper"].to_numpy()
    table.insert(4, "rank", np.arange(1, len(table) + 1))
    # Ahead for the best rank: entries whose interval lies entirely above this one's. Ahead for the
    # worst rank: every other entry whose interval does not lie entirely below it.
    table.insert(5, "rank_best", 1 + (lower[None, :] > upper[:, None]).sum(axis=1))
    table.insert(6, "rank_worst", len(table) - (upper[None, :] < lower[:, None]).sum(axis=1))
    return table


def index_scores(
    fit: SignalFit,
    by: str | Sequence[str] | None = None,
    *,
    previous: Scores | None = None,
    significance_level: float = 0.05,
) -> Scores:
    """Puts one signal's component or configuration scores on the index scale.

    Args:
        fit: the signal's regression.
        by: a component, for its component scores; several components, or None for all of them,
            for the scores of the observed configurations of those components.
        previous: the scores of the previous computation, to anchor to; None for a first
            computation, whose mean score is 1000. Fit the current computation with the previous
            fit's `sigma` so the scale stays fixed (`agent_leaderboard` does this).

    Raises:
        ValueError: when no entry qualifies as an anchor against `previous`.
    """
    by = list(fit.components) if by is None else [by] if isinstance(by, str) else list(by)
    cells = fit.cells
    first = ~cells.duplicated(by).to_numpy()
    labels = pd.MultiIndex.from_frame(cells.loc[first, by]) if len(by) > 1 else pd.Index(cells.loc[first, by[0]])
    counts = cells.groupby(by).agg(n_observations=("n", "sum"), n_sessions=("session_id", "nunique")).reindex(labels)

    # Each entry's level is the sum of the parameters of every block inside `by`.
    inside = [j for j, block in enumerate(fit.levels) if block != ("day",) and set(block) <= set(by)]
    rows = np.zeros((len(labels), len(fit.theta)))
    rows[np.arange(len(labels))[:, None], fit.index[first][:, inside]] = 1.0

    if previous is None:
        anchor = np.ones(len(labels), dtype=bool)
        level = INDEX_MEAN
    else:
        before = previous.table.reindex(labels)
        anchor = (
            before["score"].notna()
            & (counts["n_sessions"] >= counts["n_sessions"].median())
            & (before["n_sessions"] >= previous.table["n_sessions"].median())
        ).to_numpy()
        if not anchor.any():
            raise ValueError(f"{fit.signal}: no entry qualifies as an anchor against the previous computation")
        level = float(before.loc[anchor, "score"].mean())

    scale = INDEX_SCALE / fit.sigma
    contrasts = rows - rows[anchor].mean(axis=0)
    session, sessions = pd.factorize(cells["session_id"])
    influence = scale * np.asarray(
        session_influence(
            jnp.asarray(fit.index),
            jnp.asarray(session),
            jnp.asarray(cells["residual"].to_numpy()),
            jnp.asarray(fit.inverse @ contrasts.T),
            len(sessions),
        )
    )
    table = _table(
        pd.Series(level + scale * contrasts @ fit.theta, index=labels),
        pd.Series(np.sqrt((influence**2).sum(axis=0)), index=labels),
        significance_level,
        n_observations=counts["n_observations"],
        n_sessions=counts["n_sessions"],
        anchor=pd.Series(anchor, index=labels),
    )
    return Scores(table=table, influence=pd.DataFrame(influence, index=sessions, columns=labels))


def combine_scores(
    scores: Mapping[str, Scores],
    weights: Mapping[str, float],
    *,
    min_coverage: float = 0.99,
    significance_level: float = 0.05,
) -> Scores:
    """Averages signal scores into an index.

    An entry's index score is the weighted mean of its signal scores, with the weights renormalized
    over the signals that score it. Its coverage is the weight of those signals over the total
    weight; entries below `min_coverage` are left out.

    Args:
        scores: signal name to its scores, all for the same component (or configurations).
        weights: signal name to its weight; a weighted signal missing from `scores` covers no entry.
    """
    weight = pd.Series({name: w for name, w in weights.items() if w > 0}, dtype=np.float64)
    present = [name for name in weight.index if name in scores]
    score = pd.DataFrame({name: scores[name].table["score"] for name in present})
    share = score.notna() * weight[present]
    coverage = share.sum(axis=1) / weight.sum()
    covered = coverage.index[coverage >= min_coverage]
    share = share.loc[covered].div(share.loc[covered].sum(axis=1), axis=0)

    sessions = pd.Index([]).append([scores[name].influence.index for name in present]).unique()
    influence = np.zeros((len(sessions), len(covered)))
    for name in present:
        signal = scores[name].influence.reindex(columns=covered, fill_value=0.0)
        influence[sessions.get_indexer(signal.index)] += signal.to_numpy() * share[name].to_numpy()

    table = _table(
        (score.loc[covered].fillna(0.0) * share).sum(axis=1),
        pd.Series(np.sqrt((influence**2).sum(axis=0)), index=covered),
        significance_level,
        coverage=coverage.loc[covered],
    )
    return Scores(table=table, influence=pd.DataFrame(influence, index=sessions, columns=covered))


def agent_leaderboard(
    observations: pd.DataFrame,
    signals: Sequence[SignalConfig] = AGENT_SIGNALS,
    *,
    components: Sequence[str] = ("model",),
    by: str | Sequence[str] | None = None,
    interaction_penalty: InteractionPenalty = REML,
    previous: AgentLeaderboard | None = None,
    min_coverage: float = 0.99,
    significance_level: float = 0.05,
) -> AgentLeaderboard:
    """Fits every signal present in `observations` and averages the scores into the indexes.

    Args:
        observations: observations of all signals: a `signal` column plus the columns `fit_signal`
            reads (`release_observations` builds them from the open data release).
        signals: the signals' settings and index weights; signals with no rows are skipped.
        components: the columns that make up a configuration.
        by: what the leaderboard ranks: a component (the first one by default), or several
            components for their configurations.
        interaction_penalty: see `fit_signal`; with `REML` each signal gets its own kappa.
        previous: the previous computation, which every signal anchors to and takes its sigma
            from; None for a first one.
        min_coverage: see `combine_scores`.
    """
    by = components[0] if by is None else by
    now = pd.to_datetime(observations["day"]).max().normalize()
    fits: dict[str, SignalFit] = {}
    scores: dict[str, Scores] = {}
    for config in signals:
        rows = observations.loc[observations["signal"] == config.name]
        if rows.empty:
            continue
        before = previous.fits.get(config.name) if previous else None
        fits[config.name] = fit_signal(
            rows,
            config,
            components=components,
            interaction_penalty=interaction_penalty,
            now=now,
            sigma=before.sigma if before else None,
        )
        scores[config.name] = index_scores(
            fits[config.name],
            by,
            previous=previous.signals.get(config.name) if previous else None,
            significance_level=significance_level,
        )

    weights = {config.name: config.weight for config in signals if config.name in scores}
    groups = {"agent_arena": tuple(weights), **COMPONENT_INDEXES}
    indexes = {
        name: combine_scores(
            scores,
            {s: weights[s] for s in members if s in weights},
            min_coverage=min_coverage,
            significance_level=significance_level,
        )
        for name, members in groups.items()
        if any(s in weights for s in members)
    }
    return AgentLeaderboard(fits=fits, signals=scores, indexes=indexes)


def release_observations(
    outcomes: pd.DataFrame,
    sessions: pd.DataFrame,
    *,
    components: Sequence[str] = ("model",),
) -> pd.DataFrame:
    """Reads the open data release's `outcomes` table as observations for `agent_leaderboard`.

    Y is a row's `score`, shifted to the paper's coding where the release codes it differently
    (`RELEASE_SCORE_SHIFTS`) and named as in the paper (`RELEASE_SIGNAL_NAMES`), for releases before
    schema 0.20.0. A row with no score, from a release before schema
    0.18.0, takes the value of its `label` (`RELEASE_LABEL_SCORES`). The day and the components come
    from `sessions`.

    Args:
        outcomes: the release's `outcomes` config: `session_id`, `signal`, `label` and `score`.
        sessions: the release's `sessions` config: `session_id`, `date` (the day the session
            started) and the component columns, one row per session.
        components: the columns that make up a configuration. The release has `model`.

    Raises:
        ValueError: on a row with neither a score nor a known label, a column missing from
            `sessions`, or an outcome whose session is not in `sessions`.
    """
    by_label = pd.Series(
        {(signal, label): y for signal, labels in RELEASE_LABEL_SCORES.items() for label, y in labels.items()}
    )
    y = by_label.reindex(pd.MultiIndex.from_frame(outcomes[["signal", "label"]])).to_numpy()
    if "score" in outcomes.columns:
        score = outcomes["score"].to_numpy(dtype=np.float64, na_value=np.nan)
        score = score + outcomes["signal"].map(RELEASE_SCORE_SHIFTS).fillna(0.0).to_numpy()
        y = np.where(np.isnan(score), y, score)
    if np.isnan(y).any():
        bad = outcomes.loc[np.isnan(y), ["signal", "label"]].iloc[0]
        raise ValueError(f"no score for label {bad['label']!r} of signal {bad['signal']!r}")
    missing = [c for c in ("date", *components) if c not in sessions.columns]
    if missing:
        raise ValueError(f"sessions has no {', '.join(map(repr, missing))} column")
    unknown = ~outcomes["session_id"].isin(sessions["session_id"])
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} outcomes belong to sessions not in `sessions`")
    by_session = sessions.set_index("session_id")
    day = outcomes["session_id"].map(by_session["date"])
    return pd.DataFrame(
        {
            "signal": outcomes["signal"].replace(RELEASE_SIGNAL_NAMES).to_numpy(),
            "session_id": outcomes["session_id"].to_numpy(),
            "day": pd.to_datetime(day).to_numpy(),
            "y": y,
            **{component: outcomes["session_id"].map(by_session[component]).to_numpy() for component in components},
        }
    )
