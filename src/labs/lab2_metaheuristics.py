"""Лабораторная работа 2. Метаэвристики: поиск с запретами (Tabu Search) и имитация отжига (SA)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.problem import ApartmentProblem, EvaluationResult, IncrementalState


@dataclass
class TrajectoryResult:
    """Результат одного прогона траекторного метаэвристического алгоритма."""

    method: str
    params: dict[str, Any]
    seed: int
    best_assignment: np.ndarray
    best_eval: EvaluationResult
    best_history: list[float]       # лучшая f(x) по шагам (с шагом записи log_every)
    current_history: list[float]    # текущая f(x) по шагам
    iters: int
    evals: int
    elapsed_sec: float


def random_feasible_init(problem: ApartmentProblem, seed: int) -> np.ndarray:
    """Построить равномерное случайное допустимое начальное решение без дублей квартир."""
    rng = np.random.default_rng(seed)
    n_owners = problem.n_owners
    n_flats = problem.n_flats
    x = np.full(n_owners, -1, dtype=np.int32)
    taken = np.zeros(n_flats, dtype=bool)

    perm = rng.permutation(n_owners)
    for i in perm:
        pool = problem.admissible_all[i] if problem.allow_fallback else problem.admissible_strict[i]
        cands = [a for a in pool if not taken[a]]
        if cands:
            pick = int(cands[int(rng.integers(0, len(cands)))])
            x[i] = pick
            taken[pick] = True
    return x


def estimate_mean_delta(
    problem: ApartmentProblem,
    seed: int = 42,
    samples: int = 1000,
) -> float:
    """Откалибровать масштаб |delta_f| за 1000 случайных допустимых шагов (§3.4.6)."""
    rng = np.random.default_rng(seed)
    x0 = random_feasible_init(problem, seed)
    state = problem.create_state(x0)

    deltas: list[float] = []
    for _ in range(samples):
        i = int(rng.integers(0, problem.n_owners))
        pool = problem.admissible_all[i] if problem.allow_fallback else problem.admissible_strict[i]
        free_cands = [a for a in pool if state.flat_counts[a] == 0]
        if not free_cands:
            continue
        new_f = int(free_cands[int(rng.integers(0, len(free_cands)))])
        df = abs(state.delta_move(i, new_f))
        if df > 1e-9:
            deltas.append(df)
        if rng.random() < 0.3:
            state.apply_move(i, new_f)

    return float(np.mean(deltas)) if deltas else 1.0


def _sample_single_neighbor(
    state: IncrementalState,
    rng: np.random.Generator,
    swap_prob: float = 0.35,
    strict_bias: float = 0.85,
) -> tuple[str, int, int] | None:
    """Выбрать случайного допустимого соседа: ('move', i, new_flat) или ('swap', i, j)."""
    p = state.problem
    if rng.random() < swap_prob:
        for _ in range(10):
            i = int(rng.integers(0, p.n_owners))
            j = int(rng.integers(0, p.n_owners))
            if i == j:
                continue
            fi = int(state.x[i])
            fj = int(state.x[j])
            if fi == fj:
                continue
            ok_i = fj == -1 or p.match_matrix[i, fj] > 0.0
            ok_j = fi == -1 or p.match_matrix[j, fi] > 0.0
            if ok_i and ok_j:
                return ("swap", i, j)

    for _ in range(10):
        i = int(rng.integers(0, p.n_owners))
        cur = int(state.x[i])
        if p.admissible_strict[i] and rng.random() < strict_bias:
            pool = p.admissible_strict[i]
        else:
            pool = p.admissible_all[i] if p.allow_fallback else p.admissible_strict[i]
        free_cands = [a for a in pool if a != cur and state.flat_counts[a] == 0]
        if free_cands:
            new_f = int(free_cands[int(rng.integers(0, len(free_cands)))])
            return ("move", i, new_f)
        if cur != -1 and rng.random() < 0.02:
            return ("move", i, -1)
    return None


def _enumerate_or_sample_candidates(
    state: IncrementalState,
    rng: np.random.Generator,
    candidate_size: int | None,
) -> list[tuple[str, int, int]]:
    """Сформировать окрестность для Tabu Search (полную для усечённого фонда или выборку)."""
    p = state.problem
    if candidate_size is None:
        moves: list[tuple[str, int, int]] = []
        for i in range(p.n_owners):
            cur = int(state.x[i])
            pool = p.admissible_all[i] if p.allow_fallback else p.admissible_strict[i]
            for a in pool:
                if a != cur and state.flat_counts[a] == 0:
                    moves.append(("move", i, a))
            if cur != -1:
                moves.append(("move", i, -1))
        return moves

    cands: list[tuple[str, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    attempts = 0
    while len(cands) < candidate_size and attempts < candidate_size * 4:
        attempts += 1
        nb = _sample_single_neighbor(state, rng, swap_prob=0.35, strict_bias=0.85)
        if nb is not None and nb not in seen:
            seen.add(nb)
            cands.append(nb)
    return cands


def run_tabu_search(
    problem: ApartmentProblem,
    seed: int = 42,
    tabu_tenure: int = 10,
    iters: int = 10000,
    candidate_size: int | None = 32,
    max_evals: int | None = None,
    init_x: np.ndarray | None = None,
    log_every: int = 100,
) -> TrajectoryResult:
    """Поиск с запретами (Tabu Search) с критерием аспирации."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    x0 = init_x if init_x is not None else random_feasible_init(problem, seed)
    state = problem.create_state(x0)
    best_x = state.x.copy()
    best_f = state.fitness

    tabu_until: dict[tuple[int, int], int] = {}
    evals = 1
    best_hist = [best_f]
    cur_hist = [state.fitness]
    actual_iters = 0

    for it in range(1, iters + 1):
        if max_evals is not None and evals >= max_evals:
            break
        actual_iters = it

        cands = _enumerate_or_sample_candidates(state, rng, candidate_size)
        if not cands:
            break
        if max_evals is not None and evals + len(cands) > max_evals:
            cands = cands[: max(1, max_evals - evals)]

        best_move: tuple[str, int, int] | None = None
        best_move_df = -1e18

        for kind, a, b in cands:
            if kind == "move":
                df = state.delta_move(a, b)
                is_tabu = tabu_until.get((a, b), 0) > it
            else:
                df = state.delta_swap(a, b)
                fa, fb = int(state.x[a]), int(state.x[b])
                is_tabu = tabu_until.get((a, fb), 0) > it or tabu_until.get((b, fa), 0) > it

            evals += 1
            cand_f = state.fitness + df
            if is_tabu and cand_f <= best_f + 1e-9:
                continue
            if df > best_move_df:
                best_move_df = df
                best_move = (kind, a, b)

        if best_move is not None:
            kind, a, b = best_move
            if kind == "move":
                old_f = int(state.x[a])
                state.apply_move(a, b)
                tabu_until[(a, old_f)] = it + tabu_tenure
            else:
                fa, fb = int(state.x[a]), int(state.x[b])
                state.apply_swap(a, b)
                tabu_until[(a, fa)] = it + tabu_tenure
                tabu_until[(b, fb)] = it + tabu_tenure

            if state.fitness > best_f:
                best_f = state.fitness
                best_x = state.x.copy()

        if it % log_every == 0 or it == iters:
            best_hist.append(best_f)
            cur_hist.append(state.fitness)

    elapsed = time.perf_counter() - t0
    best_eval = problem.oracle_evaluate(best_x)
    return TrajectoryResult(
        method="tabu",
        params={"tabu_tenure": tabu_tenure, "candidate_size": candidate_size},
        seed=seed,
        best_assignment=best_x,
        best_eval=best_eval,
        best_history=best_hist,
        current_history=cur_hist,
        iters=actual_iters,
        evals=evals,
        elapsed_sec=elapsed,
    )


def run_simulated_annealing(
    problem: ApartmentProblem,
    seed: int = 42,
    t0_mult: float = 10.0,
    alpha: float = 0.95,
    iters: int = 10000,
    cooling_stages: int = 500,
    raw_t0: float | None = None,
    init_x: np.ndarray | None = None,
    log_every: int = 100,
    delta_scale: float | None = None,
) -> TrajectoryResult:
    """Имитация отжига (Simulated Annealing) с геометрическим охлаждением T_{k+1} = alpha * T_k."""
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    scale = delta_scale if delta_scale is not None else estimate_mean_delta(problem, seed=seed)
    T0 = float(raw_t0) if raw_t0 is not None else float(t0_mult) * scale

    x0 = init_x if init_x is not None else random_feasible_init(problem, seed)
    state = problem.create_state(x0)
    best_x = state.x.copy()
    best_f = state.fitness

    T = max(T0, 1e-9)
    stage_len = max(1, iters // max(1, cooling_stages))
    evals = 1

    best_hist = [best_f]
    cur_hist = [state.fitness]

    for it in range(1, iters + 1):
        nb = _sample_single_neighbor(state, rng, swap_prob=0.35, strict_bias=0.85)
        if nb is not None:
            kind, a, b = nb
            df = state.delta_move(a, b) if kind == "move" else state.delta_swap(a, b)
            evals += 1
            if df >= 0.0 or (T > 1e-12 and rng.random() < math.exp(max(-60.0, df / T))):
                if kind == "move":
                    state.apply_move(a, b)
                else:
                    state.apply_swap(a, b)
                if state.fitness > best_f:
                    best_f = state.fitness
                    best_x = state.x.copy()

        if it % stage_len == 0:
            T = max(1e-9, T * alpha)

        if it % log_every == 0 or it == iters:
            best_hist.append(best_f)
            cur_hist.append(state.fitness)

    elapsed = time.perf_counter() - t_start
    best_eval = problem.oracle_evaluate(best_x)
    return TrajectoryResult(
        method="sa",
        params={"t0_mult": t0_mult, "T0": round(T0, 3), "alpha": alpha, "raw_t0": raw_t0},
        seed=seed,
        best_assignment=best_x,
        best_eval=best_eval,
        best_history=best_hist,
        current_history=cur_hist,
        iters=iters,
        evals=evals,
        elapsed_sec=elapsed,
    )
