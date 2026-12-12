"""Лабораторная работа 5. Локальный поиск в гибридных подходах (Best, First, Stochastic, Memetic, VNS)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.labs.lab3_genetic import (
    _init_population,
    _matrix_boundary_crossover,
    _mutate_chrom,
)
from src.problem import ApartmentProblem, EvaluationResult, IncrementalState


@dataclass
class LocalSearchResult:
    """Результат локального уточнения решения."""

    strategy: str
    f_before: float
    f_after: float
    gain: float
    improvements: int
    worsening_count: int
    evals: int
    eval_time_sec: float
    search_time_sec: float
    total_time_sec: float
    assignment: np.ndarray
    eval_after: EvaluationResult


@dataclass
class HybridResult:
    """Результат работы гибридной схемы (ГА/SA + локальный поиск)."""

    scheme_name: str
    params: dict[str, Any]
    seed: int
    best_assignment: np.ndarray
    best_eval: EvaluationResult
    best_history: list[float]
    evals: int
    ls_calls: int
    ls_improvements: int
    eval_time_sec: float
    search_time_sec: float
    total_time_sec: float


def run_local_search(
    problem: ApartmentProblem,
    init_x: np.ndarray,
    strategy: str = "first",  # "best" | "first" | "stochastic" | "vns"
    seed: int = 42,
    max_evals: int = 25000,
    max_steps: int = 500,
    include_swaps: bool = True,
) -> LocalSearchResult:
    """Локальное уточнение заданного решения по допустимой окрестности.

    Раздельно замеряет чистое время вычисления дельт/оценки (eval_time_sec)
    и время генерации/обхода окрестности (search_time_sec) по §3.7.7.
    """
    if strategy not in {"best", "first", "stochastic", "vns"}:
        raise ValueError(f"Неизвестная стратегия локального поиска: {strategy}")

    t_total_0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    state = problem.create_state(init_x)
    f_before = state.fitness
    evals = 0
    eval_time = 0.0
    improvements = 0
    worsening_count = 0

    def _eval_move(i: int, nf: int) -> float:
        nonlocal evals, eval_time
        te0 = time.perf_counter()
        df = state.delta_move(i, nf)
        eval_time += time.perf_counter() - te0
        evals += 1
        return df

    def _eval_swap(i: int, j: int) -> float:
        nonlocal evals, eval_time
        te0 = time.perf_counter()
        df = state.delta_swap(i, j)
        eval_time += time.perf_counter() - te0
        evals += 1
        return df

    if strategy == "stochastic":
        for _ in range(max_evals):
            if evals >= max_evals:
                break
            if include_swaps and rng.random() < 0.50:
                i = int(rng.integers(0, problem.n_owners))
                j = int(rng.integers(0, problem.n_owners))
                if i == j:
                    continue
                fi, fj = int(state.x[i]), int(state.x[j])
                if fi == fj:
                    continue
                if (fj == -1 or problem.match_matrix[i, fj] > 0.0) and (
                    fi == -1 or problem.match_matrix[j, fi] > 0.0
                ):
                    df = _eval_swap(i, j)
                    if df > 1e-9:
                        prev_f = state.fitness
                        state.apply_swap(i, j)
                        improvements += 1
                        if state.fitness < prev_f - 1e-9:
                            worsening_count += 1
            else:
                i = int(rng.integers(0, problem.n_owners))
                cur = int(state.x[i])
                pool = problem.admissible_all[i] if problem.allow_fallback else problem.admissible_strict[i]
                free_c = [a for a in pool if a != cur and state.flat_counts[a] == 0]
                if not free_c:
                    continue
                nf = int(free_c[int(rng.integers(0, len(free_c)))])
                df = _eval_move(i, nf)
                if df > 1e-9:
                    prev_f = state.fitness
                    state.apply_move(i, nf)
                    improvements += 1
                    if state.fitness < prev_f - 1e-9:
                        worsening_count += 1

    elif strategy == "best":
        # Жадный спуск (Best Improvement): полный обход свободных переездов + совместимых обменов
        for _ in range(max_steps):
            if evals >= max_evals:
                break
            best_kind = ""
            best_a, best_b = -1, -1
            best_df = 1e-9

            # Окрестность 1: сдвиг владельца в свободную допустимую квартиру
            for i in range(problem.n_owners):
                if evals >= max_evals:
                    break
                cur = int(state.x[i])
                pool = problem.admissible_all[i] if problem.allow_fallback else problem.admissible_strict[i]
                for a in pool:
                    if a != cur and state.flat_counts[a] == 0:
                        df = _eval_move(i, a)
                        if df > best_df:
                            best_df = df
                            best_kind = "move"
                            best_a, best_b = i, a
                        if evals >= max_evals:
                            break

            # Окрестность 2: обмены с владельцами с той же комнатой (сохраняют структуру фонда)
            if include_swaps and evals < max_evals:
                # Группируем по текущему числу комнат для компактного и полного перебора обменов
                for i in range(problem.n_owners):
                    if evals >= max_evals:
                        break
                    fi = int(state.x[i])
                    ri = int(problem.flat_rooms[fi]) if fi >= 0 else int(problem.owner_rooms[i])
                    for j in range(i + 1, problem.n_owners):
                        fj = int(state.x[j])
                        if fi == fj:
                            continue
                        rj = int(problem.flat_rooms[fj]) if fj >= 0 else int(problem.owner_rooms[j])
                        if abs(ri - rj) > 1:
                            continue
                        if (fj >= 0 and problem.match_matrix[i, fj] <= 0.0) or (
                            fi >= 0 and problem.match_matrix[j, fi] <= 0.0
                        ):
                            continue
                        df = _eval_swap(i, j)
                        if df > best_df:
                            best_df = df
                            best_kind = "swap"
                            best_a, best_b = i, j
                        if evals >= max_evals:
                            break

            if not best_kind:
                break
            prev_f = state.fitness
            if best_kind == "move":
                state.apply_move(best_a, best_b)
            else:
                state.apply_swap(best_a, best_b)
            improvements += 1
            if state.fitness < prev_f - 1e-9:
                worsening_count += 1

    elif strategy == "first":
        # Первый лучший (First Improvement): обход в случайном порядке, шаг при первом df > 0
        for _ in range(max_steps):
            if evals >= max_evals:
                break
            improved_in_pass = False
            owner_order = rng.permutation(problem.n_owners)
            for i in owner_order:
                if evals >= max_evals:
                    break
                i_int = int(i)
                owner_improved = False
                cur = int(state.x[i_int])
                pool = problem.admissible_all[i_int] if problem.allow_fallback else problem.admissible_strict[i_int]
                free_c = [a for a in pool if a != cur and state.flat_counts[a] == 0]
                if free_c:
                    rng.shuffle(free_c)
                    for a in free_c:
                        if evals >= max_evals:
                            break
                        df = _eval_move(i_int, a)
                        if df > 1e-9:
                            prev_f = state.fitness
                            state.apply_move(i_int, a)
                            improvements += 1
                            improved_in_pass = True
                            owner_improved = True
                            if state.fitness < prev_f - 1e-9:
                                worsening_count += 1
                            break

                if include_swaps and not owner_improved and evals < max_evals:
                    fi = int(state.x[i_int])
                    partners = rng.permutation(problem.n_owners)
                    for j in partners[:40]:
                        if evals >= max_evals:
                            break
                        j_int = int(j)
                        if i_int == j_int:
                            continue
                        fj = int(state.x[j_int])
                        if fi == fj:
                            continue
                        if (fj >= 0 and problem.match_matrix[i_int, fj] <= 0.0) or (
                            fi >= 0 and problem.match_matrix[j_int, fi] <= 0.0
                        ):
                            continue
                        df = _eval_swap(i_int, j_int)
                        if df > 1e-9:
                            prev_f = state.fitness
                            state.apply_swap(i_int, j_int)
                            improvements += 1
                            improved_in_pass = True
                            break
            if not improved_in_pass:
                break

    else:  # vns: Variable Neighborhood Search (N1: move -> N2: swap -> N3: 3-cycle rotation)
        k_nb = 1
        while evals < max_evals and k_nb <= 3:
            improved = False
            if k_nb == 1:
                pass_limit = evals + max(250, (max_evals - evals) // 2)
                for i in rng.permutation(problem.n_owners):
                    if evals >= max_evals or evals >= pass_limit:
                        break
                    i_int = int(i)
                    cur = int(state.x[i_int])
                    pool = problem.admissible_all[i_int] if problem.allow_fallback else problem.admissible_strict[i_int]
                    free_c = [a for a in pool if a != cur and state.flat_counts[a] == 0]
                    rng.shuffle(free_c)
                    for a in free_c[:15]:
                        if evals >= max_evals:
                            break
                        df = _eval_move(i_int, a)
                        if df > 1e-9:
                            state.apply_move(i_int, a)
                            improvements += 1
                            improved = True
                            break
            elif k_nb == 2:
                pass_limit = evals + max(250, (max_evals - evals) // 2)
                for i in rng.permutation(problem.n_owners):
                    if evals >= max_evals or evals >= pass_limit:
                        break
                    i_int = int(i)
                    fi = int(state.x[i_int])
                    for j in rng.permutation(problem.n_owners)[:25]:
                        if evals >= max_evals:
                            break
                        j_int = int(j)
                        if i_int == j_int:
                            continue
                        fj = int(state.x[j_int])
                        if fi == fj:
                            continue
                        if (fj >= 0 and problem.match_matrix[i_int, fj] <= 0.0) or (
                            fi >= 0 and problem.match_matrix[j_int, fi] <= 0.0
                        ):
                            continue
                        df = _eval_swap(i_int, j_int)
                        if df > 1e-9:
                            state.apply_swap(i_int, j_int)
                            improvements += 1
                            improved = True
                            break
            else:
                for _ in range(min(250, max(1, max_evals - evals))):
                    i = int(rng.integers(0, problem.n_owners))
                    j = int(rng.integers(0, problem.n_owners))
                    k = int(rng.integers(0, problem.n_owners))
                    if len({i, j, k}) < 3:
                        continue
                    fi, fj, fk = int(state.x[i]), int(state.x[j]), int(state.x[k])
                    if (
                        (fj == -1 or problem.match_matrix[i, fj] > 0.0)
                        and (fk == -1 or problem.match_matrix[j, fk] > 0.0)
                        and (fi == -1 or problem.match_matrix[k, fi] > 0.0)
                    ):
                        old_f = state.fitness
                        te0 = time.perf_counter()
                        state.apply_swap(i, j)
                        state.apply_swap(j, k)
                        new_f = state.fitness
                        eval_time += time.perf_counter() - te0
                        evals += 1
                        if new_f > old_f + 1e-9:
                            improvements += 1
                            improved = True
                        else:
                            state.apply_swap(j, k)
                            state.apply_swap(i, j)
                        if evals >= max_evals:
                            break

            k_nb = 1 if improved else k_nb + 1

    total_time = time.perf_counter() - t_total_0
    search_time = max(0.0, total_time - eval_time)
    te0 = time.perf_counter()
    ev_after = problem.oracle_evaluate(state.x)
    eval_time += time.perf_counter() - te0

    return LocalSearchResult(
        strategy=strategy,
        f_before=round(f_before, 6),
        f_after=ev_after.fitness,
        gain=round(ev_after.fitness - f_before, 6),
        improvements=improvements,
        worsening_count=worsening_count,
        evals=evals,
        eval_time_sec=eval_time,
        search_time_sec=search_time,
        total_time_sec=total_time,
        assignment=state.x.copy(),
        eval_after=ev_after,
    )


def run_hybrid_ga(
    problem: ApartmentProblem,
    seed: int = 42,
    mode: str = "memetic",  # "none" | "post" | "memetic" | "vns_stagnation"
    ls_strategy: str = "first",
    pop_size: int = 60,
    generations: int = 250,
    pm: float = 0.015,
    pc: float = 0.85,
    elitism_pct: float = 0.05,
    memetic_period: int = 100,
    stagnation_limit: int = 30,
    ls_budget: int = 2500,
    max_evals: int | None = None,
) -> HybridResult:
    """Гибрид ГА + локальное уточнение (§12.3, §12.5):
    - 'none': чистый ГА без уточнения;
    - 'post': уточнение только в конце;
    - 'memetic': уточнение каждые memetic_period поколений;
    - 'vns_stagnation': реактивный VNS при стагнации (нет улучшения stagnation_limit поколений).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    pop = _init_population(problem, pop_size, rng)
    te0 = time.perf_counter()
    fit, _, _, viol = problem.batch_fitness(pop)
    eval_time = time.perf_counter() - te0
    evals = pop_size

    elite_cnt = max(1, int(round(pop_size * elitism_pct))) if elitism_pct > 0 else 0
    feas_idx = np.where(viol == 0)[0]
    b_idx = int(feas_idx[int(np.argmax(fit[feas_idx]))]) if len(feas_idx) > 0 else int(np.argmax(fit))
    best_x = pop[b_idx].copy()
    best_f = float(fit[b_idx])

    best_hist = [best_f]
    ls_calls = 0
    ls_improvements = 0
    no_improve_gens = 0

    for gen in range(1, generations + 1):
        if max_evals is not None and evals + pop_size > max_evals:
            break

        new_pop: list[np.ndarray] = []
        if elite_cnt > 0:
            order = np.argsort(-fit)
            seen_b: set[bytes] = set()
            for idx in order:
                kb = pop[idx].tobytes()
                if kb not in seen_b:
                    new_pop.append(pop[idx].copy())
                    seen_b.add(kb)
                if len(new_pop) >= elite_cnt:
                    break
            while len(new_pop) < elite_cnt:
                new_pop.append(pop[int(order[len(new_pop) % pop_size])].copy())

        while len(new_pop) < pop_size:
            t1 = rng.integers(0, pop_size, size=3)
            p1 = pop[int(t1[int(np.argmax(fit[t1]))])]
            t2 = rng.integers(0, pop_size, size=3)
            p2 = pop[int(t2[int(np.argmax(fit[t2]))])]
            if rng.random() < pc:
                c1, c2 = _matrix_boundary_crossover(p1, p2, problem, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            c1 = _mutate_chrom(c1, problem, pm, rng)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                c2 = _mutate_chrom(c2, problem, pm, rng)
                new_pop.append(c2)

        pop = np.asarray(new_pop, dtype=np.int32)
        te0 = time.perf_counter()
        fit, _, _, viol = problem.batch_fitness(pop)
        eval_time += time.perf_counter() - te0
        evals += pop_size

        feas_idx = np.where(viol == 0)[0]
        improved_gen = False
        if len(feas_idx) > 0:
            gb_i = int(feas_idx[int(np.argmax(fit[feas_idx]))])
            gb_f = float(fit[gb_i])
            if gb_f > best_f + 1e-6:
                best_f = gb_f
                best_x = pop[gb_i].copy()
                improved_gen = True

        no_improve_gens = 0 if improved_gen else no_improve_gens + 1

        trigger_ls = False
        strat = ls_strategy
        if mode == "memetic" and gen % memetic_period == 0:
            trigger_ls = True
        elif mode == "vns_stagnation" and no_improve_gens >= stagnation_limit:
            trigger_ls = True
            strat = "vns"

        if trigger_ls and (max_evals is None or evals < max_evals):
            rem_b = ls_budget if max_evals is None else min(ls_budget, max(100, max_evals - evals))
            ls_res = run_local_search(
                problem,
                best_x,
                strategy=strat,
                seed=seed + gen,
                max_evals=rem_b,
            )
            ls_calls += 1
            ls_improvements += ls_res.improvements
            evals += ls_res.evals
            eval_time += ls_res.eval_time_sec
            if ls_res.f_after > best_f:
                best_f = ls_res.f_after
                best_x = ls_res.assignment.copy()
                worst_i = int(np.argmin(fit))
                pop[worst_i] = best_x.copy()
                fit[worst_i] = best_f
                viol[worst_i] = 0
                no_improve_gens = 0

        best_hist.append(best_f)

    if mode in {"post", "memetic", "vns_stagnation"} and (max_evals is None or evals < max_evals):
        rem_b = ls_budget if max_evals is None else min(ls_budget, max(100, max_evals - evals))
        strat = "vns" if mode == "vns_stagnation" else ls_strategy
        ls_res = run_local_search(problem, best_x, strategy=strat, seed=seed + 999, max_evals=rem_b)
        ls_calls += 1
        ls_improvements += ls_res.improvements
        evals += ls_res.evals
        eval_time += ls_res.eval_time_sec
        if ls_res.f_after > best_f:
            best_f = ls_res.f_after
            best_x = ls_res.assignment.copy()
        best_hist.append(best_f)

    total_time = time.perf_counter() - t0
    search_time = max(0.0, total_time - eval_time)
    ev = problem.oracle_evaluate(best_x)
    return HybridResult(
        scheme_name=f"ga_{mode}_{ls_strategy}",
        params={
            "mode": mode,
            "ls_strategy": ls_strategy,
            "pop_size": pop_size,
            "generations": generations,
            "memetic_period": memetic_period,
            "stagnation_limit": stagnation_limit,
        },
        seed=seed,
        best_assignment=best_x,
        best_eval=ev,
        best_history=best_hist,
        evals=evals,
        ls_calls=ls_calls,
        ls_improvements=ls_improvements,
        eval_time_sec=eval_time,
        search_time_sec=search_time,
        total_time_sec=total_time,
    )
