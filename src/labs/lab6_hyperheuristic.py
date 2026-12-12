"""Лабораторная работа 6. Гиперэвристика (UCB-арбитр, выбор по скорости прироста, портфель)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.labs.lab1_auction import run_greedy
from src.labs.lab2_metaheuristics import (
    random_feasible_init,
    run_simulated_annealing,
    run_tabu_search,
)
from src.labs.lab3_genetic import _matrix_boundary_crossover, _mutate_chrom
from src.labs.lab5_local_search import run_local_search
from src.problem import ApartmentProblem, EvaluationResult


HEURISTIC_NAMES = ["greedy", "tabu", "sa", "ga", "local_search"]


@dataclass
class HyperHeuristicResult:
    """Результат работы гиперэвристики на одном прогоне."""

    method: str
    seed: int
    budget: int
    chunk_size: int
    best_assignment: np.ndarray
    best_eval: EvaluationResult
    best_history: list[float]          # лучшая f по раундам
    evals_history: list[int]           # накопленное число оценок по раундам
    choice_history: list[str]          # выбранная эвристика на каждом раунде
    budget_by_heuristic: dict[str, int]
    calls_by_heuristic: dict[str, int]
    gain_by_heuristic: dict[str, float]
    arbiter_time_sec: float
    heuristics_time_sec: float
    total_time_sec: float


def _run_llh_step(
    name: str,
    problem: ApartmentProblem,
    cur_x: np.ndarray,
    cur_f: float,
    chunk_budget: int,
    seed: int,
    greedy_done: bool,
) -> tuple[np.ndarray, float, int, bool]:
    """Единый интерфейс вызова низкоуровневой эвристики (LLH) из текущей точки cur_x."""
    if name == "greedy":
        if not greedy_done:
            res = run_greedy(problem)
            return res.assignment, res.eval_res.fitness, min(chunk_budget, problem.n_owners), True
        # Повторный жадный проход: попытка добрать только свободных (-1) владельцев без перестановок
        st = problem.create_state(cur_x)
        evals_g = 0
        for i in range(problem.n_owners):
            if evals_g >= chunk_budget:
                break
            if int(st.x[i]) != -1:
                continue
            pool = problem.admissible_strict[i] or problem.admissible_all[i]
            best_a, best_df = -1, 1e-9
            for a in pool:
                if evals_g >= chunk_budget:
                    break
                if st.flat_counts[a] == 0:
                    df = st.delta_move(i, a)
                    evals_g += 1
                    if df > best_df:
                        best_df, best_a = df, a
            if best_a >= 0:
                st.apply_move(i, best_a)
        return st.x.copy(), st.fitness, max(1, evals_g), True

    if name == "tabu":
        cand_sz = min(15, max(5, chunk_budget // 4))
        iters = max(1, chunk_budget // cand_sz)
        res = run_tabu_search(
            problem,
            seed=seed,
            tabu_tenure=10,
            iters=iters,
            candidate_size=cand_sz,
            max_evals=chunk_budget,
            init_x=cur_x,
            log_every=max(1, iters),
        )
        return res.best_assignment, res.best_eval.fitness, res.evals, greedy_done

    if name == "sa":
        # Адаптивно-холодный отжиг от текущей точки (умеет выходить из мелких ям без разрушения решения)
        res = run_simulated_annealing(
            problem,
            seed=seed,
            raw_t0=0.8,
            alpha=0.92,
            iters=chunk_budget,
            cooling_stages=max(5, chunk_budget // 5),
            init_x=cur_x,
            log_every=max(1, chunk_budget),
        )
        return res.best_assignment, res.best_eval.fitness, res.evals, greedy_done

    if name == "ga":
        # Микро-ГА вокруг текущего решения и нескольких его точечных мутаций
        rng = np.random.default_rng(seed)
        pop_sz = min(6, max(4, chunk_budget // 8))
        gens = max(1, chunk_budget // pop_sz)
        pop = np.repeat(cur_x[None, :], pop_sz, axis=0)
        for p in range(1, pop_sz):
            pop[p] = _mutate_chrom(pop[p], problem, pm=0.008 + 0.004 * (p % 3), rng=rng)
        fit, _, _, viol = problem.batch_fitness(pop)
        evals_used = pop_sz
        best_x = cur_x.copy()
        best_f = cur_f
        for _ in range(gens):
            if evals_used + pop_sz > chunk_budget:
                break
            new_pop = [best_x.copy()]
            while len(new_pop) < pop_sz:
                t1 = rng.integers(0, pop_sz, size=2)
                t2 = rng.integers(0, pop_sz, size=2)
                p1 = pop[int(t1[int(np.argmax(fit[t1]))])]
                p2 = pop[int(t2[int(np.argmax(fit[t2]))])]
                c1, c2 = _matrix_boundary_crossover(p1, p2, problem, rng)
                new_pop.append(_mutate_chrom(c1, problem, 0.008, rng))
                if len(new_pop) < pop_sz:
                    new_pop.append(_mutate_chrom(c2, problem, 0.008, rng))
            pop = np.asarray(new_pop, dtype=np.int32)
            fit, _, _, viol = problem.batch_fitness(pop)
            evals_used += pop_sz
            feas = np.where(viol == 0)[0]
            if len(feas) > 0:
                bi = int(feas[int(np.argmax(fit[feas]))])
                if float(fit[bi]) > best_f:
                    best_f = float(fit[bi])
                    best_x = pop[bi].copy()
        return best_x, best_f, evals_used, greedy_done

    # local_search: быстрый стохастический спуск
    res_ls = run_local_search(
        problem,
        cur_x,
        strategy="stochastic",
        seed=seed,
        max_evals=chunk_budget,
        include_swaps=True,
    )
    return res_ls.assignment, res_ls.f_after, res_ls.evals, greedy_done


def run_hyperheuristic(
    problem: ApartmentProblem,
    seed: int = 42,
    policy: str = "ucb",          # "ucb" | "rate_greedy" | "uniform"
    total_budget: int = 20000,
    chunk_size: int = 50,         # шаг переоценки (§13.3: каждые 50 итераций)
    ucb_c: float = 0.04,
    reward_decay: float = 0.65,   # быстрая адаптация к текущей фазе поиска
) -> HyperHeuristicResult:
    """Верхнеуровневый арбитр выбора эвристик (§13.3, UCB / скорость прироста / портфель)."""
    if policy not in {"ucb", "rate_greedy", "uniform"}:
        raise ValueError(f"Неизвестная политика арбитра: {policy}")

    t_total0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n_h = len(HEURISTIC_NAMES)
    pulls = np.zeros(n_h, dtype=np.int32)
    scores = np.zeros(n_h, dtype=np.float64)
    recent_rewards: list[list[float]] = [[] for _ in range(n_h)]
    budget_spent = {h: 0 for h in HEURISTIC_NAMES}
    calls_cnt = {h: 0 for h in HEURISTIC_NAMES}
    gain_total = {h: 0.0 for h in HEURISTIC_NAMES}

    # Старт из случайного допустимого решения (равный старт для сравнения с метаэвристиками)
    cur_x = random_feasible_init(problem, seed)
    cur_f = problem.oracle_evaluate(cur_x).fitness
    best_x = cur_x.copy()
    best_f = cur_f

    best_hist = [best_f]
    evals_hist = [1]
    choice_hist: list[str] = []

    evals_used = 1
    greedy_done = False
    arbiter_time = 0.0
    heuristics_time = 0.0
    round_idx = 0

    while evals_used < total_budget:
        round_idx += 1
        step_budget = min(chunk_size, total_budget - evals_used)

        ta0 = time.perf_counter()
        if policy == "uniform":
            h_idx = (round_idx - 1) % n_h
        elif policy == "rate_greedy":
            if round_idx <= n_h:
                h_idx = round_idx - 1
            else:
                if rng.random() < 0.10:
                    h_idx = int(rng.integers(0, n_h))
                else:
                    rates = np.array([np.mean(r) if r else 0.0 for r in recent_rewards])
                    h_idx = int(np.argmax(rates))
        else:  # Канонический UCB1 (§13.3): средний накопленный прирост + бонус неопределённости
            if round_idx <= n_h:
                h_idx = round_idx - 1
            else:
                avg_r = scores / np.maximum(1, pulls)
                ucb_scores = avg_r + ucb_c * np.sqrt(2.0 * math.log(round_idx) / np.maximum(1, pulls))
                h_idx = int(np.argmax(ucb_scores))
        arbiter_time += time.perf_counter() - ta0

        h_name = HEURISTIC_NAMES[h_idx]
        th0 = time.perf_counter()
        cand_x, cand_f, used, greedy_done = _run_llh_step(
            h_name,
            problem,
            cur_x,
            cur_f,
            chunk_budget=step_budget,
            seed=seed * 1000 + round_idx,
            greedy_done=greedy_done,
        )
        heuristics_time += time.perf_counter() - th0
        used = max(1, used)

        evals_used += used
        budget_spent[h_name] += used
        calls_cnt[h_name] += 1

        # Оценка именно ПРИРОСТА f, а не мгновенного f (§13.9 п.1)
        ta0 = time.perf_counter()
        raw_gain = max(0.0, cand_f - best_f)
        gain_total[h_name] += raw_gain
        # Ограничиваем разовый скачок первого жадного прохода нормой 1.0, чтобы он не доминировал вечно
        norm_r = min(1.0, raw_gain / 0.30)
        pulls[h_idx] += 1
        scores[h_idx] += norm_r
        recent_rewards[h_idx].append(norm_r)
        if len(recent_rewards[h_idx]) > 15:
            recent_rewards[h_idx].pop(0)
        arbiter_time += time.perf_counter() - ta0

        if cand_f > best_f:
            best_f = cand_f
            best_x = cand_x.copy()
            cur_x = cand_x.copy()
            cur_f = cand_f

        choice_hist.append(h_name)
        best_hist.append(best_f)
        evals_hist.append(evals_used)

    total_time = time.perf_counter() - t_total0
    ev = problem.oracle_evaluate(best_x)
    return HyperHeuristicResult(
        method=f"hyper_{policy}",
        seed=seed,
        budget=evals_used,
        chunk_size=chunk_size,
        best_assignment=best_x,
        best_eval=ev,
        best_history=best_hist,
        evals_history=evals_hist,
        choice_history=choice_hist,
        budget_by_heuristic=budget_spent,
        calls_by_heuristic=calls_cnt,
        gain_by_heuristic={k: round(v, 4) for k, v in gain_total.items()},
        arbiter_time_sec=arbiter_time,
        heuristics_time_sec=heuristics_time,
        total_time_sec=total_time,
    )
