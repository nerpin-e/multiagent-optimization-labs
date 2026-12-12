"""Лабораторная работа 3. Генетический алгоритм с позиционным кодированием и генетической памятью."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.problem import ApartmentProblem, EvaluationResult


@dataclass
class GAResult:
    """Результат одного прогона генетического алгоритма."""

    config_name: str
    params: dict[str, Any]
    seed: int
    best_assignment: np.ndarray
    best_eval: EvaluationResult
    best_history: list[float]
    mean_history: list[float]
    std_history: list[float]
    diversity_history: list[float]
    feasible_ratio_final: float
    convergence_gen: int
    evals: int
    elapsed_sec: float


def _init_population(
    problem: ApartmentProblem,
    pop_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Сформировать разнообразную допустимую начальную популяцию в позиционном кодировании."""
    n_owners = problem.n_owners
    n_flats = problem.n_flats
    pop = np.full((pop_size, n_owners), -1, dtype=np.int32)

    for p in range(pop_size):
        taken = np.zeros(n_flats, dtype=bool)
        perm = rng.permutation(n_owners)
        # Разнообразие начальной популяции: от полностью случайного до смешанного строго-случайного порядка
        strict_first_prob = 0.35 if p % 3 == 0 else (0.70 if p % 3 == 1 else 0.95)
        rem: list[int] = []
        for i in perm:
            if problem.admissible_strict[i] and rng.random() < strict_first_prob:
                free_c = [a for a in problem.admissible_strict[i] if not taken[a]]
                if free_c:
                    pick = int(free_c[int(rng.integers(0, len(free_c)))])
                    pop[p, i] = pick
                    taken[pick] = True
                    continue
            rem.append(int(i))
        for i in rem:
            pool = problem.admissible_all[i] if problem.allow_fallback else problem.admissible_strict[i]
            free_c = [a for a in pool if not taken[a]]
            if free_c:
                pick = int(free_c[int(rng.integers(0, len(free_c)))])
                pop[p, i] = pick
                taken[pick] = True
    return pop


def _matrix_boundary_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    problem: ApartmentProblem,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Скрещивание по границе матрицы квартир (§3.5.5, §10.3 п.3).

    Выбирается разрез на границе этажа/подъезда (cut_cell): верхние ячейки (< cut_cell)
    наследуются от первого родителя, нижние (>= cut_cell) — от второго, что сохраняет
    пространственную структуру и минимизирует число дублирований.
    """
    n_flats = problem.n_flats
    n_floors_total = max(2, n_flats // 5)
    cut_floor = int(rng.integers(1, n_floors_total))
    cut_cell = cut_floor * 5

    def _build_child(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        n = len(first)
        child = np.full(n, -1, dtype=np.int32)
        used = np.zeros(n_flats, dtype=bool)
        # Верхняя часть матрицы от первого родителя
        mask1 = (first >= 0) & (first < cut_cell)
        for i in np.where(mask1)[0]:
            f1 = int(first[i])
            if not used[f1]:
                child[i] = f1
                used[f1] = True
        # Нижняя часть матрицы от второго родителя
        mask2 = (child == -1) & (second >= cut_cell)
        for i in np.where(mask2)[0]:
            f2 = int(second[i])
            if not used[f2]:
                child[i] = f2
                used[f2] = True
        # Заполнение оставшихся владельцев из незанятых аллелей родителей или строгого пула
        rem_idx = np.where(child == -1)[0]
        for i in rem_idx:
            f2 = int(second[i])
            f1 = int(first[i])
            if f2 >= 0 and not used[f2]:
                child[i] = f2
                used[f2] = True
            elif f1 >= 0 and not used[f1]:
                child[i] = f1
                used[f1] = True
        for i in rem_idx:
            if child[i] != -1:
                continue
            for pool in (problem.admissible_strict[i], problem.admissible_all[i]):
                found = False
                for _ in range(10):
                    if not pool:
                        break
                    cand = int(pool[int(rng.integers(0, len(pool)))])
                    if not used[cand]:
                        child[i] = cand
                        used[cand] = True
                        found = True
                        break
                if found or not problem.allow_fallback:
                    break
        return child

    return _build_child(p1, p2), _build_child(p2, p1)


def _uniform_positional_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Наивный одноточечный позиционный кроссовер (без разреза по ячейкам, для абляции §10.10)."""
    cut = int(rng.integers(1, len(p1)))
    c1 = np.concatenate([p1[:cut], p2[cut:]]).copy()
    c2 = np.concatenate([p2[:cut], p1[cut:]]).copy()
    return c1, c2


def _mutate_chrom(
    chrom: np.ndarray,
    problem: ApartmentProblem,
    pm: float,
    rng: np.random.Generator,
    preserve_feasibility: bool = True,
) -> np.ndarray:
    """Позиционная мутация: переезд на свободную допустимую квартиру или допустимый парный обмен."""
    n = len(chrom)
    mask = rng.random(n) < pm
    if not np.any(mask):
        return chrom

    if not preserve_feasibility:
        for i in np.where(mask)[0]:
            pool = problem.admissible_strict[i] or problem.admissible_all[i]
            if pool:
                chrom[i] = int(pool[int(rng.integers(0, len(pool)))])
        return chrom

    used = np.zeros(problem.n_flats, dtype=bool)
    valid_assigned = chrom[chrom >= 0]
    if len(valid_assigned) > 0:
        used[valid_assigned] = True

    for i in np.where(mask)[0]:
        cur = int(chrom[i])
        if rng.random() < 0.45:
            # Допустимый парный обмен с другим владельцем
            swapped = False
            for _ in range(8):
                j = int(rng.integers(0, n))
                if i == j:
                    continue
                fj = int(chrom[j])
                if cur == fj:
                    continue
                ok_i = fj == -1 or problem.match_matrix[i, fj] > 0.0
                ok_j = cur == -1 or problem.match_matrix[j, cur] > 0.0
                if ok_i and ok_j:
                    chrom[i] = fj
                    chrom[j] = cur
                    swapped = True
                    break
            if swapped:
                continue

        # Переезд на свободную допустимую квартиру
        if problem.admissible_strict[i] and rng.random() < 0.85:
            pool = problem.admissible_strict[i]
        else:
            pool = problem.admissible_all[i] if problem.allow_fallback else problem.admissible_strict[i]
        if not pool:
            continue
        for _ in range(10):
            cand = int(pool[int(rng.integers(0, len(pool)))])
            if cand != cur and not used[cand]:
                if cur >= 0:
                    used[cur] = False
                chrom[i] = cand
                used[cand] = True
                break
    return chrom


def _hamming_diversity(pop: np.ndarray, sample_pairs: int = 30, rng: np.random.Generator | None = None) -> float:
    """Средняя нормированная попарная дистанция Хэмминга в популяции (0..1)."""
    m = pop.shape[0]
    if m < 2:
        return 0.0
    if rng is None:
        rng = np.random.default_rng(0)
    idx1 = rng.integers(0, m, size=sample_pairs)
    idx2 = rng.integers(0, m, size=sample_pairs)
    diffs = [float(np.mean(pop[a] != pop[b])) for a, b in zip(idx1, idx2) if a != b]
    return float(np.mean(diffs)) if diffs else 0.0


def run_genetic_algorithm(
    problem: ApartmentProblem,
    seed: int = 42,
    pop_size: int = 60,
    generations: int = 250,
    pm: float = 0.02,
    pc: float = 0.85,
    elitism_pct: float = 0.05,
    use_memory: bool = True,
    memory_size: int = 6,
    adaptive_pm: bool = False,
    adaptive_mu: bool = False,
    crossover_mode: str = "matrix",  # "matrix" | "single_point" | "none"
    preserve_mutation_feasibility: bool = True,
    max_evals: int | None = None,
    config_name: str = "ga",
) -> GAResult:
    """Генетический алгоритм с позиционным кодированием, элитизмом и генетической памятью."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    pop = _init_population(problem, pop_size, rng)
    mu_cur = problem.mu_violation
    fit, _, _, viol = problem.batch_fitness(pop, mu_violation=mu_cur)
    evals = pop_size

    elite_cnt = int(round(pop_size * elitism_pct)) if elitism_pct > 0 else 0
    if elitism_pct > 0 and elite_cnt == 0:
        elite_cnt = 1

    feasible_idx = np.where(viol == 0)[0]
    if len(feasible_idx) > 0:
        b_idx = int(feasible_idx[int(np.argmax(fit[feasible_idx]))])
    else:
        b_idx = int(np.argmax(fit))
    best_x = pop[b_idx].copy()
    best_f = float(fit[b_idx])

    memory_pool: list[tuple[float, bytes, np.ndarray]] = []
    if use_memory and viol[b_idx] == 0:
        memory_pool.append((best_f, best_x.tobytes(), best_x.copy()))

    best_hist = [best_f]
    mean_hist = [float(np.mean(fit))]
    std_hist = [float(np.std(fit))]
    div_hist = [_hamming_diversity(pop, rng=rng)]

    cur_pm = pm
    stagnation_mean = 0
    prev_mean = mean_hist[0]

    for gen in range(1, generations + 1):
        if max_evals is not None and evals + pop_size > max_evals:
            break

        new_pop: list[np.ndarray] = []

        if elite_cnt > 0:
            order = np.argsort(-fit)
            seen_bytes: set[bytes] = set()
            for idx in order:
                b_key = pop[idx].tobytes()
                if b_key not in seen_bytes:
                    new_pop.append(pop[idx].copy())
                    seen_bytes.add(b_key)
                if len(new_pop) >= elite_cnt:
                    break
            while len(new_pop) < elite_cnt:
                new_pop.append(pop[int(order[len(new_pop) % pop_size])].copy())

        # Недарвиновская «генетическая память» (§3.5.7): подмешивание лучших скелетов
        if use_memory and memory_pool and gen % 5 == 0 and len(new_pop) < pop_size - 2:
            n_inject = min(2, len(memory_pool), pop_size - len(new_pop))
            for k in range(n_inject):
                new_pop.append(memory_pool[k][2].copy())

        while len(new_pop) < pop_size:
            t_idx1 = rng.integers(0, pop_size, size=3)
            p1 = pop[int(t_idx1[int(np.argmax(fit[t_idx1]))])]
            t_idx2 = rng.integers(0, pop_size, size=3)
            p2 = pop[int(t_idx2[int(np.argmax(fit[t_idx2]))])]

            if crossover_mode != "none" and rng.random() < pc:
                if crossover_mode == "matrix":
                    c1, c2 = _matrix_boundary_crossover(p1, p2, problem, rng)
                else:
                    c1, c2 = _uniform_positional_crossover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = _mutate_chrom(c1, problem, cur_pm, rng, preserve_feasibility=preserve_mutation_feasibility)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                c2 = _mutate_chrom(c2, problem, cur_pm, rng, preserve_feasibility=preserve_mutation_feasibility)
                new_pop.append(c2)

        pop = np.asarray(new_pop, dtype=np.int32)
        fit, _, _, viol = problem.batch_fitness(pop, mu_violation=mu_cur)
        evals += pop_size

        if adaptive_mu:
            fit_std, _, _, _ = problem.batch_fitness(pop, mu_violation=problem.mu_violation)
            infeas_rate = float(np.mean(viol > 0))
            if infeas_rate > 0.15:
                mu_cur = min(150.0, mu_cur * 1.15)
            elif infeas_rate == 0.0:
                mu_cur = max(25.0, mu_cur * 0.95)
        else:
            fit_std = fit

        feas_idx = np.where(viol == 0)[0]
        if len(feas_idx) > 0:
            gen_best_i = int(feas_idx[int(np.argmax(fit_std[feas_idx]))])
            gen_best_f = float(fit_std[gen_best_i])
            if gen_best_f > best_f:
                best_f = gen_best_f
                best_x = pop[gen_best_i].copy()
            if use_memory:
                cand_b = pop[gen_best_i].tobytes()
                if all(item[1] != cand_b for item in memory_pool):
                    memory_pool.append((gen_best_f, cand_b, pop[gen_best_i].copy()))
                    memory_pool.sort(key=lambda t: -t[0])
                    if len(memory_pool) > memory_size:
                        memory_pool.pop()

        cur_mean = float(np.mean(fit_std))
        best_hist.append(best_f)
        mean_hist.append(cur_mean)
        std_hist.append(float(np.std(fit_std)))
        div_hist.append(_hamming_diversity(pop, rng=rng))

        if adaptive_pm:
            if cur_mean <= prev_mean + 0.15:
                stagnation_mean += 1
                if stagnation_mean >= 6:
                    cur_pm = min(0.20, cur_pm * 1.2)
                    stagnation_mean = 0
            else:
                stagnation_mean = 0
                cur_pm = max(pm, cur_pm * 0.9)
        prev_mean = cur_mean

    f0 = best_hist[0]
    f_end = best_hist[-1]
    total_gain = f_end - f0
    conv_gen = len(best_hist) - 1
    if total_gain > 1e-6:
        thresh = f0 + 0.99 * total_gain
        for g_idx, val in enumerate(best_hist):
            if val >= thresh:
                conv_gen = g_idx
                break

    elapsed = time.perf_counter() - t0
    best_eval = problem.oracle_evaluate(best_x)
    return GAResult(
        config_name=config_name,
        params={
            "pop_size": pop_size,
            "generations": len(best_hist) - 1,
            "pm": pm,
            "pc": pc,
            "elitism_pct": elitism_pct,
            "use_memory": use_memory,
            "adaptive_pm": adaptive_pm,
            "adaptive_mu": adaptive_mu,
            "crossover_mode": crossover_mode,
        },
        seed=seed,
        best_assignment=best_x,
        best_eval=best_eval,
        best_history=best_hist,
        mean_history=mean_hist,
        std_history=std_hist,
        diversity_history=div_hist,
        feasible_ratio_final=float(np.mean(viol == 0)),
        convergence_gen=conv_gen,
        evals=evals,
        elapsed_sec=elapsed,
    )
