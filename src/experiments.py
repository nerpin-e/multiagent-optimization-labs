"""Оркестратор воспроизводимых экспериментов для всех 6 лабораторных работ."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.data_gen import compute_sha256, generate_dataset, load_config, load_dataset, save_dataset
from src.labs.lab1_auction import run_auction, run_greedy
from src.labs.lab2_metaheuristics import (
    estimate_mean_delta,
    random_feasible_init,
    run_simulated_annealing,
    run_tabu_search,
)
from src.labs.lab3_genetic import run_genetic_algorithm
from src.labs.lab4_swarm import (
    GSA,
    GWO,
    PSO,
    ContinuousACO,
    evaluate_parametric_greedy,
    make_benchmark_problems,
    make_folded_apartment_problem,
)
from src.labs.lab5_local_search import run_hybrid_ga, run_local_search
from src.labs.lab6_hyperheuristic import HEURISTIC_NAMES, run_hyperheuristic
from src.problem import ApartmentProblem, EvaluationResult


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(std, 4),
        "ci95": round(ci95, 4),
        "best": round(float(np.max(arr)), 4),
        "worst": round(float(np.min(arr)), 4),
    }


def _stats_min(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": std,
        "best": float(np.min(arr)),
        "worst": float(np.max(arr)),
        "success_1e4": round(float(np.mean(arr <= 1e-4)), 4),
    }


def _eval_dict(ev: EvaluationResult) -> dict[str, Any]:
    return {
        "fitness": ev.fitness,
        "weighted_score": ev.weighted_score,
        "strict_matches": ev.strict_matches,
        "partial_matches": ev.partial_matches,
        "unassigned": ev.unassigned,
        "quota_deviation": ev.quota_deviation,
        "quota_overshoot": ev.quota_overshoot,
        "duplicates": ev.duplicates,
        "invalid_assignments": ev.invalid_assignments,
        "violations": ev.violations,
        "feasible": ev.feasible,
    }


def summarize_eval_series(evals: list[EvaluationResult], times: list[float]) -> dict[str, Any]:
    """Сводная статистика серии прогонов."""
    fits = [e.fitness for e in evals]
    stricts = [float(e.strict_matches) for e in evals]
    qdevs = [e.quota_deviation for e in evals]
    viols = [float(e.violations) for e in evals]
    scores = [e.weighted_score for e in evals]
    unass = [float(e.unassigned) for e in evals]
    return {
        "runs": len(evals),
        "fitness": _stats(fits),
        "weighted_score": _stats(scores),
        "strict_matches": _stats(stricts),
        "quota_deviation": _stats(qdevs),
        "unassigned": _stats(unass),
        "violations_mean": round(float(np.mean(viols)), 4),
        "violations_max": int(max(viols)),
        "time_mean_sec": round(float(np.mean(times)), 4),
        "time_std_sec": round(float(np.std(times, ddof=1)) if len(times) > 1 else 0.0, 4),
    }


def save_json(data: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_datasets(config_path: str = "configs/var1.yaml", seed: int = 42) -> tuple[dict[str, Any], str]:
    """Сгенерировать (или перечитать и проверить) данные основного и усечённого вариантов."""
    cfg = load_config(config_path)
    ds = generate_dataset(cfg, seed_override=seed)
    out_main = Path("data/var1.json")
    sha_main = save_dataset(ds, out_main)

    # Усечённый вариант для ЛР 2 (полный перебор O(N*K)) и быстрой проверки на защите
    trunc_cfg_path = Path("configs/var1_truncated.yaml")
    if trunc_cfg_path.exists():
        ds_tr = generate_dataset(load_config(trunc_cfg_path), seed_override=seed)
        save_dataset(ds_tr, "data/var1_truncated.json")

    return ds, sha_main


# ---------------------------------------------------------------------------
# ЛР 1
# ---------------------------------------------------------------------------
def run_lab1(problem: ApartmentProblem, base_seed: int = 42, n_runs: int = 10, out_dir: str | Path = "results") -> dict[str, Any]:
    seeds = [base_seed + i for i in range(n_runs)]
    greedy = run_greedy(problem)

    methods_summary: dict[str, Any] = {
        "greedy": {
            "summary": summarize_eval_series([greedy.eval_res], [greedy.elapsed_sec]),
            "rounds": greedy.rounds,
            "messages_mean": greedy.messages,
            "eval": _eval_dict(greedy.eval_res),
        }
    }

    auctions_series: dict[str, Any] = {}
    for auc_type in ("first_price", "vickrey", "english"):
        evals: list[EvaluationResult] = []
        times: list[float] = []
        msgs: list[int] = []
        rounds_list: list[int] = []
        q_hists: list[list[float]] = []
        sample_log: list[dict[str, Any]] = []

        for idx, s in enumerate(seeds):
            res = run_auction(problem, auction_type=auc_type, seed=s, lambda_bid=0.035)
            evals.append(res.eval_res)
            times.append(res.elapsed_sec)
            msgs.append(res.messages)
            rounds_list.append(res.rounds)
            q_hists.append(res.history_quota_dev)
            if idx == 0:
                sample_log = res.sample_log

        methods_summary[f"auction_{auc_type}"] = {
            "summary": summarize_eval_series(evals, times),
            "rounds_mean": round(float(np.mean(rounds_list)), 1),
            "messages_mean": round(float(np.mean(msgs)), 1),
            "messages_std": round(float(np.std(msgs, ddof=1)), 1),
            "sample_log": sample_log,
            "quota_trajectories": q_hists,
        }
        auctions_series[auc_type] = evals

    # Анализ чувствительности к коэффициенту страха перерасхода lambda_bid
    lambda_grid = [0.0, 0.01, 0.02, 0.035, 0.06, 0.10, 0.15]
    sensitivity: list[dict[str, Any]] = []
    for auc_type in ("vickrey", "first_price"):
        for lam in lambda_grid:
            evs, ts = [], []
            for s in seeds[:5]:
                r = run_auction(problem, auction_type=auc_type, seed=s, lambda_bid=lam)
                evs.append(r.eval_res)
                ts.append(r.elapsed_sec)
            sm = summarize_eval_series(evs, ts)
            sensitivity.append(
                {
                    "auction_type": auc_type,
                    "lambda_bid": lam,
                    "fitness_mean": sm["fitness"]["mean"],
                    "fitness_std": sm["fitness"]["std"],
                    "strict_mean": sm["strict_matches"]["mean"],
                    "qdev_mean": sm["quota_deviation"]["mean"],
                    "unassigned_mean": sm["unassigned"]["mean"],
                }
            )

    out = {
        "lab": 1,
        "seeds": seeds,
        "methods": methods_summary,
        "sensitivity_lambda": sensitivity,
        "greedy_quota_trajectory": greedy.history_quota_dev,
    }
    save_json(out, Path(out_dir) / "lab1.json")
    return out


# ---------------------------------------------------------------------------
# ЛР 2
# ---------------------------------------------------------------------------
def run_lab2(
    problem: ApartmentProblem,
    problem_truncated: ApartmentProblem | None = None,
    base_seed: int = 42,
    n_runs: int = 10,
    out_dir: str | Path = "results",
) -> dict[str, Any]:
    seeds = [base_seed + i for i in range(n_runs)]
    scale_df = estimate_mean_delta(problem, seed=base_seed, samples=1000)
    # Общие случайные начальные точки (один seed -> одна стартовая точка для Tabu и SA!)
    init_points = {s: random_feasible_init(problem, s) for s in seeds}

    # 1. Tabu Search: подбор длины табу k in {5, 10, 20} (10000 итераций при candidate_size=16)
    tabu_grid: list[dict[str, Any]] = []
    tabu_trajectories: dict[str, Any] = {}
    for k in (5, 10, 20):
        evs, ts, hists, eval_counts = [], [], [], []
        for s in seeds:
            r = run_tabu_search(
                problem,
                seed=s,
                tabu_tenure=k,
                iters=10000,
                candidate_size=16,
                init_x=init_points[s],
                log_every=200,
            )
            evs.append(r.best_eval)
            ts.append(r.elapsed_sec)
            hists.append(r.best_history)
            eval_counts.append(r.evals)
        sm = summarize_eval_series(evs, ts)
        best_known = sm["fitness"]["best"]
        hit_rate = round(float(np.mean([e.fitness >= best_known - 0.5 for e in evs])), 2)
        tabu_grid.append(
            {
                "k": k,
                "iters": 10000,
                "evals_mean": int(np.mean(eval_counts)),
                "hit_rate_near_best": hit_rate,
                "summary": sm,
            }
        )
        tabu_trajectories[f"k={k}"] = hists

    # Дополнительно: Tabu с равным бюджетом 10 000 оценок (для честного сопоставления с SA 10 000 оценок)
    tabu_eq_evs, tabu_eq_ts, tabu_eq_hists = [], [], []
    for s in seeds:
        r = run_tabu_search(
            problem,
            seed=s,
            tabu_tenure=10,
            iters=10000,
            candidate_size=16,
            max_evals=10000,
            init_x=init_points[s],
            log_every=25,
        )
        tabu_eq_evs.append(r.best_eval)
        tabu_eq_ts.append(r.elapsed_sec)
        tabu_eq_hists.append(r.best_history)

    # 2. Simulated Annealing: сетка T0 in {10, 100, 1000} * scale x alpha in {0.90, 0.95, 0.99} + T0=1*scale + T0=1e6
    sa_grid: list[dict[str, Any]] = []
    sa_trajectories: dict[str, Any] = {}
    configs_sa: list[tuple[str, float, float, float | None]] = [
        ("T0=1x_a=0.99", 1.0, 0.99, None),
        ("T0=1x_a=0.95", 1.0, 0.95, None),
    ]
    for mult in (10.0, 100.0, 1000.0):
        for alpha in (0.90, 0.95, 0.99):
            configs_sa.append((f"T0={int(mult)}x_a={alpha:.2f}", mult, alpha, None))
    configs_sa.append(("T0=1e6_hot", 0.0, 0.99, 1e6))

    for label, mult, alpha, raw_t0 in configs_sa:
        evs, ts, hists, cur_hists = [], [], [], []
        for s in seeds:
            r = run_simulated_annealing(
                problem,
                seed=s,
                t0_mult=mult,
                alpha=alpha,
                iters=10000,
                cooling_stages=500,
                raw_t0=raw_t0,
                init_x=init_points[s],
                log_every=200,
                delta_scale=scale_df,
            )
            evs.append(r.best_eval)
            ts.append(r.elapsed_sec)
            hists.append(r.best_history)
            cur_hists.append(r.current_history)
        sm = summarize_eval_series(evs, ts)
        best_known = sm["fitness"]["best"]
        hit_rate = round(float(np.mean([e.fitness >= best_known - 0.5 for e in evs])), 2)
        sa_grid.append(
            {
                "label": label,
                "t0_mult": mult,
                "raw_t0": raw_t0,
                "T0_effective": round(raw_t0 if raw_t0 is not None else mult * scale_df, 2),
                "alpha": alpha,
                "iters": 10000,
                "hit_rate_near_best": hit_rate,
                "summary": sm,
            }
        )
        if label in {"T0=1x_a=0.99", "T0=10x_a=0.95", "T0=100x_a=0.95", "T0=1000x_a=0.99", "T0=1e6_hot"}:
            sa_trajectories[label] = {"best": hists, "current": cur_hists}

    # 3. Проверка полного перебора окрестности O(N*K) на усечённом фонде (§9.5)
    truncated_demo: dict[str, Any] = {}
    if problem_truncated is not None:
        tr_seeds = seeds[:5]
        tr_tabu_evs, tr_tabu_ts, tr_tabu_evals = [], [], []
        tr_sa_evs, tr_sa_ts = [], []
        tr_scale = estimate_mean_delta(problem_truncated, seed=base_seed, samples=500)
        for s in tr_seeds:
            x0_tr = random_feasible_init(problem_truncated, s)
            rt = run_tabu_search(
                problem_truncated,
                seed=s,
                tabu_tenure=10,
                iters=150,
                candidate_size=None,  # полный перебор окрестности O(N*K)
                init_x=x0_tr,
                log_every=10,
            )
            rs = run_simulated_annealing(
                problem_truncated,
                seed=s,
                t0_mult=1.0,
                alpha=0.99,
                iters=10000,
                init_x=x0_tr,
                delta_scale=tr_scale,
            )
            tr_tabu_evs.append(rt.best_eval)
            tr_tabu_ts.append(rt.elapsed_sec)
            tr_tabu_evals.append(rt.evals)
            tr_sa_evs.append(rs.best_eval)
            tr_sa_ts.append(rs.elapsed_sec)
        truncated_demo = {
            "tabu_full_neighborhood_150iters": {
                "summary": summarize_eval_series(tr_tabu_evs, tr_tabu_ts),
                "evals_mean": int(np.mean(tr_tabu_evals)),
            },
            "sa_10000iters": {"summary": summarize_eval_series(tr_sa_evs, tr_sa_ts)},
        }

    out = {
        "lab": 2,
        "scale_mean_abs_delta": round(scale_df, 4),
        "tabu_grid": tabu_grid,
        "tabu_equal_budget_10k": summarize_eval_series(tabu_eq_evs, tabu_eq_ts),
        "sa_grid": sa_grid,
        "tabu_trajectories": tabu_trajectories,
        "tabu_eq_trajectories": tabu_eq_hists,
        "sa_trajectories": sa_trajectories,
        "truncated_demo": truncated_demo,
    }
    save_json(out, Path(out_dir) / "lab2.json")
    return out


# ---------------------------------------------------------------------------
# ЛР 3
# ---------------------------------------------------------------------------
def run_lab3(problem: ApartmentProblem, base_seed: int = 42, n_runs: int = 10, out_dir: str | Path = "results") -> dict[str, Any]:
    seeds = [base_seed + i for i in range(n_runs)]

    def _run_series(name: str, **kwargs: Any) -> dict[str, Any]:
        evs, ts, convs, feas_r = [], [], [], []
        best_h, mean_h, std_h, div_h = [], [], [], []
        for s in seeds:
            r = run_genetic_algorithm(problem, seed=s, config_name=name, **kwargs)
            evs.append(r.best_eval)
            ts.append(r.elapsed_sec)
            convs.append(float(r.convergence_gen))
            feas_r.append(r.feasible_ratio_final)
            best_h.append(r.best_history)
            mean_h.append(r.mean_history)
            std_h.append(r.std_history)
            div_h.append(r.diversity_history)
        sm = summarize_eval_series(evs, ts)
        sm["convergence_gen_mean"] = round(float(np.mean(convs)), 1)
        sm["feasible_ratio_mean"] = round(float(np.mean(feas_r)), 4)
        return {
            "config_name": name,
            "params": kwargs,
            "summary": sm,
            "best_histories": best_h,
            "mean_histories": mean_h,
            "std_histories": std_h,
            "div_histories": div_h,
        }

    # 3A-1: Размер популяции {30, 60, 120, 240} при фиксированном бюджете поколений 150
    exp_3a1 = []
    for pop_sz in (30, 60, 120, 240):
        exp_3a1.append(
            _run_series(f"pop={pop_sz}", pop_size=pop_sz, generations=150, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=True)
        )

    # 3A-2: Вероятности мутации и скрещивания pm in {0.01, 0.05, 0.15} x pc in {0.6, 0.9}
    exp_3a2 = []
    for pc in (0.6, 0.9):
        for pm in (0.01, 0.05, 0.15):
            exp_3a2.append(
                _run_series(f"pm={pm}_pc={pc}", pop_size=60, generations=200, pm=pm, pc=pc, elitism_pct=0.05, use_memory=True)
            )

    # 3A-3: Элитизм {0, 1, 5 %}
    exp_3a3 = []
    for el in (0.0, 0.01, 0.05):
        exp_3a3.append(
            _run_series(f"elitism={int(el*100)}%", pop_size=60, generations=200, pm=0.01, pc=0.85, elitism_pct=el, use_memory=False)
        )

    # 3A-4 + Абляция (§3.5.10, при равном бюджете ~20 000 оценок = 333 поколения на pop=60)
    exp_3a4 = [
        _run_series("base_no_memory", pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=False),
        _run_series("genetic_memory", pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=True),
        _run_series("memory+adapt_pm", pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=True, adaptive_pm=True),
        _run_series("memory+adapt_mu", pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=True, adaptive_mu=True),
        _run_series("ablation_no_elitism", pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.0, use_memory=False),
        _run_series("ablation_no_crossover", pop_size=60, generations=333, pm=0.01, pc=0.0, elitism_pct=0.05, use_memory=True, crossover_mode="none"),
        _run_series("naive_single_point", pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=False, crossover_mode="single_point", preserve_mutation_feasibility=False),
    ]

    # Для компактности JSON убираем полные траектории у мелких подсеток, оставляя их для 3A-4 и 3A-1
    for item in exp_3a2 + exp_3a3:
        item.pop("best_histories", None)
        item.pop("mean_histories", None)
        item.pop("std_histories", None)
        item.pop("div_histories", None)

    out = {
        "lab": 3,
        "seeds": seeds,
        "exp_3a1_pop_size": exp_3a1,
        "exp_3a2_operators": exp_3a2,
        "exp_3a3_elitism": exp_3a3,
        "exp_3a4_memory_ablation": exp_3a4,
    }
    save_json(out, Path(out_dir) / "lab3.json")
    return out


# ---------------------------------------------------------------------------
# ЛР 4
# ---------------------------------------------------------------------------
def run_lab4(problem: ApartmentProblem, base_seed: int = 42, n_bench_runs: int = 30, n_fold_runs: int = 10, out_dir: str | Path = "results") -> dict[str, Any]:
    bench_problems = make_benchmark_problems(dim=10)
    bench_seeds = [base_seed + i for i in range(n_bench_runs)]

    algo_specs = [
        ("PSO", PSO, {"topology": "global"}),
        ("PSO-Ring", PSO, {"topology": "ring"}),
        ("ACO", ContinuousACO, {"levels": 50}),
        ("GWO", GWO, {}),
        ("GSA", GSA, {}),
    ]

    benchmark_results: list[dict[str, Any]] = []
    benchmark_curves: dict[str, dict[str, Any]] = {}

    for prob in bench_problems:
        benchmark_curves[prob.name] = {}
        for algo_name, cls, kw in algo_specs:
            vals: list[float] = []
            times: list[float] = []
            hists: list[list[float]] = []
            evals_used = 0
            for s in bench_seeds:
                opt = cls(prob, pop=30, iters=10000, seed=s, log_every=50, **kw)
                _, bf, hist = opt.run()
                vals.append(bf)
                times.append(opt.elapsed_sec)
                hists.append(hist)
                evals_used = opt.evals
            st = _stats_min(vals)
            benchmark_results.append(
                {
                    "algorithm": algo_name,
                    "function": prob.name,
                    "dim": prob.dim,
                    "pop": 30,
                    "iters": 10000,
                    "evals_per_run": evals_used,
                    "runs": n_bench_runs,
                    "mean": st["mean"],
                    "median": st["median"],
                    "std": st["std"],
                    "best": st["best"],
                    "success_1e4": st["success_1e4"],
                    "time_mean_sec": round(float(np.mean(times)), 4),
                }
            )
            benchmark_curves[prob.name][algo_name] = hists

    # Часть 4: Свёрнутая квартирная задача (оптимизация гиперпараметров конструктивного решателя)
    folded_prob = make_folded_apartment_problem(problem)
    fold_seeds = [base_seed + i for i in range(n_fold_runs)]
    folded_results: list[dict[str, Any]] = []
    folded_curves: dict[str, Any] = {}

    for algo_name, cls, kw in algo_specs:
        evs, ts, thetas, curves = [], [], [], []
        for s in fold_seeds:
            opt = cls(folded_prob, pop=20, iters=60, seed=s, log_every=2, **kw)
            bx, _, hist = opt.run()
            _, res_apt = evaluate_parametric_greedy(problem, bx)
            evs.append(res_apt.eval_res)
            ts.append(opt.elapsed_sec)
            thetas.append([round(float(v), 4) for v in bx])
            # Инвертируем loss в fitness для графика роста качества
            curves.append([-float(v) for v in hist])
        sm = summarize_eval_series(evs, ts)
        best_run_idx = int(np.argmax([e.fitness for e in evs]))
        folded_results.append(
            {
                "algorithm": algo_name,
                "runs": n_fold_runs,
                "pop": 20,
                "iters": 60,
                "evals_per_run": 1200,
                "best_theta": thetas[best_run_idx],
                "summary": sm,
            }
        )
        folded_curves[algo_name] = curves

    out = {
        "lab": 4,
        "bench_runs": n_bench_runs,
        "fold_runs": n_fold_runs,
        "benchmarks": benchmark_results,
        "benchmark_curves": benchmark_curves,
        "folded_apartments": folded_results,
        "folded_curves": folded_curves,
    }
    save_json(out, Path(out_dir) / "lab4.json")
    return out


# ---------------------------------------------------------------------------
# ЛР 5
# ---------------------------------------------------------------------------
def run_lab5(problem: ApartmentProblem, base_seed: int = 42, n_runs: int = 10, out_dir: str | Path = "results") -> dict[str, Any]:
    seeds = [base_seed + i for i in range(n_runs)]

    # 1. Локальная полировка лучших решений из ЛР 2 (SA) и ЛР 3 (GA)
    polish_results: list[dict[str, Any]] = []
    for source in ("SA", "GA"):
        for strat in ("best", "first", "stochastic", "vns"):
            f_befores, f_afters, gains, imps, worsens = [], [], [], [], []
            eval_ts, search_ts, tot_ts, eval_cnts = [], [], [], []
            evs_after: list[EvaluationResult] = []
            for s in seeds:
                if source == "SA":
                    base_res = run_simulated_annealing(problem, seed=s, t0_mult=1.0, alpha=0.99, iters=10000)
                    x0 = base_res.best_assignment
                else:
                    base_res = run_genetic_algorithm(
                        problem, seed=s, pop_size=60, generations=250, pm=0.01, elitism_pct=0.05, use_memory=True
                    )
                    x0 = base_res.best_assignment
                ls = run_local_search(problem, x0, strategy=strat, seed=s, max_evals=15000)
                f_befores.append(ls.f_before)
                f_afters.append(ls.f_after)
                gains.append(ls.gain)
                imps.append(float(ls.improvements))
                worsens.append(ls.worsening_count)
                eval_ts.append(ls.eval_time_sec)
                search_ts.append(ls.search_time_sec)
                tot_ts.append(ls.total_time_sec)
                eval_cnts.append(float(ls.evals))
                evs_after.append(ls.eval_after)

            sm = summarize_eval_series(evs_after, tot_ts)
            polish_results.append(
                {
                    "source": source,
                    "strategy": strat,
                    "f_before_mean": round(float(np.mean(f_befores)), 4),
                    "f_after_mean": round(float(np.mean(f_afters)), 4),
                    "gain_mean": round(float(np.mean(gains)), 4),
                    "gain_std": round(float(np.std(gains, ddof=1)), 4),
                    "improvements_mean": round(float(np.mean(imps)), 2),
                    "worsening_total": int(sum(worsens)),
                    "evals_mean": int(np.mean(eval_cnts)),
                    "eval_time_mean_sec": round(float(np.mean(eval_ts)), 4),
                    "search_time_mean_sec": round(float(np.mean(search_ts)), 4),
                    "summary": sm,
                }
            )

    # 2. Сравнение схем встраивания локального поиска в ГА (при равном бюджете 20 000 оценок)
    hybrid_schemes: list[dict[str, Any]] = []
    hybrid_curves: dict[str, Any] = {}
    for mode, strat in [
        ("none", "stochastic"),
        ("post", "stochastic"),
        ("memetic", "stochastic"),
        ("vns_stagnation", "vns"),
    ]:
        evs, tot_ts, eval_ts, search_ts, ls_calls_l, ls_imps_l, hists = [], [], [], [], [], [], []
        for s in seeds:
            hr = run_hybrid_ga(
                problem,
                seed=s,
                mode=mode,
                ls_strategy=strat,
                pop_size=50,
                generations=350,
                pm=0.01,
                elitism_pct=0.05,
                memetic_period=100,
                stagnation_limit=25,
                ls_budget=2000,
                max_evals=20000,
            )
            evs.append(hr.best_eval)
            tot_ts.append(hr.total_time_sec)
            eval_ts.append(hr.eval_time_sec)
            search_ts.append(hr.search_time_sec)
            ls_calls_l.append(float(hr.ls_calls))
            ls_imps_l.append(float(hr.ls_improvements))
            hists.append(hr.best_history)
        sm = summarize_eval_series(evs, tot_ts)
        key = f"{mode}_{strat}"
        hybrid_schemes.append(
            {
                "scheme": key,
                "mode": mode,
                "ls_strategy": strat,
                "ls_calls_mean": round(float(np.mean(ls_calls_l)), 2),
                "ls_improvements_mean": round(float(np.mean(ls_imps_l)), 2),
                "eval_time_mean_sec": round(float(np.mean(eval_ts)), 4),
                "search_time_mean_sec": round(float(np.mean(search_ts)), 4),
                "summary": sm,
            }
        )
        hybrid_curves[key] = hists

    out = {
        "lab": 5,
        "seeds": seeds,
        "polish_comparisons": polish_results,
        "hybrid_schemes": hybrid_schemes,
        "hybrid_curves": hybrid_curves,
    }
    save_json(out, Path(out_dir) / "lab5.json")
    return out


# ---------------------------------------------------------------------------
# ЛР 6 и Сводный раздел §9
# ---------------------------------------------------------------------------
def run_lab6_and_summary(problem: ApartmentProblem, base_seed: int = 42, n_runs: int = 10, out_dir: str | Path = "results") -> dict[str, Any]:
    seeds = [base_seed + i for i in range(n_runs)]

    # 1. Гиперэвристики при бюджете 20 000 оценок и шаге 50
    policies: list[dict[str, Any]] = []
    sample_ucb_choices: list[str] = []
    sample_ucb_evals: list[int] = []
    sample_ucb_f: list[float] = []
    policy_curves: dict[str, Any] = {}

    for pol in ("ucb", "rate_greedy", "uniform"):
        evs, ts, arb_ts, h_ts = [], [], [], []
        budgets_acc = {h: [] for h in HEURISTIC_NAMES}
        gains_acc = {h: [] for h in HEURISTIC_NAMES}
        calls_acc = {h: [] for h in HEURISTIC_NAMES}
        f_curves: list[list[float]] = []
        e_curves: list[list[int]] = []

        for idx, s in enumerate(seeds):
            r = run_hyperheuristic(problem, seed=s, policy=pol, total_budget=20000, chunk_size=50, ucb_c=0.04)
            evs.append(r.best_eval)
            ts.append(r.total_time_sec)
            arb_ts.append(r.arbiter_time_sec)
            h_ts.append(r.heuristics_time_sec)
            f_curves.append(r.best_history)
            e_curves.append(r.evals_history)
            for h in HEURISTIC_NAMES:
                budgets_acc[h].append(float(r.budget_by_heuristic[h]))
                gains_acc[h].append(float(r.gain_by_heuristic[h]))
                calls_acc[h].append(float(r.calls_by_heuristic[h]))
            if pol == "ucb" and idx == 0:
                sample_ucb_choices = r.choice_history
                sample_ucb_evals = r.evals_history
                sample_ucb_f = r.best_history

        budget_table = [
            {
                "heuristic": h,
                "calls_mean": round(float(np.mean(calls_acc[h])), 1),
                "budget_mean": round(float(np.mean(budgets_acc[h])), 1),
                "budget_share_pct": round(100.0 * float(np.mean(budgets_acc[h])) / 20000.0, 1),
                "gain_mean": round(float(np.mean(gains_acc[h])), 3),
            }
            for h in HEURISTIC_NAMES
        ]
        policies.append(
            {
                "policy": pol,
                "summary": summarize_eval_series(evs, ts),
                "arbiter_time_mean_sec": round(float(np.mean(arb_ts)), 4),
                "heuristics_time_mean_sec": round(float(np.mean(h_ts)), 4),
                "budget_table": budget_table,
            }
        )
        policy_curves[pol] = {"f": f_curves, "evals": e_curves}

    # Анализ чувствительности UCB к параметру ucb_c и короткий бюджет (10 итераций / 500 оценок)
    ucb_sensitivity: list[dict[str, Any]] = []
    for c_val in (0.015, 0.04, 0.15, 0.40):
        evs, ts = [], []
        for s in seeds[:5]:
            r = run_hyperheuristic(problem, seed=s, policy="ucb", total_budget=20000, chunk_size=50, ucb_c=c_val)
            evs.append(r.best_eval)
            ts.append(r.total_time_sec)
        sm = summarize_eval_series(evs, ts)
        ucb_sensitivity.append({"ucb_c": c_val, "summary": sm})

    short_budget_evs = [
        run_hyperheuristic(problem, seed=s, policy="ucb", total_budget=500, chunk_size=50, ucb_c=0.04).best_eval
        for s in seeds[:5]
    ]
    short_budget_summary = summarize_eval_series(short_budget_evs, [0.05] * 5)

    # 2. СВОДНАЯ ТАБЛИЦА §9: все методы на одних данных var1.json при бюджете 20 000 оценок
    summary_methods: list[dict[str, Any]] = []

    # 2.1 Жадный базовый (ЛР 1)
    g_res = run_greedy(problem)
    summary_methods.append(
        {"method": "Жадный (базовый, ЛР 1)", "budget": "256 (1 проход)", "summary": summarize_eval_series([g_res.eval_res], [g_res.elapsed_sec])}
    )

    # 2.2 Аукционы (ЛР 1)
    for auc_label, auc_key in [
        ("Аукцион 1-й цены (ЛР 1)", "first_price"),
        ("Аукцион Викри (ЛР 1)", "vickrey"),
        ("Английский аукцион (ЛР 1)", "english"),
    ]:
        evs, ts = [], []
        for s in seeds:
            r = run_auction(problem, auction_type=auc_key, seed=s, lambda_bid=0.035)
            evs.append(r.eval_res)
            ts.append(r.elapsed_sec)
        summary_methods.append({"method": auc_label, "budget": "~386 раундов", "summary": summarize_eval_series(evs, ts)})

    # 2.3 Tabu Search и SA при бюджете ровно 20 000 оценок (ЛР 2)
    scale_df = estimate_mean_delta(problem, seed=base_seed, samples=1000)
    t_evs, t_ts, sa_evs, sa_ts = [], [], [], []
    for s in seeds:
        x0 = random_feasible_init(problem, s)
        rt = run_tabu_search(problem, seed=s, tabu_tenure=10, iters=10000, candidate_size=16, max_evals=20000, init_x=x0)
        rs = run_simulated_annealing(problem, seed=s, t0_mult=1.0, alpha=0.99, iters=20000, cooling_stages=500, init_x=x0, delta_scale=scale_df)
        t_evs.append(rt.best_eval); t_ts.append(rt.elapsed_sec)
        sa_evs.append(rs.best_eval); sa_ts.append(rs.elapsed_sec)
    summary_methods.append({"method": "Поиск с запретами Tabu k=10 (ЛР 2)", "budget": "20 000 оценок", "summary": summarize_eval_series(t_evs, t_ts)})
    summary_methods.append({"method": "Имитация отжига SA T0=1x, a=0.99 (ЛР 2)", "budget": "20 000 оценок", "summary": summarize_eval_series(sa_evs, sa_ts)})

    # 2.4 ГА + генетическая память (ЛР 3, 20 000 оценок)
    ga_evs, ga_ts = [], []
    for s in seeds:
        rg = run_genetic_algorithm(problem, seed=s, pop_size=60, generations=333, pm=0.01, pc=0.85, elitism_pct=0.05, use_memory=True, max_evals=20000)
        ga_evs.append(rg.best_eval); ga_ts.append(rg.elapsed_sec)
    summary_methods.append({"method": "ГА + генетическая память (ЛР 3)", "budget": "20 000 оценок", "summary": summarize_eval_series(ga_evs, ga_ts)})

    # 2.5 Роевая настройка параметров конструктора PSO (ЛР 4)
    fp = make_folded_apartment_problem(problem)
    pso_evs, pso_ts = [], []
    for s in seeds:
        opt = PSO(fp, pop=20, iters=60, seed=s, log_every=10)
        bx, _, _ = opt.run()
        _, res_apt = evaluate_parametric_greedy(problem, bx)
        pso_evs.append(res_apt.eval_res); pso_ts.append(opt.elapsed_sec)
    summary_methods.append({"method": "PSO-настройка конструктора (ЛР 4)", "budget": "1 200 прогонов 5D", "summary": summarize_eval_series(pso_evs, pso_ts)})

    # 2.6 Гибрид ГА + ЛП (ЛР 5, 20 000 оценок)
    hyb_evs, hyb_ts = [], []
    for s in seeds:
        rh = run_hybrid_ga(problem, seed=s, mode="post", ls_strategy="stochastic", pop_size=50, generations=350, pm=0.01, ls_budget=2000, max_evals=20000)
        hyb_evs.append(rh.best_eval); hyb_ts.append(rh.total_time_sec)
    summary_methods.append({"method": "Гибрид ГА + ЛП (пост, ЛР 5)", "budget": "20 000 оценок", "summary": summarize_eval_series(hyb_evs, hyb_ts)})

    # 2.7 Гиперэвристика UCB и Равномерный портфель (ЛР 6, 20 000 оценок)
    for pol_entry in policies:
        if pol_entry["policy"] == "ucb":
            summary_methods.append({"method": "Гиперэвристика UCB (ЛР 6)", "budget": "20 000 оценок", "summary": pol_entry["summary"]})
        elif pol_entry["policy"] == "rate_greedy":
            summary_methods.append({"method": "Гиперэвристика по скорости (ЛР 6)", "budget": "20 000 оценок", "summary": pol_entry["summary"]})
        elif pol_entry["policy"] == "uniform":
            summary_methods.append({"method": "Портфель без обратной связи (ЛР 6)", "budget": "20 000 оценок", "summary": pol_entry["summary"]})

    out = {
        "lab": 6,
        "seeds": seeds,
        "policies": policies,
        "ucb_sensitivity": ucb_sensitivity,
        "short_budget_demo": short_budget_summary,
        "sample_ucb_trace": {
            "choices": sample_ucb_choices,
            "evals": sample_ucb_evals,
            "best_f": sample_ucb_f,
        },
        "policy_curves": policy_curves,
        "summary_section9": summary_methods,
    }
    save_json(out, Path(out_dir) / "lab6_summary.json")
    return out
