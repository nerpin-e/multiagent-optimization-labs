"""Набор автотестов корректности математической модели, оракула и алгоритмов ЛР 1–6."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_gen import compute_sha256, generate_dataset, load_config, save_dataset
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
    Problem,
    f_rastrigin,
    f_rosenbrock,
    f_sphere,
    make_folded_apartment_problem,
)
from src.labs.lab5_local_search import run_hybrid_ga, run_local_search
from src.labs.lab6_hyperheuristic import run_hyperheuristic
from src.problem import ApartmentProblem


@pytest.fixture(scope="module")
def var1_problem() -> ApartmentProblem:
    cfg = load_config("configs/var1.yaml")
    ds = generate_dataset(cfg, seed_override=42)
    return ApartmentProblem(ds)


def test_dataset_invariants_and_determinism(tmp_path) -> None:
    cfg = load_config("configs/var1.yaml")
    ds1 = generate_dataset(cfg, seed_override=42)
    ds2 = generate_dataset(cfg, seed_override=42)

    assert ds1["meta"]["total_flats"] == 385
    assert ds1["meta"]["owners_count"] == 256
    assert ds1["meta"]["total_fund_area"] == 3 * 3971 + 4 * 4521
    assert ds1["meta"]["sum_commission_plan"] > ds1["meta"]["distributed_flats_target"]
    assert all(f["floor"] >= 2 for f in ds1["fund"])

    p1 = tmp_path / "d1.json"
    p2 = tmp_path / "d2.json"
    h1 = save_dataset(ds1, p1)
    h2 = save_dataset(ds2, p2)
    assert h1 == h2
    assert compute_sha256(p1) == h1


def test_incremental_delta_exactness(var1_problem: ApartmentProblem) -> None:
    rng = np.random.default_rng(123)
    x0 = random_feasible_init(var1_problem, seed=42)
    st = var1_problem.create_state(x0)

    # Проверка совпадения инкрементального delta_move и delta_swap с полным оракулом
    for _ in range(150):
        if rng.random() < 0.5:
            i = int(rng.integers(0, var1_problem.n_owners))
            pool = var1_problem.admissible_all[i]
            nf = -1 if not pool else int(pool[int(rng.integers(0, len(pool)))])
            df = st.delta_move(i, nf)
            before = st.fitness
            st.apply_move(i, nf)
            oracle = var1_problem.oracle_evaluate(st.x)
            assert np.isclose(st.fitness, before + df, atol=1e-6)
            assert np.isclose(st.fitness, oracle.fitness, atol=1e-5)
            assert st.violations == oracle.violations
        else:
            i = int(rng.integers(0, var1_problem.n_owners))
            j = int(rng.integers(0, var1_problem.n_owners))
            df = st.delta_swap(i, j)
            before = st.fitness
            st.apply_swap(i, j)
            oracle = var1_problem.oracle_evaluate(st.x)
            assert np.isclose(st.fitness, before + df, atol=1e-6)
            assert np.isclose(st.fitness, oracle.fitness, atol=1e-5)
            assert st.violations == oracle.violations


def test_lab1_greedy_baseline_and_auctions(var1_problem: ApartmentProblem) -> None:
    greedy = run_greedy(var1_problem)
    assert greedy.eval_res.feasible
    assert greedy.eval_res.violations == 0
    # Калибровочное требование Приложения 5 (§18.4): не менее 190 удовлетворённых хотелок
    assert greedy.eval_res.strict_matches >= 190

    for auc_type in ("english", "first_price", "vickrey"):
        res = run_auction(var1_problem, auction_type=auc_type, seed=42)
        assert res.eval_res.feasible
        assert res.eval_res.duplicates == 0
        assert res.rounds > 1
        assert res.messages >= res.rounds
        assert res.eval_res.quota_deviation < greedy.eval_res.quota_deviation


def test_lab2_tabu_and_sa(var1_problem: ApartmentProblem) -> None:
    scale = estimate_mean_delta(var1_problem, seed=42, samples=300)
    assert scale > 0.0
    tabu = run_tabu_search(var1_problem, seed=42, tabu_tenure=10, iters=300, candidate_size=20)
    sa = run_simulated_annealing(var1_problem, seed=42, t0_mult=10.0, alpha=0.95, iters=1000, delta_scale=scale)
    assert tabu.best_eval.feasible
    assert sa.best_eval.feasible
    assert len(tabu.best_history) > 1
    assert len(sa.best_history) > 1


def test_lab3_ga_matrix_and_memory(var1_problem: ApartmentProblem) -> None:
    ga = run_genetic_algorithm(
        var1_problem,
        seed=42,
        pop_size=20,
        generations=25,
        pm=0.015,
        elitism_pct=0.05,
        use_memory=True,
    )
    assert ga.best_eval.feasible
    assert ga.best_eval.violations == 0
    assert ga.feasible_ratio_final > 0.8
    assert ga.best_history[-1] >= ga.best_history[0]


def test_lab4_benchmark_functions_and_swarms(var1_problem: ApartmentProblem) -> None:
    d = 10
    assert f_sphere(np.zeros(d)) == 0.0
    assert f_rastrigin(np.zeros(d)) == 0.0
    assert f_rosenbrock(np.ones(d)) == 0.0

    sphere = Problem(dim=5, lb=-5.12, ub=5.12, f=f_sphere, f_batch=f_sphere, name="Sphere")
    for cls in (PSO, ContinuousACO, GWO, GSA):
        opt = cls(sphere, pop=20, iters=200, seed=42)
        bx, bf, hist = opt.run()
        assert bx.shape == (5,)
        assert bf < 5.0
        assert len(hist) > 1

    fp = make_folded_apartment_problem(var1_problem)
    pso_fold = PSO(fp, pop=8, iters=5, seed=42, log_every=1)
    bx, bf, _ = pso_fold.run()
    assert bx.shape == (5,)
    assert bf < 0.0


def test_lab5_local_search_non_worsening(var1_problem: ApartmentProblem) -> None:
    x0 = random_feasible_init(var1_problem, seed=42)
    for strat in ("best", "first", "stochastic", "vns"):
        ls = run_local_search(var1_problem, x0, strategy=strat, seed=42, max_evals=1500)
        assert ls.eval_after.feasible
        assert ls.worsening_count == 0
        assert ls.f_after >= ls.f_before - 1e-9

    hyb = run_hybrid_ga(var1_problem, seed=42, mode="vns_stagnation", pop_size=20, generations=20, ls_budget=500)
    assert hyb.best_eval.feasible


def test_lab6_hyperheuristic(var1_problem: ApartmentProblem) -> None:
    res = run_hyperheuristic(var1_problem, seed=42, policy="ucb", total_budget=1500, chunk_size=100)
    assert res.best_eval.feasible
    assert sum(res.budget_by_heuristic.values()) >= 1400
    assert len(res.choice_history) >= 5
