"""Единая точка входа запуска курса лабораторных работ 1–6 (§6.3, §7.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data_gen import compute_sha256, generate_dataset, load_config, load_dataset, save_dataset
from src.experiments import (
    ensure_datasets,
    run_lab1,
    run_lab2,
    run_lab3,
    run_lab4,
    run_lab5,
    run_lab6_and_summary,
)
from src.plotting import (
    plot_lab1,
    plot_lab2,
    plot_lab3,
    plot_lab4_benchmarks,
    plot_lab4_folded,
    plot_lab5,
    plot_lab6,
    plot_section9_summary,
)
from src.problem import ApartmentProblem


def _load_or_build_dataset(config_path: str, seed: int) -> tuple[dict, str]:
    cfg = load_config(config_path)
    variant = cfg.get("variant", 1)
    data_path = Path(f"data/var{variant}.json")
    if data_path.exists():
        ds = load_dataset(data_path)
        if ds["meta"]["seed"] == seed:
            return ds, compute_sha256(data_path)
    ds = generate_dataset(cfg, seed_override=seed)
    sha = save_dataset(ds, data_path)
    return ds, sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m run",
        description="Сквозной запуск лабораторных работ 1–6 (СПбГЭТУ «ЛЭТИ», Трек A).",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="run",
        choices=["run", "make-data"],
        help="Режим: run (запуск ЛР) или make-data (детерминированная генерация данных).",
    )
    parser.add_argument("--lab", type=str, default="all", help="Номер ЛР (1..6) или 'all'.")
    parser.add_argument("--seed", type=int, default=42, help="Фиксированный seed генерации и серии.")
    parser.add_argument("--config", type=str, default="configs/var1.yaml", help="Путь к YAML-конфигурации.")
    parser.add_argument("--runs", type=int, default=10, help="Число прогонов в серии (по умолчанию 10).")
    parser.add_argument("--bench-runs", type=int, default=30, help="Число прогонов бенчмарков ЛР 4 (30).")
    parser.add_argument("--truncated", action="store_true", help="Быстрый запуск на усечённой конфигурации.")
    parser.add_argument("--no-plots", action="store_true", help="Пропустить генерацию графиков.")

    args = parser.parse_args(argv)
    config_path = "configs/var1_truncated.yaml" if args.truncated else args.config

    if args.action == "make-data":
        ds, sha = ensure_datasets(config_path=config_path, seed=args.seed)
        print(f"[make-data] Вариант={ds['meta']['variant']} | квартир={ds['meta']['total_flats']} | владельцев={ds['meta']['owners_count']} | sha256={sha}")
        return 0

    ds, sha = _load_or_build_dataset(config_path, args.seed)
    problem = ApartmentProblem(ds)
    print(f"[run] Вариант={ds['meta']['variant']}, seed={args.seed}, sha256={sha[:16]}...")

    res_dir = "results/truncated" if args.truncated else "results"
    fig_dir = "figures/truncated" if args.truncated else "figures"
    labs_to_run = ["1", "2", "3", "4", "5", "6"] if args.lab == "all" else [args.lab]

    if "1" in labs_to_run:
        r1 = run_lab1(problem, base_seed=args.seed, n_runs=args.runs, out_dir=res_dir)
        if not args.no_plots:
            plot_lab1(r1, out_dir=fig_dir)
        g_ev = r1["methods"]["greedy"]["eval"]
        v_sm = r1["methods"]["auction_vickrey"]["summary"]
        print(
            f"[ЛР 1] Жадный: φ={g_ev['fitness']:.2f} (хотелки={g_ev['strict_matches']}, квоты={g_ev['quota_deviation']} м²) | "
            f"Викри: φ={v_sm['fitness']['mean']:.2f}±{v_sm['fitness']['std']:.2f} (квоты={v_sm['quota_deviation']['mean']:.1f} м²)"
        )

    if "2" in labs_to_run:
        prob_tr = None
        tr_cfg = Path("configs/var1_truncated.yaml")
        if not args.truncated and tr_cfg.exists():
            ds_tr, _ = _load_or_build_dataset(str(tr_cfg), args.seed)
            prob_tr = ApartmentProblem(ds_tr)
        r2 = run_lab2(problem, problem_truncated=prob_tr, base_seed=args.seed, n_runs=args.runs, out_dir=res_dir)
        if not args.no_plots:
            plot_lab2(r2, out_dir=fig_dir)
        t_best = max(r2["tabu_grid"], key=lambda x: x["summary"]["fitness"]["mean"])
        sa_best = max(r2["sa_grid"], key=lambda x: x["summary"]["fitness"]["mean"])
        print(
            f"[ЛР 2] Tabu(k={t_best['k']}): φ={t_best['summary']['fitness']['mean']:.2f}±{t_best['summary']['fitness']['std']:.2f} | "
            f"SA({sa_best['label']}): φ={sa_best['summary']['fitness']['mean']:.2f}±{sa_best['summary']['fitness']['std']:.2f}"
        )

    if "3" in labs_to_run:
        r3 = run_lab3(problem, base_seed=args.seed, n_runs=args.runs, out_dir=res_dir)
        if not args.no_plots:
            plot_lab3(r3, out_dir=fig_dir)
        mem = next(x for x in r3["exp_3a4_memory_ablation"] if x["config_name"] == "genetic_memory")
        print(
            f"[ЛР 3] ГА+память: φ={mem['summary']['fitness']['mean']:.2f}±{mem['summary']['fitness']['std']:.2f}, "
            f"хотелки={mem['summary']['strict_matches']['mean']:.1f}, доп.={mem['summary']['feasible_ratio_mean']:.2f}"
        )

    if "4" in labs_to_run:
        r4 = run_lab4(problem, base_seed=args.seed, n_bench_runs=args.bench_runs, n_fold_runs=args.runs, out_dir=res_dir)
        if not args.no_plots:
            plot_lab4_benchmarks(r4, out_dir=fig_dir)
            from src.labs.lab1_auction import run_greedy

            gf = run_greedy(problem).eval_res.fitness
            plot_lab4_folded(r4, greedy_f=gf, out_dir=fig_dir)
        pso_fold = next(x for x in r4["folded_apartments"] if x["algorithm"] == "PSO")
        print(
            f"[ЛР 4] Бенчмарки ({args.bench_runs} прогонов) готовы | "
            f"Свёрнутая задача PSO: φ={pso_fold['summary']['fitness']['mean']:.2f}±{pso_fold['summary']['fitness']['std']:.2f}"
        )

    if "5" in labs_to_run:
        r5 = run_lab5(problem, base_seed=args.seed, n_runs=args.runs, out_dir=res_dir)
        if not args.no_plots:
            plot_lab5(r5, out_dir=fig_dir)
        post = next(x for x in r5["hybrid_schemes"] if x["mode"] == "post")
        print(
            f"[ЛР 5] Гибрид ГА+ЛП(post): φ={post['summary']['fitness']['mean']:.2f}±{post['summary']['fitness']['std']:.2f}, "
            f"откл.квот={post['summary']['quota_deviation']['mean']:.1f} м²"
        )

    if "6" in labs_to_run:
        r6 = run_lab6_and_summary(problem, base_seed=args.seed, n_runs=args.runs, out_dir=res_dir)
        if not args.no_plots:
            plot_lab6(r6, out_dir=fig_dir)
            plot_section9_summary(r6, out_dir=fig_dir)
        ucb = next(x for x in r6["policies"] if x["policy"] == "ucb")
        print(
            f"[ЛР 6] Гиперэвристика UCB: φ={ucb['summary']['fitness']['mean']:.2f}±{ucb['summary']['fitness']['std']:.2f}, "
            f"откл.квот={ucb['summary']['quota_deviation']['mean']:.1f} м², нарушений={ucb['summary']['violations_max']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
