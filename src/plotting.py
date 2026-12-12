"""Генерация графиков в соответствии с требованиями §7.4 и §14.2 методического пособия."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from src.labs.lab6_hyperheuristic import HEURISTIC_NAMES

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)


def _pad_or_stack(curves: list[list[float]]) -> np.ndarray:
    """Выровнять траектории разной длины (продлением последнего значения) в 2D-массив."""
    max_len = max(len(c) for c in curves)
    arr = np.zeros((len(curves), max_len), dtype=np.float64)
    for i, c in enumerate(curves):
        arr[i, : len(c)] = c
        if len(c) < max_len:
            arr[i, len(c) :] = c[-1]
    return arr


def plot_lab1(data: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """График ЛР 1: динамика отклонения от квот по раундам и чувствительность к lambda_bid."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    colors = {"auction_first_price": "#1f77b4", "auction_vickrey": "#2ca02c", "auction_english": "#d62728"}
    labels = {"auction_first_price": "1-я цена", "auction_vickrey": "Викри (2-я цена)", "auction_english": "Английский"}

    for key in ("auction_first_price", "auction_vickrey", "auction_english"):
        trajs = data["methods"][key]["quota_trajectories"]
        arr = _pad_or_stack(trajs)
        x = np.linspace(0, 100, arr.shape[1])
        for row in arr:
            ax1.plot(x, row, color=colors[key], alpha=0.18, linewidth=0.8)
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        ax1.plot(x, mean, color=colors[key], linewidth=2.2, label=f"{labels[key]} (итог {mean[-1]:.0f} м²)")
        ax1.fill_between(x, mean - std, mean + std, color=colors[key], alpha=0.10)

    greedy_q = data["methods"]["greedy"]["eval"]["quota_deviation"]
    ax1.axhline(greedy_q, color="black", linestyle="--", linewidth=1.6, label=f"Жадный базовый ({greedy_q:.0f} м²)")
    ax1.set_title("Отклонение от квот в ходе торгов (10 сидов)")
    ax1.set_xlabel("Прогресс торгов, % раундов")
    ax1.set_ylabel("Суммарное отклонение от квот, м²")
    ax1.legend(loc="upper left")

    # Правый график: чувствительность к lambda_bid
    sens = data["sensitivity_lambda"]
    for auc_t, col, lbl in [("vickrey", "#2ca02c", "Викри"), ("first_price", "#1f77b4", "1-я цена")]:
        sub = [r for r in sens if r["auction_type"] == auc_t]
        lams = [r["lambda_bid"] for r in sub]
        fits = np.array([r["fitness_mean"] for r in sub])
        f_std = np.array([r["fitness_std"] for r in sub])
        ax2.errorbar(lams, fits, yerr=f_std, marker="o", color=col, linewidth=2.0, capsize=3, label=f"{lbl}: фитнес φ")

    ax2.axhline(data["methods"]["greedy"]["eval"]["fitness"], color="black", linestyle="--", linewidth=1.4, label="Жадный: фитнес φ")
    ax2.set_title("Чувствительность к штрафу перерасхода λ_bid (5 сидов)")
    ax2.set_xlabel("Коэффициент λ_bid")
    ax2.set_ylabel("Целевая функция φ(x), баллы")
    ax2.legend(loc="lower right")

    fig.suptitle(
        "ЛР 1. Аукционное распределение на var1 (N=256, 385 кв., seeds 42..51, λ_bid=0.035)",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    p = out / "fig_lab1_auctions.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lab2(data: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """График ЛР 2: сходимость Tabu vs SA (серия 10 прогонов с ДИ) и влияние температуры SA."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # Левый график: Tabu k=10 (первые 10 000 оценок) vs SA (T0=1x, alpha=0.99, 10 000 оценок)
    tabu_arr = np.asarray(data["tabu_eq_trajectories"], dtype=np.float64)
    x_tabu = np.linspace(0, 10000, tabu_arr.shape[1])
    for row in tabu_arr:
        ax1.plot(x_tabu, row, color="#1f77b4", alpha=0.18, linewidth=0.8)
    t_mean, t_std = np.mean(tabu_arr, axis=0), np.std(tabu_arr, axis=0)
    ax1.plot(x_tabu, t_mean, color="#1f77b4", linewidth=2.2, label=f"Tabu (k=10): {t_mean[-1]:.1f}±{t_std[-1]:.1f}")
    ax1.fill_between(x_tabu, t_mean - t_std, t_mean + t_std, color="#1f77b4", alpha=0.12)

    sa_best = np.asarray(data["sa_trajectories"]["T0=1x_a=0.99"]["best"], dtype=np.float64)
    x_sa = np.linspace(0, 10000, sa_best.shape[1])
    for row in sa_best:
        ax1.plot(x_sa, row, color="#ff7f0e", alpha=0.18, linewidth=0.8)
    s_mean, s_std = np.mean(sa_best, axis=0), np.std(sa_best, axis=0)
    ax1.plot(x_sa, s_mean, color="#ff7f0e", linewidth=2.2, label=f"Отжиг (T0=1x, α=0.99): {s_mean[-1]:.1f}±{s_std[-1]:.1f}")
    ax1.fill_between(x_sa, s_mean - s_std, s_mean + s_std, color="#ff7f0e", alpha=0.12)

    ax1.set_title("Сходимость лучшей φ(x) при бюджете 10 000 оценок (10 прогонов)")
    ax1.set_xlabel("Число оценок целевой функции, шт.")
    ax1.set_ylabel("Целевая функция φ(x), баллы")
    ax1.set_ylim(0, 195)
    ax1.legend(loc="lower right")

    # Правый график: текущая траектория SA в разных температурных режимах
    styles = [
        ("T0=1x_a=0.99", "#2ca02c", "T0=1·Δf, α=0.99 (оптим.)"),
        ("T0=100x_a=0.95", "#1f77b4", "T0=100·Δf, α=0.95"),
        ("T0=1000x_a=0.99", "#9467bd", "T0=1000·Δf, α=0.99 (недоостыл)"),
        ("T0=1e6_hot", "#d62728", "T0=10^6, α=0.99 (перегретый поиск)"),
    ]
    for key, col, lbl in styles:
        cur_arr = np.asarray(data["sa_trajectories"][key]["current"], dtype=np.float64)
        x_c = np.linspace(0, 10000, cur_arr.shape[1])
        m = np.mean(cur_arr, axis=0)
        sd = np.std(cur_arr, axis=0)
        ax2.plot(x_c, m, color=col, linewidth=2.0, label=lbl)
        ax2.fill_between(x_c, m - sd, m + sd, color=col, alpha=0.10)

    ax2.set_title("Текущая φ(x_t) отжига при разных T0 и α (10 прогонов)")
    ax2.set_xlabel("Число итераций отжига, шт.")
    ax2.set_ylabel("Текущая оценка φ(x_t), баллы")
    ax2.legend(loc="lower right")

    fig.suptitle(
        f"ЛР 2. Поиск с запретами и имитация отжига (var1, seeds 42..51, масштаб Δf={data['scale_mean_abs_delta']})",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    p = out / "fig_lab2_convergence.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lab3(data: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """Три обязательных графика ЛР 3 (§10.8): лучшая особь, средняя по популяции, разнообразие."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    configs = [
        ("genetic_memory", "#2ca02c", "ГА + память (матричный)"),
        ("base_no_memory", "#1f77b4", "Базовый ГА (без памяти)"),
        ("ablation_no_elitism", "#ff7f0e", "Без элитизма"),
        ("naive_single_point", "#d62728", "Наивный 1-точ. (без ремонта)"),
    ]
    lookup = {item["config_name"]: item for item in data["exp_3a4_memory_ablation"]}

    for key, col, lbl in configs:
        item = lookup[key]
        best_arr = _pad_or_stack(item["best_histories"])
        mean_arr = _pad_or_stack(item["mean_histories"])
        div_arr = _pad_or_stack(item["div_histories"])
        gens = np.arange(best_arr.shape[1])

        # 1. Лучшая особь (с тонкими линиями прогонов)
        for row in best_arr:
            axes[0].plot(gens, row, color=col, alpha=0.14, linewidth=0.7)
        axes[0].plot(gens, np.mean(best_arr, axis=0), color=col, linewidth=2.1, label=lbl)

        # 2. Средняя приспособленность популяции
        m_mean = np.mean(mean_arr, axis=0)
        m_std = np.std(mean_arr, axis=0)
        axes[1].plot(gens, m_mean, color=col, linewidth=2.0, label=lbl)
        axes[1].fill_between(gens, m_mean - m_std, m_mean + m_std, color=col, alpha=0.10)

        # 3. Разнообразие популяции (норм. расстояние Хэмминга)
        d_mean = np.mean(div_arr, axis=0)
        axes[2].plot(gens, d_mean, color=col, linewidth=2.0, label=lbl)

    axes[0].set_title("Лучшая приспособленность φ(x*)")
    axes[0].set_xlabel("Поколение, №")
    axes[0].set_ylabel("Лучшее φ, баллы")
    axes[0].set_ylim(135, 188)
    axes[0].legend(loc="lower right")

    axes[1].set_title("Средняя приспособленность популяции")
    axes[1].set_xlabel("Поколение, №")
    axes[1].set_ylabel("Среднее φ по популяции, баллы")
    axes[1].legend(loc="lower right")

    axes[2].set_title("Разнообразие популяции (дист. Хэмминга)")
    axes[2].set_xlabel("Поколение, №")
    axes[2].set_ylabel("Доля различающихся генов (0..1)")
    axes[2].legend(loc="upper right")

    fig.suptitle(
        "ЛР 3. Динамика и абляция ГА (pop=60, gen=333, pm=0.01, pc=0.85, элитизм 5%, 10 прогонов, seeds 42..51)",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    p = out / "fig_lab3_ga_dynamics.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lab4_benchmarks(data: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """График ЛР 4 ч.3: сходимость на 3 тестовых функциях (лог-ось Y, 30 прогонов)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    algo_styles = [
        ("PSO", "#1f77b4", "PSO (global)"),
        ("PSO-Ring", "#2ca02c", "PSO-Ring"),
        ("ACO", "#ff7f0e", "ACO (K=50)"),
        ("GWO", "#9467bd", "GWO"),
        ("GSA", "#d62728", "GSA"),
    ]
    curves = data["benchmark_curves"]

    for ax, fname in zip(axes, ["Sphere", "Rastrigin", "Rosenbrock"]):
        for algo_key, col, lbl in algo_styles:
            arr = np.asarray(curves[fname][algo_key], dtype=np.float64)
            # Защита лог-шкалы от точного 0 (у GWO на Sphere/Rastrigin)
            arr_clipped = np.maximum(arr, 1e-16)
            x_iters = np.linspace(0, 10000, arr.shape[1])
            for row in arr_clipped:
                ax.plot(x_iters, row, color=col, alpha=0.10, linewidth=0.6)
            med = np.median(arr_clipped, axis=0)
            ax.plot(x_iters, med, color=col, linewidth=2.1, label=lbl)

        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
        ax.set_title(f"{fname} (d=10, log₁₀ f)")
        ax.set_xlabel("Итерации (×30 вызовов f)")
        ax.set_ylabel("f(x), лог. шкала")
        ax.set_ylim(1e-16, 1e5)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "ЛР 4. Сходимость роевых алгоритмов на бенчмарках (d=10, pop=30, 10 000 итер., 300 030 вызовов f, 30 прогонов)",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    p = out / "fig_lab4_benchmarks.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lab4_folded(data: dict[str, Any], greedy_f: float, out_dir: str | Path = "figures") -> Path:
    """График ЛР 4 ч.4: оптимизация 5D метапараметров конструктора на задаче о квартирах."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.8, 4.5))

    algo_styles = [
        ("PSO", "#1f77b4", "PSO"),
        ("PSO-Ring", "#2ca02c", "PSO-Ring"),
        ("GWO", "#9467bd", "GWO"),
        ("GSA", "#d62728", "GSA"),
        ("ACO", "#ff7f0e", "ACO (K=50)"),
    ]
    for algo_key, col, lbl in algo_styles:
        arr = np.asarray(data["folded_curves"][algo_key], dtype=np.float64)
        x_it = np.linspace(0, 60, arr.shape[1])
        for row in arr:
            ax.plot(x_it, row, color=col, alpha=0.14, linewidth=0.7)
        mean = np.mean(arr, axis=0)
        ax.plot(x_it, mean, color=col, linewidth=2.1, label=f"{lbl} ({mean[-1]:.2f})")

    ax.axhline(greedy_f, color="black", linestyle="--", linewidth=1.6, label=f"Базовый жадный ({greedy_f:.2f})")
    ax.set_title("ЛР 4 (ч. 4). Настройка 5D-метапараметров конструктора на var1 (pop=20, 60 итер., 10 прогонов)")
    ax.set_xlabel("Итерации роя (×20 оценок конструктора)")
    ax.set_ylabel("Целевая функция φ(θ), баллы")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = out / "fig_lab4_folded.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lab5(data: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """График ЛР 5: сравнение стратегий локального поиска (до/после и время) и гибридных схем ГА."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.7))

    # Левый график: прирост от полировки GA и время (оценка vs поиск)
    ga_polish = [r for r in data["polish_comparisons"] if r["source"] == "GA"]
    strats = [r["strategy"] for r in ga_polish]
    gains = [r["gain_mean"] for r in ga_polish]
    gain_err = [r["gain_std"] for r in ga_polish]
    eval_ms = [r["eval_time_mean_sec"] * 1000.0 for r in ga_polish]
    search_ms = [r["search_time_mean_sec"] * 1000.0 for r in ga_polish]

    x_pos = np.arange(len(strats))
    bars = ax1.bar(x_pos - 0.18, gains, width=0.35, yerr=gain_err, capsize=3, color="#2ca02c", label="Прирост Δφ (левая ось)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Best Impr.", "First Impr.", "Stochastic", "VNS"])
    ax1.set_ylabel("Средний прирост Δφ после ГА, баллы")
    ax1.set_title("Шлифовка решения ГА (бюджет 15 000 оценок, 10 прогонов)")

    ax1_r = ax1.twinx()
    ax1_r.bar(x_pos + 0.18, eval_ms, width=0.35, color="#1f77b4", alpha=0.75, label="Время оценки (мс)")
    ax1_r.bar(x_pos + 0.18, search_ms, bottom=eval_ms, width=0.35, color="#ff7f0e", alpha=0.75, label="Время обхода (мс)")
    ax1_r.set_ylabel("Время уточнения, мс")
    ax1_r.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    # Правый график: гибридные схемы ГА при равном бюджете 20 000 оценок
    scheme_styles = [
        ("none_stochastic", "#7f7f7f", "Чистый ГА (без ЛП)"),
        ("post_stochastic", "#2ca02c", "ГА + ЛП в конце (post)"),
        ("memetic_stochastic", "#1f77b4", "Memetic (каждые 100 пок.)"),
        ("vns_stagnation_vns", "#d62728", "Реактивный VNS при стагнации"),
    ]
    for key, col, lbl in scheme_styles:
        arr = _pad_or_stack(data["hybrid_curves"][key])
        xg = np.linspace(0, 100, arr.shape[1])
        for row in arr:
            ax2.plot(xg, row, color=col, alpha=0.14, linewidth=0.7)
        m = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0)
        ax2.plot(xg, m, color=col, linewidth=2.1, label=f"{lbl}: {m[-1]:.1f}±{sd[-1]:.1f}")

    ax2.set_title("Гибридные схемы ГА + ЛП (бюджет ≤20 000 оценок, 10 прогонов)")
    ax2.set_xlabel("Прогресс по этапам/поколениям, %")
    ax2.set_ylabel("Лучшая целевая функция φ(x), баллы")
    ax2.set_ylim(145, 186)
    ax2.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "ЛР 5. Локальный поиск в гибридах (var1, seeds 42..51, допустимые переезды и обмены)",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    p = out / "fig_lab5_hybrids.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_lab6(data: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """График ЛР 6 (§13.7): выбор эвристик по шагам и сравнение UCB с портфелем."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

    trace = data["sample_ucb_trace"]
    choices = trace["choices"]
    evals = np.asarray(trace["evals"][1:], dtype=np.float64)
    best_f = np.asarray(trace["best_f"][1:], dtype=np.float64)

    h_map = {name: idx for idx, name in enumerate(HEURISTIC_NAMES)}
    h_colors = {"greedy": "#7f7f7f", "tabu": "#1f77b4", "sa": "#ff7f0e", "ga": "#9467bd", "local_search": "#2ca02c"}
    h_labels = {"greedy": "Жадный", "tabu": "Tabu", "sa": "Отжиг", "ga": "ГА", "local_search": "Лок. поиск"}

    for h in HEURISTIC_NAMES:
        mask = np.array([c == h for c in choices])
        if np.any(mask):
            ax1.scatter(evals[mask], np.full(np.sum(mask), h_map[h]), c=h_colors[h], s=18, alpha=0.85, label=h_labels[h])

    ax1.set_yticks(range(len(HEURISTIC_NAMES)))
    ax1.set_yticklabels([h_labels[h] for h in HEURISTIC_NAMES])
    ax1.set_xlabel("Накопленный бюджет оценок, шт.")
    ax1.set_title("Траектория выбора эвристик UCB-арбитром (seed=42, шаг=50)")

    ax1_r = ax1.twinx()
    ax1_r.plot(evals, best_f, color="black", linewidth=1.8, label="Рост φ(x)")
    ax1_r.set_ylabel("Целевая функция φ(x), баллы")
    ax1_r.set_ylim(165, 190)
    ax1_r.grid(False)

    # Правый график: сравнение кривых UCB, Rate-Greedy, Uniform по 10 прогонам
    pol_styles = [
        ("ucb", "#2ca02c", "UCB-арбитр (c=0.04)"),
        ("rate_greedy", "#1f77b4", "По скорости прироста"),
        ("uniform", "#7f7f7f", "Портфель (без обр. связи)"),
    ]
    for pol_k, col, lbl in pol_styles:
        f_arr = _pad_or_stack(data["policy_curves"][pol_k]["f"])
        x_ev = np.linspace(0, 20000, f_arr.shape[1])
        for row in f_arr:
            ax2.plot(x_ev, row, color=col, alpha=0.15, linewidth=0.7)
        m = np.mean(f_arr, axis=0)
        sd = np.std(f_arr, axis=0)
        ax2.plot(x_ev, m, color=col, linewidth=2.2, label=f"{lbl}: {m[-1]:.2f}±{sd[-1]:.2f}")

    ax2.set_title("Сравнение гиперэвристик (бюджет 20 000 оценок, 10 прогонов)")
    ax2.set_xlabel("Число оценок целевой функции, шт.")
    ax2.set_ylabel("Целевая функция φ(x), баллы")
    ax2.set_ylim(165, 190)
    ax2.legend(loc="lower right")

    fig.suptitle(
        "ЛР 6. Гиперэвристика UCB над пулом из 5 эвристик (var1, бюджет 20 000, переоценка каждые 50 оценок)",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    p = out / "fig_lab6_hyperheuristic.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_section9_summary(data6: dict[str, Any], out_dir: str | Path = "figures") -> Path:
    """Сводный график §9: компромисс «качество — отклонение от квот — время» для всех методов."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = data6["summary_section9"]

    names = [r["method"].replace(" (ЛР ", "\n(ЛР ") for r in rows]
    f_means = [r["summary"]["fitness"]["mean"] for r in rows]
    f_stds = [r["summary"]["fitness"]["std"] for r in rows]
    q_means = [r["summary"]["quota_deviation"]["mean"] for r in rows]
    t_means = [max(0.001, r["summary"]["time_mean_sec"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    y_pos = np.arange(len(names))

    colors = plt.cm.viridis(np.linspace(0.15, 0.88, len(names)))
    ax1.barh(y_pos, f_means, xerr=f_stds, capsize=3, color=colors, alpha=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(155, 193)
    ax1.set_xlabel("Средняя целевая функция φ(x) ± σ, баллы")
    ax1.set_title("Итоговое качество на var1 (10 прогонов, 0 нарушений)")
    for idx, val in enumerate(f_means):
        ax1.text(val + f_stds[idx] + 0.4, idx, f"{val:.1f}", va="center", fontsize=8)

    # Правый график: диаграмма Парето «Отклонение от квот vs Фитнес» (выносные подписи без наложения)
    custom_offsets = [
        (-130, 12),   # 0: Жадный
        (14, 14),     # 1: Аукцион 1-й цены
        (18, -2),     # 2: Аукцион Викри
        (16, -24),    # 3: Английский аукцион
        (16, -4),     # 4: Tabu k=10
        (22, -10),    # 5: SA
        (24, -14),    # 6: ГА + память
        (18, -4),     # 7: PSO 5D
        (24, 8),      # 8: Гибрид ГА+ЛП
        (55, 22),     # 9: UCB
        (60, 6),      # 10: По скорости
        (62, -10),    # 11: Портфель
    ]
    for idx, r in enumerate(rows):
        ax2.scatter(q_means[idx], f_means[idx], s=95, color=colors[idx], edgecolors="black", zorder=3)
        short = r["method"].split(" (ЛР")[0].replace("Имитация отжига ", "")
        dx, dy = custom_offsets[idx] if idx < len(custom_offsets) else (10, 4)
        ax2.annotate(
            f"{short} ({t_means[idx]:.2f}с)",
            (q_means[idx], f_means[idx]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, alpha=0.7),
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80),
        )

    ax2.set_xlabel("Отклонение от квот институтов, м² (меньше — справедливее)")
    ax2.set_ylabel("Целевая функция φ(x), баллы (больше — лучше)")
    ax2.set_title("Цена качества и справедливость квот (идеал — левый верхний угол)")
    ax2.set_xlim(-15, max(q_means) + 75)
    ax2.set_ylim(164, 189.5)

    fig.suptitle(
        "§9. Сводное сравнение всех методов курса на едином варианте var1 (256 владельцев, 385 кв., seed 42..51)",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    p = out / "fig_sec9_summary.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
