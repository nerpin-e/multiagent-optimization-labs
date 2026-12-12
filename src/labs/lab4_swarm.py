"""Лабораторная работа 4. Роевые алгоритмы многомерной оптимизации (PSO, Ring-PSO, ACO, GWO, GSA)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.labs.lab1_auction import AuctionResult
from src.problem import ApartmentProblem


@dataclass
class Problem:
    """Интерфейс задачи непрерывной оптимизации по стандарту §11.4."""

    dim: int
    lb: float | np.ndarray
    ub: float | np.ndarray
    f: Callable[[np.ndarray], float]
    name: str
    f_batch: Callable[[np.ndarray], np.ndarray] | None = None


def f_sphere(x: np.ndarray) -> float | np.ndarray:
    """Тестовая функция Sphere: sum(x_i^2), минимум 0 в нуле."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return float(np.sum(arr * arr))
    return np.sum(arr * arr, axis=-1)


def f_rastrigin(x: np.ndarray) -> float | np.ndarray:
    """Тестовая функция Rastrigin: 10d + sum(x_i^2 - 10 cos(2 pi x_i)), минимум 0 в нуле."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        d = arr.shape[0]
        return float(10.0 * d + np.sum(arr * arr - 10.0 * np.cos(2.0 * np.pi * arr)))
    d = arr.shape[-1]
    return 10.0 * d + np.sum(arr * arr - 10.0 * np.cos(2.0 * np.pi * arr), axis=-1)


def f_rosenbrock(x: np.ndarray) -> float | np.ndarray:
    """Тестовая функция Rosenbrock: sum(100(x_{i+1}-x_i^2)^2 + (1-x_i)^2), минимум 0 в единицах."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        x0 = arr[:-1]
        x1 = arr[1:]
        return float(np.sum(100.0 * (x1 - x0 * x0) ** 2 + (1.0 - x0) ** 2))
    x0 = arr[..., :-1]
    x1 = arr[..., 1:]
    return np.sum(100.0 * (x1 - x0 * x0) ** 2 + (1.0 - x0) ** 2, axis=-1)


def make_benchmark_problems(dim: int = 10) -> list[Problem]:
    """Создать стандартный набор тестовых функций (§11.5, d=10)."""
    return [
        Problem(dim=dim, lb=-5.12, ub=5.12, f=f_sphere, f_batch=f_sphere, name="Sphere"),
        Problem(dim=dim, lb=-5.12, ub=5.12, f=f_rastrigin, f_batch=f_rastrigin, name="Rastrigin"),
        Problem(dim=dim, lb=-5.0, ub=10.0, f=f_rosenbrock, f_batch=f_rosenbrock, name="Rosenbrock"),
    ]


class Swarm:
    """Базовый класс роевого оптимизатора с единым интерфейсом (§11.4)."""

    name: str = "Swarm"

    def __init__(
        self,
        problem: Problem,
        pop: int = 30,
        iters: int = 10000,
        seed: int = 42,
        log_every: int = 10,
    ) -> None:
        self.problem = problem
        self.pop = int(pop)
        self.iters = int(iters)
        self.seed = int(seed)
        self.log_every = int(log_every)
        self.rng = np.random.default_rng(seed)

        self.lb = np.broadcast_to(np.asarray(problem.lb, dtype=np.float64), (problem.dim,)).copy()
        self.ub = np.broadcast_to(np.asarray(problem.ub, dtype=np.float64), (problem.dim,)).copy()
        self.evals = 0
        self.elapsed_sec = 0.0

    def _eval_pop(self, X: np.ndarray) -> np.ndarray:
        self.evals += X.shape[0]
        if self.problem.f_batch is not None:
            return np.asarray(self.problem.f_batch(X), dtype=np.float64)
        return np.array([float(self.problem.f(row)) for row in X], dtype=np.float64)

    def run(self) -> tuple[np.ndarray, float, list[float]]:
        raise NotImplementedError


class PSO(Swarm):
    """Метод роя частиц (PSO) с глобальной или кольцевой топологией (§3.6.4, §3.6.7, §11.5)."""

    def __init__(
        self,
        problem: Problem,
        pop: int = 30,
        iters: int = 10000,
        seed: int = 42,
        log_every: int = 10,
        topology: str = "global",  # "global" | "ring"
        c1: float = 2.0,
        c2: float = 2.0,
        w_max: float = 0.9,
        w_min: float = 0.4,
    ) -> None:
        super().__init__(problem, pop=pop, iters=iters, seed=seed, log_every=log_every)
        self.topology = topology
        self.c1 = c1
        self.c2 = c2
        self.w_max = w_max
        self.w_min = w_min
        self.name = "PSO-Ring" if topology == "ring" else "PSO"

    def run(self) -> tuple[np.ndarray, float, list[float]]:
        t0 = time.perf_counter()
        d = self.problem.dim
        span = self.ub - self.lb
        vmax = 0.2 * span

        X = self.rng.uniform(self.lb, self.ub, size=(self.pop, d))
        V = self.rng.uniform(-vmax, vmax, size=(self.pop, d))

        fit = self._eval_pop(X)
        pbest_x = X.copy()
        pbest_f = fit.copy()

        g_idx = int(np.argmin(pbest_f))
        gbest_x = pbest_x[g_idx].copy()
        gbest_f = float(pbest_f[g_idx])
        history = [gbest_f]

        # Индексы соседей в кольце (для Ring topology: i-1, i, i+1)
        idx_arr = np.arange(self.pop)
        left_idx = (idx_arr - 1) % self.pop
        right_idx = (idx_arr + 1) % self.pop

        for it in range(1, self.iters + 1):
            w = self.w_max - (self.w_max - self.w_min) * (it / self.iters)
            r1 = self.rng.random((self.pop, d))
            r2 = self.rng.random((self.pop, d))

            if self.topology == "ring":
                # Локальный лидер из тройки соседей в кольце
                ring_f = np.stack([pbest_f[left_idx], pbest_f, pbest_f[right_idx]], axis=1)
                best_nb = np.argmin(ring_f, axis=1)
                nb_indices = np.where(best_nb == 0, left_idx, np.where(best_nb == 1, idx_arr, right_idx))
                leader = pbest_x[nb_indices]
            else:
                leader = gbest_x

            V = w * V + self.c1 * r1 * (pbest_x - X) + self.c2 * r2 * (leader - X)
            V = np.clip(V, -vmax, vmax)
            X = X + V

            # Ограничение области (поглощение на границах + обнуление выходящей скорости)
            low_mask = X < self.lb
            high_mask = X > self.ub
            X = np.clip(X, self.lb, self.ub)
            V[low_mask | high_mask] *= -0.5

            fit = self._eval_pop(X)
            improved = fit < pbest_f
            if np.any(improved):
                pbest_x[improved] = X[improved]
                pbest_f[improved] = fit[improved]
                cur_g = int(np.argmin(pbest_f))
                if pbest_f[cur_g] < gbest_f:
                    gbest_f = float(pbest_f[cur_g])
                    gbest_x = pbest_x[cur_g].copy()

            if it % self.log_every == 0 or it == self.iters:
                history.append(gbest_f)

        self.elapsed_sec = time.perf_counter() - t0
        return gbest_x, gbest_f, history


class ContinuousACO(Swarm):
    """Упрощённый муравьиный алгоритм (ACO) для непрерывной оптимизации (дискретизация на K=50 уровней)."""

    name = "ACO"

    def __init__(
        self,
        problem: Problem,
        pop: int = 30,
        iters: int = 10000,
        seed: int = 42,
        log_every: int = 10,
        levels: int = 50,
        rho: float = 0.08,
        q_reward: float = 1.0,
        top_ants: int = 5,
    ) -> None:
        super().__init__(problem, pop=pop, iters=iters, seed=seed, log_every=log_every)
        self.levels = int(levels)
        self.rho = float(rho)
        self.q_reward = float(q_reward)
        self.top_ants = int(top_ants)

    def run(self) -> tuple[np.ndarray, float, list[float]]:
        t0 = time.perf_counter()
        d = self.problem.dim
        K = self.levels

        # K=50 уровней дискретизации на каждую координату + локальное сэмплирование внутри ячейки
        grid = np.linspace(self.lb, self.ub, K, axis=1)  # (d, K)
        half_step = (self.ub - self.lb) / (2.0 * max(1, K - 1))
        tau = np.ones((d, K), dtype=np.float64)

        best_x = np.zeros(d, dtype=np.float64)
        best_f = float("inf")
        history: list[float] = []

        for it in range(1, self.iters + 1):
            probs = tau / np.sum(tau, axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)

            # Векторизованный выбор уровней для всех pop муравьёв по каждой координате d
            u = self.rng.random((d, self.pop))
            chosen_k = np.argmax(cdf[:, None, :] >= u[:, :, None], axis=2)  # (d, pop)
            chosen_k = chosen_k.T  # (pop, d)

            # Координаты центров выбранных уровней (строго по сетке K=50)
            X = grid[np.arange(d)[None, :], chosen_k]
            # Добавляем контролируемое микро-уточнение внутри шага сетки на поздних шагах,
            # либо можно отключить — сохраняем малую долю локального сдвига внутри ширины уровня
            jitter_scale = half_step * max(0.02, 1.0 - it / self.iters)
            X = np.clip(X + self.rng.uniform(-jitter_scale, jitter_scale, size=(self.pop, d)), self.lb, self.ub)

            fit = self._eval_pop(X)
            order = np.argsort(fit)
            if fit[order[0]] < best_f:
                best_f = float(fit[order[0]])
                best_x = X[order[0]].copy()

            if it == 1:
                history.append(best_f)

            # Испарение феромона
            tau *= 1.0 - self.rho
            tau = np.maximum(tau, 1e-4)

            # Пополнение феромона лучшими муравьями итерации
            for rank, ant_i in enumerate(order[: self.top_ants]):
                dep = self.q_reward / (rank + 1.0)
                ks = chosen_k[ant_i]
                tau[np.arange(d), ks] += dep

            if it % self.log_every == 0 or it == self.iters:
                history.append(best_f)

        self.elapsed_sec = time.perf_counter() - t0
        return best_x, best_f, history


class GWO(Swarm):
    """Алгоритм серых волков (Grey Wolf Optimizer, §11.5)."""

    name = "GWO"

    def run(self) -> tuple[np.ndarray, float, list[float]]:
        t0 = time.perf_counter()
        d = self.problem.dim

        X = self.rng.uniform(self.lb, self.ub, size=(self.pop, d))
        fit = self._eval_pop(X)

        order = np.argsort(fit)
        alpha_pos, alpha_score = X[order[0]].copy(), float(fit[order[0]])
        beta_pos, beta_score = X[order[1]].copy(), float(fit[order[1]])
        delta_pos, delta_score = X[order[2]].copy(), float(fit[order[2]])

        history = [alpha_score]

        for it in range(1, self.iters + 1):
            a = 2.0 * (1.0 - it / self.iters)

            r1 = self.rng.random((self.pop, d))
            r2 = self.rng.random((self.pop, d))
            A1 = 2.0 * a * r1 - a
            C1 = 2.0 * r2
            X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - X)

            r1 = self.rng.random((self.pop, d))
            r2 = self.rng.random((self.pop, d))
            A2 = 2.0 * a * r1 - a
            C2 = 2.0 * r2
            X2 = beta_pos - A2 * np.abs(C2 * beta_pos - X)

            r1 = self.rng.random((self.pop, d))
            r2 = self.rng.random((self.pop, d))
            A3 = 2.0 * a * r1 - a
            C3 = 2.0 * r2
            X3 = delta_pos - A3 * np.abs(C3 * delta_pos - X)

            X = np.clip((X1 + X2 + X3) / 3.0, self.lb, self.ub)
            fit = self._eval_pop(X)

            for i in range(self.pop):
                f_i = float(fit[i])
                if f_i < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = f_i, X[i].copy()
                elif f_i < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = f_i, X[i].copy()
                elif f_i < delta_score:
                    delta_score, delta_pos = f_i, X[i].copy()

            if it % self.log_every == 0 or it == self.iters:
                history.append(alpha_score)

        self.elapsed_sec = time.perf_counter() - t0
        return alpha_pos, alpha_score, history


class GSA(Swarm):
    """Гравитационный алгоритм поиска (Gravitational Search Algorithm, §11.5 п.4)."""

    name = "GSA"

    def __init__(
        self,
        problem: Problem,
        pop: int = 30,
        iters: int = 10000,
        seed: int = 42,
        log_every: int = 10,
        g0: float = 100.0,
        beta: float = 20.0,
    ) -> None:
        super().__init__(problem, pop=pop, iters=iters, seed=seed, log_every=log_every)
        self.g0 = float(g0)
        self.beta = float(beta)

    def run(self) -> tuple[np.ndarray, float, list[float]]:
        t0 = time.perf_counter()
        d = self.problem.dim
        X = self.rng.uniform(self.lb, self.ub, size=(self.pop, d))
        V = np.zeros((self.pop, d), dtype=np.float64)

        fit = self._eval_pop(X)
        b_idx = int(np.argmin(fit))
        best_x = X[b_idx].copy()
        best_f = float(fit[b_idx])
        history = [best_f]

        eps = 1e-12
        for it in range(1, self.iters + 1):
            f_best = float(np.min(fit))
            f_worst = float(np.max(fit))
            if f_worst - f_best < eps:
                M = np.full(self.pop, 1.0 / self.pop, dtype=np.float64)
            else:
                m = (fit - f_worst) / (f_best - f_worst)
                m = np.maximum(m, 0.0) + eps
                M = m / np.sum(m)

            G = self.g0 * np.exp(-self.beta * (it / self.iters))
            # Kbest линейно убывает от pop до 1
            k_pct = max(2.0 / self.pop, 1.0 - (1.0 - 1.0 / self.pop) * (it / self.iters))
            k_best = max(1, int(round(self.pop * k_pct)))
            k_idx = np.argsort(fit)[:k_best]

            # Попарные разности и расстояния только к K_best тяжёлым массам
            # diff[i, j, dim] = X[k_idx[j]] - X[i]
            diff = X[k_idx][None, :, :] - X[:, None, :]  # (pop, k_best, d)
            dist = np.linalg.norm(diff, axis=2, keepdims=True) + eps
            rand_w = self.rng.random((self.pop, k_best, 1))
            # В каноническом GSA ускорение a_i = sum_{j != i} rand_j * G * (M_j / (R_ij + eps)) * (X_j - X_i)
            accel = np.sum(rand_w * G * (M[k_idx][None, :, None] / dist) * diff, axis=1)

            V = self.rng.random((self.pop, d)) * V + accel
            X = np.clip(X + V, self.lb, self.ub)

            fit = self._eval_pop(X)
            cur_idx = int(np.argmin(fit))
            if fit[cur_idx] < best_f:
                best_f = float(fit[cur_idx])
                best_x = X[cur_idx].copy()

            if it % self.log_every == 0 or it == self.iters:
                history.append(best_f)

        self.elapsed_sec = time.perf_counter() - t0
        return best_x, best_f, history


# ---------------------------------------------------------------------------
# Часть 4 ЛР 4: Свёрнутая параметрическая задача о распределении квартир (§11.5)
# ---------------------------------------------------------------------------

def evaluate_parametric_greedy(
    apt_problem: ApartmentProblem,
    theta: np.ndarray,
) -> tuple[float, AuctionResult]:
    """Оценка вектора метапараметров конструктивного решателя:
    theta = (lam_over, lam_under, w_scale, rarity_w, drop_thr).
    """
    lam_over = float(np.clip(theta[0], 0.0, 0.25))
    lam_under = float(np.clip(theta[1], 0.0, 0.08))
    w_scale = float(np.clip(theta[2], 0.0, 3.0))
    rarity_w = float(np.clip(theta[3], 0.0, 3.0))
    drop_thr = float(np.clip(theta[4], -3.0, 0.4))

    n_owners = apt_problem.n_owners
    n_flats = apt_problem.n_flats

    order = sorted(
        range(n_owners),
        key=lambda i: (
            -(w_scale * apt_problem.owner_weights[i] - rarity_w * (len(apt_problem.admissible_strict[i]) / 60.0)),
            i,
        ),
    )

    assignment = np.full(n_owners, -1, dtype=np.int32)
    taken = np.zeros(n_flats, dtype=bool)
    inst_spent = np.zeros(apt_problem.n_inst, dtype=np.float64)

    def _pick(i: int, pool: list[int]) -> int:
        best_a = -1
        best_v = -1e18
        inst = int(apt_problem.owner_inst[i])
        q = float(apt_problem.inst_quotas_eff[inst])
        cur_s = float(inst_spent[inst])
        w = float(apt_problem.owner_weights[i])
        for a in pool:
            if taken[a]:
                continue
            m = float(apt_problem.match_matrix[i, a])
            area = float(apt_problem.flat_areas[a])
            over = max(0.0, cur_s + area - q)
            under = min(area, max(0.0, q - cur_s))
            v = w * m - lam_over * over + lam_under * under - 1e-4 * area
            if v > best_v:
                best_v = v
                best_a = a
        return best_a if best_v >= drop_thr else -1

    rem: list[int] = []
    for i in order:
        fl = _pick(i, apt_problem.admissible_strict[i])
        if fl >= 0:
            assignment[i] = fl
            taken[fl] = True
            inst_spent[apt_problem.owner_inst[i]] += float(apt_problem.flat_areas[fl])
        else:
            rem.append(i)

    if apt_problem.allow_fallback:
        for i in rem:
            fl = _pick(i, apt_problem.admissible_all[i])
            if fl >= 0:
                assignment[i] = fl
                taken[fl] = True
                inst_spent[apt_problem.owner_inst[i]] += float(apt_problem.flat_areas[fl])

    ev = apt_problem.oracle_evaluate(assignment)
    res = AuctionResult(
        method="swarm_tuned_greedy",
        assignment=assignment,
        eval_res=ev,
        rounds=1,
        messages=n_owners,
        elapsed_sec=0.0,
        history_quota_dev=[],
        history_assigned=[],
        sample_log=[],
    )
    return -ev.fitness, res


def make_folded_apartment_problem(apt_problem: ApartmentProblem) -> Problem:
    """Создать непрерывную 5D-задачу подбора метапараметров конструктивного решателя."""
    lb = np.array([0.0, 0.0, 0.0, 0.0, -2.0], dtype=np.float64)
    ub = np.array([0.15, 0.05, 3.0, 2.0, 0.2], dtype=np.float64)

    def _obj(theta: np.ndarray) -> float:
        loss, _ = evaluate_parametric_greedy(apt_problem, theta)
        return loss

    return Problem(
        dim=5,
        lb=lb,
        ub=ub,
        f=_obj,
        f_batch=None,
        name="FoldedApartments",
    )
