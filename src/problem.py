"""Модель задачи, оракул допустимости, расчёт метрик и инкрементальной целевой функции."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class EvaluationResult:
    """Полный набор метрик оценки одного распределения."""

    fitness: float
    weighted_score: float
    strict_matches: int
    partial_matches: int
    unassigned: int
    quota_deviation: float
    quota_overshoot: float
    duplicates: int
    invalid_assignments: int
    violations: int
    feasible: bool


class ApartmentProblem:
    """Векторизованное представление задачи о распределении квартир и оракул допустимости."""

    def __init__(
        self,
        dataset: dict[str, Any],
        lambda_quota: float = 0.05,
        mu_violation: float = 50.0,
        allow_fallback: bool = True,
    ) -> None:
        self.dataset = dataset
        self.fund: list[dict[str, Any]] = dataset["fund"]
        self.institutions: list[dict[str, Any]] = dataset["institutions"]
        self.owners: list[dict[str, Any]] = dataset["owners"]

        self.n_owners = len(self.owners)
        self.n_flats = len(self.fund)
        self.n_inst = len(self.institutions)

        self.lambda_quota = float(lambda_quota)
        self.mu_violation = float(mu_violation)
        self.allow_fallback = allow_fallback

        self.flat_areas = np.array([f["area"] for f in self.fund], dtype=np.float64)
        self.flat_rooms = np.array([f["rooms"] for f in self.fund], dtype=np.int32)
        self.flat_buildings = np.array([f["building"] for f in self.fund], dtype=np.int32)
        self.flat_floors = np.array([f["floor"] for f in self.fund], dtype=np.int32)

        self.owner_weights = np.array([o["weight"] for o in self.owners], dtype=np.float64)
        self.owner_inst = np.array([o["inst_id"] for o in self.owners], dtype=np.int32)
        self.owner_rooms = np.array([o["rooms"] for o in self.owners], dtype=np.int32)

        self.inst_quotas_eff = np.array(
            [inst["quota_effective"] for inst in self.institutions], dtype=np.float64
        )
        self.inst_quotas_nom = np.array(
            [inst["quota_nominal"] for inst in self.institutions], dtype=np.float64
        )

        # Матрица совпадения match[owner, flat] и вкладов reward[owner, flat]
        self.match_matrix = np.zeros((self.n_owners, self.n_flats), dtype=np.float64)
        self.strict_mask = np.zeros((self.n_owners, self.n_flats), dtype=bool)
        self.admissible_strict: list[list[int]] = []
        self.admissible_all: list[list[int]] = []

        for i, o in enumerate(self.owners):
            pref_b = set(o["preferred_buildings"])
            fl_min, fl_max = o["floor_min"], o["floor_max"]
            req_r = o["rooms"]

            strict_list: list[int] = []
            soft_list: list[int] = []

            for a, fl in enumerate(self.fund):
                rooms_ok = fl["rooms"] == req_r
                bld_ok = fl["building"] in pref_b
                floor_ok = fl_min <= fl["floor"] <= fl_max

                if rooms_ok and bld_ok and floor_ok:
                    m = 1.0
                    self.strict_mask[i, a] = True
                    strict_list.append(a)
                    soft_list.append(a)
                elif rooms_ok and bld_ok:
                    m = 0.70
                    if allow_fallback:
                        soft_list.append(a)
                elif rooms_ok and floor_ok:
                    m = 0.55
                    if allow_fallback:
                        soft_list.append(a)
                elif rooms_ok:
                    m = 0.40
                    if allow_fallback:
                        soft_list.append(a)
                elif abs(fl["rooms"] - req_r) == 1 and bld_ok:
                    m = 0.20
                    if allow_fallback:
                        soft_list.append(a)
                elif abs(fl["rooms"] - req_r) == 1:
                    m = 0.10
                    if allow_fallback:
                        soft_list.append(a)
                else:
                    m = 0.0

                self.match_matrix[i, a] = m

            self.admissible_strict.append(strict_list)
            self.admissible_all.append(soft_list)

        self.reward_matrix = self.owner_weights[:, None] * self.match_matrix

    def match_score(self, owner_id: int, flat_id: int) -> float:
        """Вернуть долю совпадения хотелок (0..1) для пары (владелец, квартира)."""
        if flat_id < 0 or flat_id >= self.n_flats:
            return 0.0
        return float(self.match_matrix[owner_id, flat_id])

    def oracle_evaluate(
        self,
        assignment: np.ndarray | list[int],
        lambda_quota: float | None = None,
        mu_violation: float | None = None,
    ) -> EvaluationResult:
        """Детерминированная проверка допустимости (оракул) и вычисление всех метрик."""
        lam = self.lambda_quota if lambda_quota is None else float(lambda_quota)
        mu = self.mu_violation if mu_violation is None else float(mu_violation)

        arr = np.asarray(assignment, dtype=np.int32)
        if arr.shape != (self.n_owners,):
            raise ValueError(f"Ожидалась длина решения {self.n_owners}, получено {arr.shape}")

        flat_counts = np.zeros(self.n_flats, dtype=np.int32)
        inst_spent = np.zeros(self.n_inst, dtype=np.float64)

        weighted_score = 0.0
        strict_matches = 0
        partial_matches = 0
        unassigned = 0
        invalid_assignments = 0

        for i in range(self.n_owners):
            a = int(arr[i])
            if a == -1:
                unassigned += 1
                continue
            if a < 0 or a >= self.n_flats:
                invalid_assignments += 1
                continue
            flat_counts[a] += 1
            m = float(self.match_matrix[i, a])
            if m <= 0.0:
                invalid_assignments += 1
            else:
                weighted_score += float(self.reward_matrix[i, a])
                if m == 1.0:
                    strict_matches += 1
                else:
                    partial_matches += 1
            inst_spent[self.owner_inst[i]] += float(self.flat_areas[a])

        duplicates = int(np.sum(np.maximum(0, flat_counts - 1)))
        quota_deviation = float(np.sum(np.abs(inst_spent - self.inst_quotas_eff)))
        quota_overshoot = float(np.sum(np.maximum(0.0, inst_spent - self.inst_quotas_eff)))
        violations = duplicates + invalid_assignments
        feasible = violations == 0

        fitness = weighted_score - lam * quota_deviation - mu * float(violations)
        return EvaluationResult(
            fitness=round(fitness, 6),
            weighted_score=round(weighted_score, 6),
            strict_matches=strict_matches,
            partial_matches=partial_matches,
            unassigned=unassigned,
            quota_deviation=round(quota_deviation, 2),
            quota_overshoot=round(quota_overshoot, 2),
            duplicates=duplicates,
            invalid_assignments=invalid_assignments,
            violations=violations,
            feasible=feasible,
        )

    def create_state(
        self,
        assignment: np.ndarray | list[int],
        lambda_quota: float | None = None,
        mu_violation: float | None = None,
    ) -> IncrementalState:
        """Создать состояние для быстрого O(1) расчёта дельты фитнеса при локальных шагах."""
        return IncrementalState(
            self,
            assignment,
            lambda_quota=self.lambda_quota if lambda_quota is None else lambda_quota,
            mu_violation=self.mu_violation if mu_violation is None else mu_violation,
        )

    def batch_fitness(
        self,
        population: np.ndarray,
        lambda_quota: float | None = None,
        mu_violation: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Векторизованно посчитать fitness, score, quota_dev, violations для всей популяции."""
        lam = self.lambda_quota if lambda_quota is None else float(lambda_quota)
        mu = self.mu_violation if mu_violation is None else float(mu_violation)

        pop_size = population.shape[0]
        scores = np.zeros(pop_size, dtype=np.float64)
        quota_devs = np.zeros(pop_size, dtype=np.float64)
        violations = np.zeros(pop_size, dtype=np.int32)

        owner_idx = np.arange(self.n_owners)
        for p in range(pop_size):
            chrom = population[p]
            assigned_mask = chrom >= 0
            valid_idx = owner_idx[assigned_mask]
            valid_flats = chrom[assigned_mask]

            m_vals = self.match_matrix[valid_idx, valid_flats]
            invalid = int(np.sum(m_vals <= 0.0))
            scores[p] = float(np.sum(self.reward_matrix[valid_idx, valid_flats]))

            counts = np.bincount(valid_flats, minlength=self.n_flats)
            dups = int(np.sum(np.maximum(0, counts - 1)))
            violations[p] = dups + invalid

            areas = self.flat_areas[valid_flats]
            insts = self.owner_inst[valid_idx]
            spent = np.bincount(insts, weights=areas, minlength=self.n_inst)
            quota_devs[p] = float(np.sum(np.abs(spent - self.inst_quotas_eff)))

        fitness = scores - lam * quota_devs - mu * violations
        return fitness, scores, quota_devs, violations


class IncrementalState:
    """Быстрое состояние решения для O(1) инкрементальной оценки сдвига и обмена."""

    def __init__(
        self,
        problem: ApartmentProblem,
        assignment: np.ndarray | list[int],
        lambda_quota: float,
        mu_violation: float,
    ) -> None:
        self.problem = problem
        self.lam = float(lambda_quota)
        self.mu = float(mu_violation)
        self.x = np.array(assignment, dtype=np.int32, copy=True)

        self.flat_counts = np.zeros(problem.n_flats, dtype=np.int32)
        self.inst_spent = np.zeros(problem.n_inst, dtype=np.float64)
        self.score = 0.0
        self.violations = 0

        for i in range(problem.n_owners):
            a = int(self.x[i])
            if a >= 0:
                self.flat_counts[a] += 1
                m = float(problem.match_matrix[i, a])
                if m <= 0.0:
                    self.violations += 1
                else:
                    self.score += float(problem.reward_matrix[i, a])
                self.inst_spent[problem.owner_inst[i]] += float(problem.flat_areas[a])

        self.duplicates = int(np.sum(np.maximum(0, self.flat_counts - 1)))
        self.violations += self.duplicates
        self.quota_dev = float(np.sum(np.abs(self.inst_spent - problem.inst_quotas_eff)))
        self.fitness = self.score - self.lam * self.quota_dev - self.mu * self.violations

    def delta_move(self, owner_i: int, new_flat: int) -> float:
        """Вычислить точное изменение fitness при замене квартиры владельца owner_i на new_flat за O(1)."""
        old_flat = int(self.x[owner_i])
        if old_flat == new_flat:
            return 0.0

        p = self.problem
        inst = int(p.owner_inst[owner_i])
        q = float(p.inst_quotas_eff[inst])
        old_spent = float(self.inst_spent[inst])

        old_area = float(p.flat_areas[old_flat]) if old_flat >= 0 else 0.0
        new_area = float(p.flat_areas[new_flat]) if new_flat >= 0 else 0.0
        new_spent = old_spent - old_area + new_area
        d_quota = abs(new_spent - q) - abs(old_spent - q)

        old_rew = float(p.reward_matrix[owner_i, old_flat]) if old_flat >= 0 else 0.0
        new_rew = float(p.reward_matrix[owner_i, new_flat]) if new_flat >= 0 else 0.0
        d_score = new_rew - old_rew

        d_viol = 0
        if old_flat >= 0:
            if p.match_matrix[owner_i, old_flat] <= 0.0:
                d_viol -= 1
            if self.flat_counts[old_flat] > 1:
                d_viol -= 1
        if new_flat >= 0:
            if p.match_matrix[owner_i, new_flat] <= 0.0:
                d_viol += 1
            if self.flat_counts[new_flat] >= 1:
                d_viol += 1

        return d_score - self.lam * d_quota - self.mu * d_viol

    def apply_move(self, owner_i: int, new_flat: int) -> float:
        """Применить замену квартиры владельца owner_i на new_flat и вернуть delta fitness."""
        df = self.delta_move(owner_i, new_flat)
        old_flat = int(self.x[owner_i])
        if old_flat == new_flat:
            return 0.0

        p = self.problem
        inst = int(p.owner_inst[owner_i])
        q = float(p.inst_quotas_eff[inst])

        if old_flat >= 0:
            if p.match_matrix[owner_i, old_flat] <= 0.0:
                self.violations -= 1
            if self.flat_counts[old_flat] > 1:
                self.duplicates -= 1
                self.violations -= 1
            self.flat_counts[old_flat] -= 1
            self.score -= float(p.reward_matrix[owner_i, old_flat])
            old_area = float(p.flat_areas[old_flat])
        else:
            old_area = 0.0

        if new_flat >= 0:
            if p.match_matrix[owner_i, new_flat] <= 0.0:
                self.violations += 1
            if self.flat_counts[new_flat] >= 1:
                self.duplicates += 1
                self.violations += 1
            self.flat_counts[new_flat] += 1
            self.score += float(p.reward_matrix[owner_i, new_flat])
            new_area = float(p.flat_areas[new_flat])
        else:
            new_area = 0.0

        old_spent = float(self.inst_spent[inst])
        new_spent = old_spent - old_area + new_area
        self.inst_spent[inst] = new_spent
        self.quota_dev += abs(new_spent - q) - abs(old_spent - q)
        self.x[owner_i] = new_flat
        self.fitness = self.score - self.lam * self.quota_dev - self.mu * self.violations
        return df

    def delta_swap(self, owner_i: int, owner_j: int) -> float:
        """Вычислить изменение fitness при обмене квартир между owner_i и owner_j за O(1)."""
        fi = int(self.x[owner_i])
        fj = int(self.x[owner_j])
        if fi == fj:
            return 0.0

        p = self.problem
        old_rew = (float(p.reward_matrix[owner_i, fi]) if fi >= 0 else 0.0) + (
            float(p.reward_matrix[owner_j, fj]) if fj >= 0 else 0.0
        )
        new_rew = (float(p.reward_matrix[owner_i, fj]) if fj >= 0 else 0.0) + (
            float(p.reward_matrix[owner_j, fi]) if fi >= 0 else 0.0
        )
        d_score = new_rew - old_rew

        d_viol = 0
        if fi >= 0 and p.match_matrix[owner_i, fi] <= 0.0:
            d_viol -= 1
        if fj >= 0 and p.match_matrix[owner_j, fj] <= 0.0:
            d_viol -= 1
        if fj >= 0 and p.match_matrix[owner_i, fj] <= 0.0:
            d_viol += 1
        if fi >= 0 and p.match_matrix[owner_j, fi] <= 0.0:
            d_viol += 1

        inst_i = int(p.owner_inst[owner_i])
        inst_j = int(p.owner_inst[owner_j])
        d_quota = 0.0
        if inst_i != inst_j:
            ai = float(p.flat_areas[fi]) if fi >= 0 else 0.0
            aj = float(p.flat_areas[fj]) if fj >= 0 else 0.0
            si_old = float(self.inst_spent[inst_i])
            sj_old = float(self.inst_spent[inst_j])
            si_new = si_old - ai + aj
            sj_new = sj_old - aj + ai
            qi = float(p.inst_quotas_eff[inst_i])
            qj = float(p.inst_quotas_eff[inst_j])
            d_quota = (abs(si_new - qi) - abs(si_old - qi)) + (abs(sj_new - qj) - abs(sj_old - qj))

        return d_score - self.lam * d_quota - self.mu * d_viol

    def apply_swap(self, owner_i: int, owner_j: int) -> float:
        """Применить обмен квартир между owner_i и owner_j."""
        fi = int(self.x[owner_i])
        fj = int(self.x[owner_j])
        if fi == fj:
            return 0.0
        df = self.delta_swap(owner_i, owner_j)
        # Обновляем через последовательный перенос без пересчёта дубликатов
        p = self.problem
        if fi >= 0 and p.match_matrix[owner_i, fi] <= 0.0:
            self.violations -= 1
        if fj >= 0 and p.match_matrix[owner_j, fj] <= 0.0:
            self.violations -= 1
        if fj >= 0 and p.match_matrix[owner_i, fj] <= 0.0:
            self.violations += 1
        if fi >= 0 and p.match_matrix[owner_j, fi] <= 0.0:
            self.violations += 1

        old_rew = (float(p.reward_matrix[owner_i, fi]) if fi >= 0 else 0.0) + (
            float(p.reward_matrix[owner_j, fj]) if fj >= 0 else 0.0
        )
        new_rew = (float(p.reward_matrix[owner_i, fj]) if fj >= 0 else 0.0) + (
            float(p.reward_matrix[owner_j, fi]) if fi >= 0 else 0.0
        )
        self.score += new_rew - old_rew

        inst_i = int(p.owner_inst[owner_i])
        inst_j = int(p.owner_inst[owner_j])
        if inst_i != inst_j:
            ai = float(p.flat_areas[fi]) if fi >= 0 else 0.0
            aj = float(p.flat_areas[fj]) if fj >= 0 else 0.0
            qi = float(p.inst_quotas_eff[inst_i])
            qj = float(p.inst_quotas_eff[inst_j])
            si_old = float(self.inst_spent[inst_i])
            sj_old = float(self.inst_spent[inst_j])
            self.inst_spent[inst_i] = si_old - ai + aj
            self.inst_spent[inst_j] = sj_old - aj + ai
            self.quota_dev += (abs(self.inst_spent[inst_i] - qi) - abs(si_old - qi)) + (
                abs(self.inst_spent[inst_j] - qj) - abs(sj_old - qj)
            )

        self.x[owner_i] = fj
        self.x[owner_j] = fi
        self.fitness = self.score - self.lam * self.quota_dev - self.mu * self.violations
        return df
