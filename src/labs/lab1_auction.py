"""Лабораторная работа 1. Жадный алгоритм (базовая линия) и аукционные подходы."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.problem import ApartmentProblem, EvaluationResult


@dataclass
class AuctionResult:
    """Результат работы жадного алгоритма или аукциона."""

    method: str
    assignment: np.ndarray
    eval_res: EvaluationResult
    rounds: int
    messages: int
    elapsed_sec: float
    history_quota_dev: list[float]
    history_assigned: list[int]
    sample_log: list[dict[str, Any]]


def run_greedy(
    problem: ApartmentProblem,
    lambda_quota: float = 0.0,
    weight_scale: float = 1.0,
    rarity_scale: float = 1.0,
    use_fallback: bool = True,
) -> AuctionResult:
    """Жадный алгоритм (базовая линия по §5.3 и §18.4).

    Сортировка владельцев по (вес статуса убыв., число допустимых квартир возр.),
    затем выбор лучшей свободной квартиры. При наличии параметра theta из ЛР 4
    может учитывать штраф перерасхода квоты, масштаб веса и редкость вариантов.
    """
    t0 = time.perf_counter()
    n_owners = problem.n_owners
    n_flats = problem.n_flats

    # Сортировка: высокий приоритет и дефицит допустимых квартир идут первыми
    order = sorted(
        range(n_owners),
        key=lambda i: (
            -(problem.owner_weights[i] * weight_scale),
            len(problem.admissible_strict[i]) * rarity_scale,
            i,
        ),
    )

    assignment = np.full(n_owners, -1, dtype=np.int32)
    taken = np.zeros(n_flats, dtype=bool)
    inst_spent = np.zeros(problem.n_inst, dtype=np.float64)
    hist_q: list[float] = []
    hist_a: list[int] = []
    assigned_cnt = 0

    def _pick_flat(i: int, candidate_list: list[int]) -> int:
        best_flat = -1
        best_val = -1e18
        inst = int(problem.owner_inst[i])
        q = float(problem.inst_quotas_eff[inst])
        w = float(problem.owner_weights[i]) * weight_scale
        for a in candidate_list:
            if taken[a]:
                continue
            m = float(problem.match_matrix[i, a])
            area = float(problem.flat_areas[a])
            over = max(0.0, inst_spent[inst] + area - q)
            # Если lambda_quota == 0, выбираем максимальное совпадение и меньший остаток площади/этаж
            val = w * m - lambda_quota * over - 1e-4 * area
            if val > best_val:
                best_val = val
                best_flat = a
        return best_flat

    # Проход 1: строгие хотелки
    unassigned_pass1: list[int] = []
    for step_idx, i in enumerate(order):
        fl = _pick_flat(i, problem.admissible_strict[i])
        if fl >= 0:
            assignment[i] = fl
            taken[fl] = True
            inst_spent[problem.owner_inst[i]] += float(problem.flat_areas[fl])
            assigned_cnt += 1
        else:
            unassigned_pass1.append(i)
        if (step_idx + 1) % 20 == 0 or step_idx == n_owners - 1:
            hist_q.append(float(np.sum(np.abs(inst_spent - problem.inst_quotas_eff))))
            hist_a.append(assigned_cnt)

    # Проход 2: частичное совпадение для оставшихся без квартиры (при разрешении fallback)
    if use_fallback and unassigned_pass1:
        for i in unassigned_pass1:
            fl = _pick_flat(i, problem.admissible_all[i])
            if fl >= 0:
                assignment[i] = fl
                taken[fl] = True
                inst_spent[problem.owner_inst[i]] += float(problem.flat_areas[fl])
                assigned_cnt += 1
        hist_q.append(float(np.sum(np.abs(inst_spent - problem.inst_quotas_eff))))
        hist_a.append(assigned_cnt)

    elapsed = time.perf_counter() - t0
    eval_res = problem.oracle_evaluate(assignment)
    return AuctionResult(
        method="greedy",
        assignment=assignment,
        eval_res=eval_res,
        rounds=1,
        messages=n_owners,
        elapsed_sec=elapsed,
        history_quota_dev=hist_q,
        history_assigned=hist_a,
        sample_log=[],
    )


def _agent_valuation(
    problem: ApartmentProblem,
    owner_i: int,
    flat_a: int,
    inst_spent: np.ndarray,
    lambda_bid: float,
    rarity_bonus: float,
) -> float:
    """Ценность квартиры для агента-владельца (формула §8.5 + учёт дефицита)."""
    inst = int(problem.owner_inst[owner_i])
    q = float(problem.inst_quotas_eff[inst])
    w = float(problem.owner_weights[owner_i])
    m = float(problem.match_matrix[owner_i, flat_a])
    if m <= 0.0:
        return -1e9
    area = float(problem.flat_areas[flat_a])
    # Штраф «страха перерасхода» квоты института и лёгкое поощрение заполнения недобора квоты
    overshoot = max(0.0, float(inst_spent[inst]) + area - q)
    undershoot = max(0.0, q - float(inst_spent[inst]))
    deficit_term = 0.002 * min(area, undershoot)
    # Бонус редкости: если у владельца мало альтернатив, его готовность бороться выше
    n_alt = max(1, len(problem.admissible_strict[owner_i]))
    scarcity = rarity_bonus / np.sqrt(n_alt)
    return w * m + deficit_term + scarcity - lambda_bid * overshoot


def run_auction(
    problem: ApartmentProblem,
    auction_type: str = "vickrey",
    seed: int = 42,
    lambda_bid: float = 0.035,
    rarity_bonus: float = 0.25,
    english_step: float = 0.05,
    max_rounds: int = 1000,
    use_fallback: bool = True,
) -> AuctionResult:
    """Многораундовый аукцион распределения квартир между агентами-претендентами.

    Поддерживаются три механизма (§3.3.7 и §8.4):
      - 'english': английский аукцион с повышением цены до единственного претендента;
      - 'first_price': закрытый аукцион первой цены со стратегическим сглаживанием ставок;
      - 'vickrey': аукцион второй цены (правдивые ставки, оплата по второй цене).
    """
    if auction_type not in {"english", "first_price", "vickrey"}:
        raise ValueError(f"Неизвестный тип аукциона: {auction_type}")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n_owners = problem.n_owners
    n_flats = problem.n_flats
    assignment = np.full(n_owners, -1, dtype=np.int32)
    taken = np.zeros(n_flats, dtype=bool)
    inst_spent = np.zeros(problem.n_inst, dtype=np.float64)

    # Для закрытой первой цены агенты чуть занижают ставку (коэф. правдивости ~ 0.85..0.95),
    # в Викри и английском ставят полную истинную ценность
    bid_shading = rng.uniform(0.84, 0.96, size=n_owners) if auction_type == "first_price" else np.ones(n_owners)

    # Порядок выставления лотов-квартир на торги зависит от seed (честное распределение конкуренции)
    # Сначала разыгрываются 1-комнатные и элитные лоты с ненулевым спросом, затем остальные
    flat_order = np.arange(n_flats, dtype=np.int32)
    rng.shuffle(flat_order)

    # Претенденты для каждого лота (сначала строгий проход, затем при необходимости добор)
    strict_bidders_by_flat: list[list[int]] = [[] for _ in range(n_flats)]
    soft_bidders_by_flat: list[list[int]] = [[] for _ in range(n_flats)]
    for i in range(n_owners):
        for a in problem.admissible_strict[i]:
            strict_bidders_by_flat[a].append(i)
        if use_fallback:
            for a in problem.admissible_all[i]:
                if not problem.strict_mask[i, a]:
                    soft_bidders_by_flat[a].append(i)

    rounds = 0
    messages = 0
    assigned_cnt = 0
    hist_q: list[float] = []
    hist_a: list[int] = []
    sample_log: list[dict[str, Any]] = []

    def _run_phase(bidders_map: list[list[int]], phase_name: str) -> None:
        nonlocal rounds, messages, assigned_cnt
        for a in flat_order:
            if rounds >= max_rounds or assigned_cnt >= n_owners:
                break
            if taken[a]:
                continue
            candidates = [i for i in bidders_map[a] if assignment[i] == -1]
            if not candidates:
                continue

            rounds += 1
            # Вычисление истинной ценности и ставки каждого претендента
            vals = np.array(
                [
                    _agent_valuation(problem, i, a, inst_spent, lambda_bid, rarity_bonus)
                    for i in candidates
                ],
                dtype=np.float64,
            )
            bids = vals * bid_shading[candidates]
            # Небольшой детерминированный джиттер от seed только при абсолютно точных ничьих
            bids_tie = bids + rng.uniform(0.0, 1e-6, size=len(candidates))

            # Фильтруем кандидатов с положительной ставкой
            pos_mask = vals > -0.5
            if not np.any(pos_mask):
                continue

            if auction_type == "english":
                # Итеративное повышение цены шагами english_step до 1 победителя
                valid_idx = np.where(pos_mask)[0]
                active = valid_idx
                # Начальная цена — чуть ниже минимальной из положительных ценностей, чтобы избежать лишних 100 пустых шагов
                price = max(0.0, float(np.min(vals[active])))
                messages += len(active)  # стартовые заявки
                sub_steps = 0
                while len(active) > 1 and sub_steps < 50:
                    price += english_step
                    next_active = active[vals[active] >= price]
                    if len(next_active) == 0:
                        # Никто не подтвердил повышение — разыгрываем среди оставшихся на предыдущем шаге
                        break
                    messages += len(next_active)
                    active = next_active
                    sub_steps += 1
                # Среди оставшихся побеждает агент с максимальной истинной ценностью (при ничьей — tie-break)
                best_local = active[int(np.argmax(vals[active] + rng.uniform(0.0, 1e-6, size=len(active))))]
                winner_i = candidates[int(best_local)]
                win_bid = float(vals[best_local])
                pay_price = float(price - english_step if sub_steps > 0 else price)
            elif auction_type == "first_price":
                messages += len(candidates)
                best_local = int(np.argmax(bids_tie))
                winner_i = candidates[best_local]
                win_bid = float(bids[best_local])
                pay_price = win_bid
            else:  # vickrey
                messages += len(candidates)
                order_idx = np.argsort(-bids_tie)
                best_local = int(order_idx[0])
                winner_i = candidates[best_local]
                win_bid = float(bids[best_local])
                pay_price = float(bids[int(order_idx[1])]) if len(order_idx) > 1 else win_bid

            assignment[winner_i] = int(a)
            taken[a] = True
            inst_spent[problem.owner_inst[winner_i]] += float(problem.flat_areas[a])
            assigned_cnt += 1

            if len(sample_log) < 15:
                sample_log.append(
                    {
                        "round": rounds,
                        "phase": phase_name,
                        "flat_id": int(a),
                        "building": int(problem.flat_buildings[a]),
                        "floor": int(problem.flat_floors[a]),
                        "rooms": int(problem.flat_rooms[a]),
                        "area": float(problem.flat_areas[a]),
                        "winner_owner": int(winner_i),
                        "winner_inst": problem.institutions[int(problem.owner_inst[winner_i])]["name"],
                        "n_bidders": len(candidates),
                        "win_bid": round(win_bid, 4),
                        "pay_price": round(pay_price, 4),
                    }
                )

            if rounds % 20 == 0:
                hist_q.append(float(np.sum(np.abs(inst_spent - problem.inst_quotas_eff))))
                hist_a.append(assigned_cnt)

    _run_phase(strict_bidders_by_flat, "strict")
    if use_fallback and assigned_cnt < n_owners and rounds < max_rounds:
        _run_phase(soft_bidders_by_flat, "fallback")

    hist_q.append(float(np.sum(np.abs(inst_spent - problem.inst_quotas_eff))))
    hist_a.append(assigned_cnt)

    elapsed = time.perf_counter() - t0
    eval_res = problem.oracle_evaluate(assignment)
    return AuctionResult(
        method=f"auction_{auction_type}",
        assignment=assignment,
        eval_res=eval_res,
        rounds=rounds,
        messages=messages,
        elapsed_sec=elapsed,
        history_quota_dev=hist_q,
        history_assigned=hist_a,
        sample_log=sample_log,
    )
