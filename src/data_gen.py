"""Детерминированный генератор данных для задачи о распределении квартир (Трек A)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PLAIN_AREAS = [99, 61, 41, 61, 99]
ELITE_AREAS = [110, 72, 47, 72, 110]
ROOMS_BY_COL = [3, 2, 1, 2, 3]


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Загрузить YAML-конфигурацию варианта."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_fund(
    plain_count: int,
    elite_count: int,
    floors: int = 12,
    corner_upgrade: bool = False,
) -> list[dict[str, Any]]:
    """Построить список квартир фонда по правилам гл. 4 и Приложения 5.

    Первый этаж — коммерческий и исключается. Нумерация ячеек:
    a = (дом - 1) * 55 + (этаж - 2) * 5 + (столбец - 1), если floors=12.
    """
    living_floors = floors - 1
    flats_per_building = living_floors * 5
    buildings = plain_count + elite_count
    fund: list[dict[str, Any]] = []
    first_elite_b = plain_count + 1

    for b in range(1, buildings + 1):
        b_type = "plain" if b <= plain_count else "elite"
        base_areas = PLAIN_AREAS if b_type == "plain" else ELITE_AREAS
        for fl in range(2, floors + 1):
            for col in range(1, 6):
                cell_id = (b - 1) * flats_per_building + (fl - 2) * 5 + (col - 1)
                area = base_areas[col - 1]
                if corner_upgrade and b == first_elite_b and col == 1:
                    area = 140
                rooms = ROOMS_BY_COL[col - 1]
                fund.append(
                    {
                        "id": cell_id,
                        "building": b,
                        "building_type": b_type,
                        "floor": fl,
                        "col": col,
                        "rooms": rooms,
                        "area": area,
                    }
                )
    return fund


def _allocate_counts_proportional(total: int, rates: list[int]) -> list[int]:
    """Распределить целое количество total пропорционально ставкам методом наибольших остатков."""
    rate_sum = sum(rates)
    exact = [total * r / rate_sum for r in rates]
    counts = [int(math.floor(x)) for x in exact]
    rem = total - sum(counts)
    order = sorted(range(len(rates)), key=lambda i: exact[i] - counts[i], reverse=True)
    for idx in order[:rem]:
        counts[idx] += 1
    return counts


def generate_dataset(config: dict[str, Any], seed_override: int | None = None) -> dict[str, Any]:
    """Сгенерировать полный детерминированный набор данных (фонд, институты, владельцы)."""
    seed = int(seed_override if seed_override is not None else config["seed"])
    rng = np.random.default_rng(seed)

    fcfg = config["fund"]
    qcfg = config["quotas"]
    ocfg = config["owners"]

    fund = build_fund(
        plain_count=int(fcfg["plain_count"]),
        elite_count=int(fcfg["elite_count"]),
        floors=int(fcfg["floors"]),
        corner_upgrade=bool(fcfg.get("corner_upgrade", False)),
    )
    total_fund_area = sum(item["area"] for item in fund)
    mean_flat_area = total_fund_area / len(fund)

    inst_entries = qcfg["institutes"]
    rates = [int(x["rates"]) for x in inst_entries]
    rate_sum = sum(rates)
    nominal_R = float(fcfg["total_area"])
    dist_target_flats = int(fcfg.get("distributed_flats_target", ocfg["count"] - 1))

    # Распределение числа претендентов по институтам пропорционально ставкам
    n_owners = int(ocfg["count"])
    owner_counts = _allocate_counts_proportional(n_owners, rates)

    statuses = list(ocfg["statuses"])
    status_mix = np.array(ocfg["status_mix"], dtype=float)
    status_mix = status_mix / status_mix.sum()
    status_weights = ocfg["status_weights"]

    rooms_choices = np.array([1, 2, 3], dtype=int)
    rooms_probs = np.array([float(ocfg["rooms_weights"][r]) for r in rooms_choices], dtype=float)
    rooms_probs = rooms_probs / rooms_probs.sum()

    pref_bld_prob = float(ocfg.get("preferred_buildings_prob", 0.6))
    pref_fl_prob = float(ocfg.get("preferred_floors_prob", 0.4))
    n_buildings = int(fcfg["buildings"])
    max_floor = int(fcfg["floors"])

    # Средние площади квартир по числу комнат в данном фонде (для рабочей квоты контингента)
    avg_area_by_rooms = {
        r: float(np.mean([fl["area"] for fl in fund if fl["rooms"] == r])) for r in (1, 2, 3)
    }

    raw_owners: list[dict[str, Any]] = []
    oid = 0
    for inst_id, cnt in enumerate(owner_counts):
        for _ in range(cnt):
            rooms = int(rng.choice(rooms_choices, p=rooms_probs))
            if rng.random() < pref_bld_prob:
                k_b = min(3, n_buildings)
                pref_b = sorted(int(x) for x in rng.choice(np.arange(1, n_buildings + 1), size=k_b, replace=False))
            else:
                pref_b = list(range(1, n_buildings + 1))

            if rng.random() < pref_fl_prob:
                span = int(rng.integers(2, 6))  # длина диапазона от 2 до 5 этажей
                fl_min = int(rng.integers(2, max_floor - span + 2))
                fl_max = fl_min + span - 1
            else:
                fl_min, fl_max = 2, max_floor

            status = str(rng.choice(statuses, p=status_mix))
            weight = float(status_weights[status])

            # Вычисляем допустимые квартиры (строгие) для первичной оценки
            strict_flats = [
                fl["id"]
                for fl in fund
                if fl["rooms"] == rooms and fl["building"] in pref_b and fl_min <= fl["floor"] <= fl_max
            ]
            raw_owners.append(
                {
                    "orig_id": oid,
                    "inst_id": inst_id,
                    "inst_name": inst_entries[inst_id]["name"],
                    "status": status,
                    "weight": weight,
                    "rooms": rooms,
                    "preferred_buildings": pref_b,
                    "floor_min": fl_min,
                    "floor_max": fl_max,
                    "strict_count": len(strict_flats),
                }
            )
            oid += 1

    # Фиксированный канонический порядок владельцев (§10.3 п.2: по статусу и числу комнат/предпочтениям)
    raw_owners.sort(
        key=lambda o: (-o["weight"], o["rooms"], tuple(o["preferred_buildings"]), o["orig_id"])
    )
    owners: list[dict[str, Any]] = []
    for idx, o in enumerate(raw_owners):
        o_copy = dict(o)
        o_copy["id"] = idx
        owners.append(o_copy)

    # Ожидаемый суммарный объём распределяемой площади для 255 плановых квартир
    avg_requested_area = float(np.mean([avg_area_by_rooms[o["rooms"]] for o in owners]))
    effective_R = round(avg_requested_area * min(n_owners, dist_target_flats), 2)

    institutions: list[dict[str, Any]] = []
    for inst_id, entry in enumerate(inst_entries):
        r_i = int(entry["rates"])
        q_nom = nominal_R * r_i / rate_sum
        q_eff = effective_R * r_i / rate_sum
        k_fund = int(math.ceil(q_nom / mean_flat_area))
        k_comm = int(math.ceil(dist_target_flats * r_i / rate_sum))
        institutions.append(
            {
                "id": inst_id,
                "name": entry["name"],
                "rates": r_i,
                "quota_nominal": round(q_nom, 2),
                "quota_effective": round(q_eff, 2),
                "commission_flats_fund": k_fund,
                "commission_flats_plan": k_comm,
                "owners_count": owner_counts[inst_id],
            }
        )

    dataset = {
        "meta": {
            "variant": config.get("variant", 1),
            "name": config.get("name", ""),
            "seed": seed,
            "total_flats": len(fund),
            "total_fund_area": total_fund_area,
            "mean_flat_area": round(mean_flat_area, 4),
            "nominal_R": nominal_R,
            "effective_R": effective_R,
            "distributed_flats_target": dist_target_flats,
            "sum_commission_fund": sum(i["commission_flats_fund"] for i in institutions),
            "sum_commission_plan": sum(i["commission_flats_plan"] for i in institutions),
            "owners_count": len(owners),
        },
        "fund": fund,
        "institutions": institutions,
        "owners": owners,
    }
    return dataset


def save_dataset(dataset: dict[str, Any], out_path: str | Path) -> str:
    """Сохранить датасет в JSON и вернуть его SHA-256."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(dataset, ensure_ascii=False, indent=2, sort_keys=False)
    out.write_text(serialized, encoding="utf-8")
    return compute_sha256(out)


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Загрузить датасет из JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_sha256(path: str | Path) -> str:
    """Посчитать SHA-256 файла."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
