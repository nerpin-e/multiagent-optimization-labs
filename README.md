# Мультиагентные технологии решения оптимизационных задач (ЛР 1–6)

**Автор:** Нерпин Евгений, группа 1387 (СПбГЭТУ «ЛЭТИ», ФКТИ, 01.04.02)  
**Трек:** A (сквозная учебная задача о распределении жилого фонда между институтами)  
**Вариант:** 1 (базовый полный фонд: 7 подъездов × 12 этажей × 5 квартир, 1-й этаж коммерческий, 385 жилых ячеек, 10 институтов, 256 претендентов)  

## Быстрый воспроизводимый запуск (из чистого каталога)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Детерминированная генерация сквозных данных (или проверка хеша SHA-256)
python -m run make-data --seed 42 --config configs/var1.yaml

# 2. Запуск отдельной работы (--lab 1..6) или всех 6 работ сразу
python -m run --lab 1 --seed 42 --config configs/var1.yaml
python -m run --lab all --seed 42 --config configs/var1.yaml

# 3. Быстрая проверка в усечённой конфигурации (§6.7)
python -m run --lab all --seed 42 --truncated

# 4. Запуск автотестов модели, оракула и алгоритмов
python -m pytest -v

# 5. Сборка единого отчёта DOCX (по стандарту СПбГЭТУ «ЛЭТИ» / ГОСТ 7.32-2017)
python -m src.report_docx
```

## Структура проекта

- `configs/` — параметры сквозного Варианта 1 (`var1.yaml`) и усечённого фонда (`var1_truncated.yaml`);
- `data/` — детерминированно сгенерированные наборы данных (`var1.json`, `var1_truncated.json`);
- `src/data_gen.py` — генератор фонда, квот институтов и претендентов, подсчёт SHA-256;
- `src/problem.py` — формальная модель задачи, матрица `match(i, a)`, оракул допустимости и расчёт $\Delta\varphi$ за $O(1)$;
- `src/labs/lab1_auction.py` — базовый жадный алгоритм и аукционы (первая цена, Викри, английский);
- `src/labs/lab2_metaheuristics.py` — поиск с запретами (Tabu Search) и имитация отжига (SA);
- `src/labs/lab3_genetic.py` — ГА с позиционным кодированием, матричным разрезом, самоадаптацией $p_m/\mu$ и генетической памятью;
- `src/labs/lab4_swarm.py` — роевые алгоритмы на `numpy` (PSO, PSO-Ring, непрерывный ACO, GWO, GSA), тесты Sphere/Rastrigin/Rosenbrock ($d=10$) и 5D-настройка конструктивного решателя;
- `src/labs/lab5_local_search.py` — локальный поиск (Best, First, Stochastic, VNS) и гибридные схемы ГА (`post`, `memetic`, `vns_stagnation`);
- `src/labs/lab6_hyperheuristic.py` — гиперэвристический арбитр (UCB1, по скорости прироста, портфель без обратной связи) над пулом из 5 эвристик;
- `src/experiments.py`, `src/plotting.py` — серийные расчёты и генерация графиков;
- `src/report_docx.py` — сборка отчёта `Нерпин-Е-otchet.docx`;
- `results/`, `figures/` — сохранённые метрики прогонов (JSON) и графики (PNG);
- `tests/test_all.py` — модульные и интеграционные тесты;
- `Нерпин-Е-otchet.docx` — готовый единый отчёт по ЛР 1–6.
