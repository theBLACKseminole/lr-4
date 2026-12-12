"""Лабораторная работа № 4. Запуск: python3 main.py --help."""

import argparse
import csv
import json
from pathlib import Path
from platform import python_version
from statistics import median
from time import perf_counter_ns

from kohonen import (FATIGUE_DECAY, FATIGUE_STRENGTH, cluster_scores, describe,
                     normalize, train, training_plan)
from plots import charts
from math import dist, isfinite

BASE = Path(__file__).resolve().parent

MODES = ("wta", "fatigue")
LABELS = {"wta": "Классический WTA", "fatigue": "WTA с утомляемостью"}


def compare(raw, clusters, epochs, seed, repeats):
    normalized, scale = normalize(raw)
    initial, plan = training_plan(len(raw), clusters, epochs, seed)
    times = {mode: [] for mode in MODES}
    latest = {}
    for mode in MODES:
        train(normalized, initial, plan, fatigue=mode == "fatigue")
    for repeat in range(repeats):
        for mode in MODES if repeat % 2 == 0 else MODES[::-1]:
            start = perf_counter_ns()
            latest[mode] = train(normalized, initial, plan, fatigue=mode == "fatigue")
            times[mode].append((perf_counter_ns() - start) / 1_000_000)
    methods = {}
    for mode in MODES:
        methods[mode] = describe(raw, normalized, scale, latest[mode])
        methods[mode]["mse"] = methods[mode]["rms"] ** 2
        methods[mode]["median_ms"] = median(times[mode])
        methods[mode]["times_ms"] = times[mode]
    return {
        "scale": scale, "initial_weights": initial, "normalized_points": normalized,
        "alpha_first": plan[0][0], "alpha_last": plan[-1][0], "methods": methods,
    }


def load_sessions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw = [(float(r["energy"]), float(r["novelty"])) for r in csv.DictReader(stream)]
    if not all(isfinite(x) and 0 <= x <= 100 for p in raw for x in p):
        raise ValueError("Оценки должны лежать в диапазоне от 0 до 100")
    if len(set(raw)) < 3:
        raise ValueError("Для расчёта силуэта нужны хотя бы три разные точки")
    return raw


def load_variant(path, variant):
    """Матрица x1,x2. Если есть столбец variant, берём только нужные строки."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"x1", "x2"}.issubset(rows.fieldnames or ()):
            raise ValueError("Для варианта нужны столбцы x1,x2")
        raw = [(float(row["x1"]), float(row["x2"])) for row in rows
               if "variant" not in row or int(row["variant"]) == variant]
    if len(set(raw)) < 3 or not all(isfinite(x) for p in raw for x in p):
        raise ValueError(f"Для варианта {variant} нужны минимум три разные точки с конечными координатами")
    return raw


def stability(raw, k, epochs, runs=20, positive=False):
    """Проверка влияния начальных весов и порядка предъявления точек."""
    z, scale = normalize(raw)
    rows = []
    for seed in range(runs):
        initial, plan = training_plan(len(raw), k, epochs, seed)
        if positive:
            initial = [(abs(a), abs(b)) for a, b in initial]
        for mode in MODES:
            net = train(z, initial, plan, fatigue=mode == "fatigue")
            result = describe(raw, z, scale, net)
            rows.append(dict(seed=seed, mode=mode, active=len(set(result["labels"])),
                             rms=result["rms"], labels=result["labels"]))
    return rows


def playlist(center):
    # Интерпретация после обучения. Границы не участвуют в выборе победителя.
    energy, novelty = center
    return (("Спокойная" if energy < 50 else "Энергичная") +
            (" музыка знакомых исполнителей" if novelty < 50 else " музыка новых исполнителей"))


def recommend(point, result):
    z = tuple(x / result["scale"] for x in point)
    active = [n for n in result["methods"]["fatigue"]["neurons"] if n["assigned"]]
    winner = min(active, key=lambda n: dist(z, n["weight"]))
    return {"input": point, "neuron": winner["neuron"], "center": winner["centroid"],
            "playlist": playlist(winner["centroid"]), "distance": dist(z, winner["weight"])}


def save(folder, raw, result):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    methods = result["methods"]
    with (folder / "assignments.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        matrix = "variant" in result
        axes = ("x1", "x2") if matrix else ("energy", "novelty")
        extra = () if matrix else ("playlist",)
        writer.writerow(("id", *axes, "z1", "z2", *MODES, *extra))
        for i, ((x, y), (a, b)) in enumerate(zip(raw, result["normalized_points"])):
            j, k = (methods[m]["labels"][i] for m in MODES)
            center = methods["fatigue"]["neurons"][k - 1]["centroid"]
            extra = () if matrix else (playlist(center),)
            writer.writerow((i + 1, x, y, f"{a:.8f}", f"{b:.8f}", j, k, *extra))
    charts(folder, raw, result)


def main():
    parser = argparse.ArgumentParser(description="ЛР4. Сеть Кохонена, вариант № 13 и пример музыкальных рекомендаций")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--variant", type=int, help="номер варианта из методички (по умолчанию 13)")
    mode.add_argument("--music", action="store_true", help="пример музыкальных рекомендаций")
    parser.add_argument("--data", type=Path, help="CSV с x1,x2 для варианта или energy,novelty для музыки")
    parser.add_argument("--output", type=Path, help="папка результатов")
    parser.add_argument("--seed", type=int, default=2026, help="начальное число генератора")
    parser.add_argument("--epochs", type=int, default=150, help="число эпох")
    parser.add_argument("--repeats", type=int, default=21, help="число замеров на метод")
    parser.add_argument("--query", type=float, nargs=2,
                        metavar=("ЭНЕРГИЯ", "НОВИЗНА"), help="две оценки слушателя от 0 до 100")
    args = parser.parse_args()
    if args.variant is None and not args.music and args.query is None:
        args.variant = 13
    if args.repeats < 1 or args.epochs < 2:
        parser.error("Нужны хотя бы один замер и две эпохи")
    if args.variant is not None:
        if args.variant < 1 or args.query is not None:
            parser.error("Нужен положительный номер варианта без музыкального запроса")
        path = args.data or BASE / f"variant_{args.variant}.csv"
        if not args.data and not path.exists() and (BASE / "variants.csv").exists():
            path = BASE / "variants.csv"
        folder = args.output or BASE / "results" / f"variant_{args.variant}"
    else:
        args.query = args.query or (82, 68)
        if not all(0 <= v <= 100 for v in args.query):
            parser.error("Обе оценки должны быть от 0 до 100")
        path = args.data or BASE / "sessions.csv"
        folder = args.output or BASE / "results" / "music"
    try:
        raw = load_variant(path, args.variant) if args.variant else load_sessions(path)
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as error:
        parser.error(f"Ошибка чтения данных ({error})")
    scores = cluster_scores(raw)
    k = max((i for i in sorted(scores) if i <= len(set(raw))), key=scores.get)
    result = compare(raw, k, args.epochs, args.seed, args.repeats)
    result.update(points=raw, clusters=k, silhouette=scores, seed=args.seed, epochs=args.epochs,
                  repeats=args.repeats, python=python_version(), fatigue_decay=FATIGUE_DECAY,
                  fatigue_strength=FATIGUE_STRENGTH, stability=stability(raw, k, args.epochs))
    if args.variant:
        result["variant"] = args.variant
        print(f"Вариант № {args.variant}. Объектов: {len(raw)}.")
    else:
        result["positive_starts"] = stability(raw, k, args.epochs, positive=True)
        answer = recommend(args.query, result)
        result["recommendation"] = answer
        print(f"Сеансов: {len(raw)}.")
    save(folder, raw, result)
    print(f"Выходных нейронов: {k}. Эпох: {args.epochs}.")
    print("Силуэт:", ", ".join(f"k={i} → {scores[i]:.3f}" for i in sorted(scores)))
    for mode, model in result["methods"].items():
        counts = [n["assigned"] for n in model["neurons"]]
        runs = [r for r in result["stability"] if r["mode"] == mode]
        full = sum(r["active"] == k for r in runs)
        print(f"{LABELS[mode]}: {counts}, RMSE = {model['rms']:.5f}, "
              f"медиана {model['median_ms']:.3f} мс. Все нейроны заняты в {full}/{len(runs)} запусках.")
    if not args.variant:
        print(f"Запрос {tuple(args.query)} → нейрон {answer['neuron']}. {answer['playlist']}.")
    print(f"Графики и таблицы: {folder}")


if __name__ == "__main__":
    main()
