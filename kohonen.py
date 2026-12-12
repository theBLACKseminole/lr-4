"""Двумерная конкурентная сеть Кохонена с обновлением только победителя."""

from dataclasses import dataclass
from math import dist, hypot, sqrt
from random import Random

Point = tuple[float, float]
FATIGUE_DECAY = 0.90
FATIGUE_STRENGTH = 0.60


def normalize(points):
    scale = max(hypot(*point) for point in points) or 1.0
    return tuple((x / scale, y / scale) for x, y in points), scale


def distance_squared(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def cluster_scores(points):
    """Силуэт для срезов иерархии со средней межкластерной связью."""
    size = len(points)
    distances = [[dist(a, b) for b in points] for a in points]
    groups = [(i,) for i in range(size)]
    scores = {}
    while len(groups) > 1:
        count = len(groups)
        if count <= min(6, size - 1):
            values = []
            for i, group in enumerate(groups):
                if len(group) == 1:
                    values.append(0.0)
                    continue
                for point in group:
                    inside = sum(distances[point][p] for p in group) / (len(group) - 1)
                    outside = min(
                        sum(distances[point][p] for p in other) / len(other)
                        for j, other in enumerate(groups) if j != i
                    )
                    values.append((outside - inside) / max(inside, outside)
                                  if max(inside, outside) else 0.0)
            scores[count] = sum(values) / size
        left, right = min(
            ((i, j) for i in range(count) for j in range(i + 1, count)),
            key=lambda pair: sum(distances[a][b] for a in groups[pair[0]]
                                 for b in groups[pair[1]]) /
            (len(groups[pair[0]]) * len(groups[pair[1]])),
        )
        groups[left] += groups.pop(right)
    return scores


def training_plan(size, neurons, epochs, seed, alpha_start=0.5):
    rng = Random(seed)
    weights = []
    while len(weights) < neurons:
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        length = hypot(x, y)
        if length > 0:
            weights.append((x / length, y / length))

    plan = []
    for epoch in range(epochs):
        progress = epoch / (epochs - 1)
        order = list(range(size))
        rng.shuffle(order)
        alpha = alpha_start * (0.04 ** progress)
        penalty = FATIGUE_STRENGTH * (1.0 - progress) ** 4
        plan.append((alpha, penalty, tuple(order)))
    return tuple(weights), tuple(plan)


@dataclass
class Trained:
    weights: tuple[Point, ...]
    wins: tuple[int, ...]


def train(points, initial, plan, *, fatigue=False):
    weights = list(initial)
    wins = [0] * len(weights)
    activity = [0.0] * len(weights)
    neurons = range(len(weights))
    for alpha, penalty, order in plan:
        for index in order:
            point = points[index]
            if fatigue:
                winner = min(neurons, key=lambda j: (
                    distance_squared(point, weights[j]) + penalty * activity[j]
                ))
                for j in neurons:
                    activity[j] *= FATIGUE_DECAY
                activity[winner] += 1.0
            else:
                winner = min(neurons, key=lambda j: distance_squared(point, weights[j]))
            x, y = weights[winner]
            weights[winner] = (x + alpha * (point[0] - x), y + alpha * (point[1] - y))
            wins[winner] += 1
    return Trained(tuple(weights), tuple(wins))


def describe(original, normalized, scale, model):
    labels = tuple(min(range(len(model.weights)), key=lambda j: distance_squared(p, model.weights[j]))
                   for p in normalized)
    rms = sqrt(sum(distance_squared(point, model.weights[j])
                   for point, j in zip(normalized, labels)) / len(labels))
    neurons = []
    for j, ((wx, wy), wins) in enumerate(zip(model.weights, model.wins)):
        members = [p for p, owner in zip(original, labels) if owner == j]
        centroid = endpoint = offset = projection_scale = None
        if members:
            centroid = tuple(sum(p[axis] for p in members) / len(members) for axis in (0, 1))
            norm_squared = wx * wx + wy * wy
            factor = 0.0
            if norm_squared:
                product = centroid[0] * wx + centroid[1] * wy
                factor = max(0.0, product / norm_squared)
            projection_scale = factor / scale
            endpoint = (factor * wx, factor * wy)
            offset = dist(centroid, endpoint)
        neurons.append({
            "neuron": j + 1,
            "weight": (wx, wy),
            "denormalized_weight": (scale * wx, scale * wy),
            "wins": wins,
            "assigned": len(members),
            "centroid": centroid,
            "endpoint": endpoint,
            "projection_scale": projection_scale,
            "projection_error": offset,
        })
    return {"labels": [j + 1 for j in labels], "rms": rms, "neurons": neurons}
