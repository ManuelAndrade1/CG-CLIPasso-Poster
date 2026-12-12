from __future__ import annotations

import random
import time
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

from .models import normalize


def xdog(image):
    """Same normalized-image XDoG as the local CLIPasso baseline; handle flat inputs."""
    array = normalize(image)[0].permute(1, 2, 0).numpy()
    gray = rgb2gray(array)
    difference = gaussian_filter(gray, 0.8) - 0.98 * gaussian_filter(gray, 8.0)
    values = np.where(difference < -0.1, 1.0, 1.0 + np.tanh(200 * difference))
    span = float(np.ptp(values))
    if span <= 1e-12:
        return np.zeros(gray.shape, dtype=bool)
    values = (values - values.min()) / span
    return values < threshold_otsu(values)


def sample_anchors(attention, edges, valid, count, seed, temperature):
    relevance = attention * edges * valid
    positive = relevance > 0
    fallback = int(positive.sum()) < count
    if fallback:
        positive = valid.copy()
        relevance = attention * valid
    logits = relevance[positive].astype(np.float64) / temperature
    probabilities = np.zeros(relevance.shape, dtype=np.float64)
    probabilities[positive] = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    # RandomState preserves the np.random.choice algorithm used by CLIPasso.
    flat = np.random.RandomState(seed).choice(probabilities.size, size=count, replace=False, p=probabilities.ravel())
    rows, columns = np.unravel_index(flat, probabilities.shape)
    return np.column_stack([columns, rows]).astype(np.float32), probabilities, fallback


def spread_anchors(probabilities, count, seed):
    rows, columns = np.nonzero(probabilities)
    locations = np.column_stack([columns, rows])
    weights = probabilities[rows, columns]
    distance_squared = np.full(len(weights), np.inf)
    radius_squared = max(probabilities.shape) ** 2 / (4 * count)
    rng = np.random.RandomState(seed)
    selected = []
    for _ in range(count):
        adjusted = weights * np.minimum(distance_squared / radius_squared, 1)
        index = rng.choice(len(weights), p=adjusted / adjusted.sum())
        point = locations[index]
        selected.append(point)
        squared = ((locations - point) ** 2).sum(axis=1)
        np.minimum(distance_squared, squared, out=distance_squared)
    return np.asarray(selected, dtype=np.float32)


def edge_neighbors(point, pixels):
    x, y = point
    return [(x + dx, y + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dx or dy) and (x + dx, y + dy) in pixels]


def follow_edge(start, first, pixels, length):
    path = [start, first]
    visited = set(path)
    heading = np.subtract(first, start)
    distances = [0.0, np.linalg.norm(heading)]
    while distances[-1] < length:
        options = [point for point in edge_neighbors(path[-1], pixels) if point not in visited]
        if not options:
            break
        directions = np.asarray(options) - path[-1]
        steps = np.linalg.norm(directions, axis=1)
        index = np.argmax(directions @ heading / steps)
        heading = directions[index]
        path.append(options[index])
        visited.add(options[index])
        distances.append(distances[-1] + steps[index])
    return np.asarray(path), np.asarray(distances)


def edge_curves(random_lines, edges):
    """Fit each cubic to a short connected XDoG path of the control line's length."""
    curves = random_lines.copy()
    traced = [False] * len(curves)
    if not edges.any():
        return curves, traced
    skeleton = skeletonize(edges)
    nearest = distance_transform_edt(~skeleton, return_distances=False, return_indices=True)
    pixels = set(zip(*np.nonzero(skeleton.T)))
    for index, line in enumerate(random_lines):
        x, y = line[0].astype(int)
        sy, sx = nearest[:, y, x]
        start = (sx, sy)
        direction = line[-1] - line[0]
        length = np.linalg.norm(direction)
        if length < 4 or np.linalg.norm(line[0] - start) > 3:
            continue
        neighbors = edge_neighbors(start, pixels)
        neighbors.sort(key=lambda point: -np.dot(np.subtract(point, start), direction)
                       / np.linalg.norm(np.subtract(point, start)))
        for neighbor in neighbors:
            path, distances = follow_edge(start, neighbor, pixels, length)
            if distances[-1] < length:
                continue
            t = np.linspace(0, 1, int(np.ceil(length)) + 1)
            samples = np.column_stack([np.interp(t * length, distances, axis) for axis in path.T])
            basis = np.column_stack([3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2])
            residual = samples - (1 - t[:, None]) ** 3 * samples[0] - t[:, None] ** 3 * samples[-1]
            controls = np.linalg.lstsq(basis, residual, rcond=None)[0]
            curves[index] = np.vstack([samples[0], controls, samples[-1]])
            traced[index] = True
            break
    return curves, traced

