"""Compare multiple models using k-fold cross-validation scores."""

import math
from collections.abc import Callable, Sequence


def cross_val_scores(
    model_fn: Callable[[list[tuple[float, ...]], list[float], list[tuple[float, ...]]], list[float]],
    X: Sequence[tuple[float, ...]],
    y: Sequence[float],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    k: int = 5,
) -> list[float]:
    """Run k-fold cross-validation and return per-fold metric scores."""
    if k < 2 or k > len(X):
        raise ValueError("k must be between 2 and len(X).")
    fold_size = len(X) // k
    scores: list[float] = []
    for i in range(k):
        start, end = i * fold_size, (i + 1) * fold_size if i < k - 1 else len(X)
        X_val = list(X[start:end])
        y_val = list(y[start:end])
        X_train = list(X[:start]) + list(X[end:])
        y_train = list(y[:start]) + list(y[end:])
        preds = model_fn(X_train, y_train, X_val)
        scores.append(metric_fn(y_val, preds))
    return scores


def compare_models(
    models: dict[str, Callable[[list[tuple[float, ...]], list[float], list[tuple[float, ...]]], list[float]]],
    X: Sequence[tuple[float, ...]],
    y: Sequence[float],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    k: int = 5,
) -> list[tuple[str, float, float]]:
    """Return models sorted by mean CV score descending: [(name, mean, std), ...]."""
    results: list[tuple[str, float, float]] = []
    for name, fn in models.items():
        scores = cross_val_scores(fn, X, y, metric_fn, k=k)
        mean = sum(scores) / len(scores)
        std = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
        results.append((name, mean, std))
    return sorted(results, key=lambda item: item[1], reverse=True)


if __name__ == "__main__":
    X = [(float(i),) for i in range(10)]
    y = [2.0 * i + 1.0 for i in range(10)]

    def mean_baseline(_xt: list[tuple[float, ...]], yt: list[float], xv: list[tuple[float, ...]]) -> list[float]:
        m = sum(yt) / len(yt)
        return [m] * len(xv)

    def linear_fit(xt: list[tuple[float, ...]], yt: list[float], xv: list[tuple[float, ...]]) -> list[float]:
        mx = sum(x[0] for x in xt) / len(xt)
        my = sum(yt) / len(yt)
        slope = sum((x[0] - mx) * (yi - my) for x, yi in zip(xt, yt)) / sum((x[0] - mx) ** 2 for x in xt)
        intercept = my - slope * mx
        return [slope * x[0] + intercept for x in xv]

    neg_mse = lambda yt, yp: -sum((a - b) ** 2 for a, b in zip(yt, yp)) / len(yt)
    ranking = compare_models({"mean": mean_baseline, "linear": linear_fit}, X, y, neg_mse, k=5)
    assert ranking[0][0] == "linear"
    assert abs(ranking[0][1]) < 1e-12
    assert ranking[1][0] == "mean" and ranking[1][1] < -1.0
    print("q120_compare_models_cv.py: all assertions passed.")
