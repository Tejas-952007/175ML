"""Q081: Implement Simple Linear Regression."""

from typing import Sequence


class SimpleLinearRegression:
    """Ordinary least squares linear regression for a single feature."""

    def __init__(self) -> None:
        self.slope_: float = 0.0
        self.intercept_: float = 0.0

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "SimpleLinearRegression":
        n = len(x)
        if n != len(y) or n < 2:
            raise ValueError("x and y must have equal length >= 2")
        mx = sum(x) / n
        my = sum(y) / n
        num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
        den = sum((xi - mx) ** 2 for xi in x)
        if den == 0.0:
            raise ValueError("variance of x must be non-zero")
        self.slope_ = num / den
        self.intercept_ = my - self.slope_ * mx
        return self

    def predict(self, x: Sequence[float]) -> list[float]:
        return [self.slope_ * xi + self.intercept_ for xi in x]


if __name__ == "__main__":
    model = SimpleLinearRegression().fit([1, 2, 3, 4], [3, 5, 7, 9])
    assert abs(model.slope_ - 2.0) < 1e-9
    assert abs(model.intercept_ - 1.0) < 1e-9
    preds = model.predict([5, 6])
    assert abs(preds[0] - 11.0) < 1e-9 and abs(preds[1] - 13.0) < 1e-9
