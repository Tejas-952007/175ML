"""Q071: Implement one-hot encoding."""

from typing import Sequence


class OneHotEncoder:
    """Encode categorical values as binary one-hot vectors."""

    def __init__(self) -> None:
        self.categories_: list[str] = []
        self.index_: dict[str, int] = {}

    def fit(self, values: Sequence[str]) -> "OneHotEncoder":
        self.categories_ = sorted(set(values))
        self.index_ = {cat: i for i, cat in enumerate(self.categories_)}
        return self

    def transform(self, values: Sequence[str]) -> list[list[int]]:
        n_cats = len(self.categories_)
        result: list[list[int]] = []
        for val in values:
            vec = [0] * n_cats
            if val in self.index_:
                vec[self.index_[val]] = 1
            result.append(vec)
        return result

    def fit_transform(self, values: Sequence[str]) -> list[list[int]]:
        return self.fit(values).transform(values)


if __name__ == "__main__":
    enc = OneHotEncoder()
    out = enc.fit_transform(["red", "blue", "green", "red"])
    assert enc.categories_ == ["blue", "green", "red"]
    assert out == [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert enc.transform(["yellow"]) == [[0, 0, 0]]
