"""Q070: Implement label encoding."""

from typing import Sequence


class LabelEncoder:
    """Encode target labels with integer values between 0 and n_classes - 1."""

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self.mapping_: dict[str, int] = {}

    def fit(self, labels: Sequence[str]) -> "LabelEncoder":
        self.classes_ = sorted(set(labels))
        self.mapping_ = {cls: idx for idx, cls in enumerate(self.classes_)}
        return self

    def transform(self, labels: Sequence[str]) -> list[int]:
        return [self.mapping_[lbl] for lbl in labels]

    def inverse_transform(self, encoded: Sequence[int]) -> list[str]:
        return [self.classes_[idx] for idx in encoded]

    def fit_transform(self, labels: Sequence[str]) -> list[int]:
        return self.fit(labels).transform(labels)


if __name__ == "__main__":
    enc = LabelEncoder()
    y = ["cat", "dog", "bird", "cat"]
    encoded = enc.fit_transform(y)
    assert encoded == [1, 2, 0, 1]
    assert enc.inverse_transform(encoded) == y
