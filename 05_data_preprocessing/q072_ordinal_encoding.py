"""Q072: Implement ordinal encoding."""

from typing import Sequence


class OrdinalEncoder:
    """Encode ordered categorical values into integers preserving explicit rank."""

    def __init__(self, categories: Sequence[str], unknown_value: int = -1) -> None:
        self.categories = list(categories)
        self.unknown_value = unknown_value
        self.mapping_ = {cat: idx for idx, cat in enumerate(self.categories)}

    def transform(self, values: Sequence[str]) -> list[int]:
        return [self.mapping_.get(val, self.unknown_value) for val in values]

    def inverse_transform(self, encoded: Sequence[int]) -> list[str | None]:
        return [
            self.categories[i] if 0 <= i < len(self.categories) else None
            for i in encoded
        ]


if __name__ == "__main__":
    enc = OrdinalEncoder(["low", "medium", "high"])
    encoded = enc.transform(["high", "low", "medium", "extreme"])
    assert encoded == [2, 0, 1, -1]
    assert enc.inverse_transform([0, 2, -1]) == ["low", "high", None]
