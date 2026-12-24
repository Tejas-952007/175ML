"""Early stopping monitor for iterative model training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """Stop training when monitored validation loss stops improving."""

    patience: int = 3
    min_delta: float = 1e-4
    best_loss: float = float("inf")
    counter: int = 0
    best_epoch: int = -1
    should_stop: bool = False

    def step(self, val_loss: float, epoch: int) -> bool:
        """Update state with current validation loss; return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            return False

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return self.should_stop


if __name__ == "__main__":
    val_losses = [0.90, 0.75, 0.62, 0.60, 0.61, 0.62, 0.63]
    stopper = EarlyStopping(patience=3, min_delta=1e-3)

    stopped_epoch = None
    for epoch, loss in enumerate(val_losses):
        if stopper.step(loss, epoch):
            stopped_epoch = epoch
            break

    assert stopper.should_stop is True
    assert stopper.best_epoch == 3
    assert stopper.best_loss == 0.60
    assert stopped_epoch == 6
    print(f"Q157 passed | Stopped at epoch {stopped_epoch}, best_epoch={stopper.best_epoch}")
