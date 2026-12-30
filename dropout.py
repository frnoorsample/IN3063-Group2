import numpy as np


# Inverted dropout
class Dropout:
    def __init__(self, rate=0.5, seed=None):
        # rate: the fraction of neurons to switch off (0 means no dropout)
        if not 0 <= rate < 1:
            raise ValueError("rate must be between 0 (included) and 1 (not included)")

        self.rate = rate
        self.rng = np.random.default_rng(seed)
        self.mask = None

    def forward(self, x, training=True):
        # At test time, the input is returned unchanged
        if not training or self.rate == 0:
            self.mask = None
            return x

        # Randomly choose which neurons to keep
        keep = 1 - self.rate
        kept_neurons = self.rng.random(x.shape) < keep

        # Scale the kept neurons up so the average output stays the same
        self.mask = kept_neurons.astype(x.dtype) / keep
        return x * self.mask

    def backward(self, grad):
        # No dropout was applied, so the gradient passes through unchanged
        if self.mask is None:
            return grad

        # The gradient only passes through the neurons that were kept
        return grad * self.mask