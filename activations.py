import numpy as np


# Sigmoid activation function
class Sigmoid:
    def forward(self, x):
        # Limit very large values to avoid overflow in the exponential
        x = np.clip(x, -500, 500)

        # Squash every value to between 0 and 1
        self.out = 1 / (1 + np.exp(-x))
        return self.out

    def backward(self, grad):
        # Derivative of sigmoid: out * (1 - out)
        return grad * self.out * (1 - self.out)



 # ReLU activation function
class ReLU:
    def forward(self, x):
        # Remember which values are positive
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        # The gradient only passes through where the input was positive
        return grad * self.mask   


  # Softmax activation function (output layer)
class Softmax:
    def forward(self, x):
        # Subtract the largest value in each row to avoid overflow
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp = np.exp(shifted)

        # Each row becomes probabilities that add up to 1
        self.out = exp / np.sum(exp, axis=1, keepdims=True)
        return self.out

    def backward(self, grad):
        # Each output depends on every input in the same row
        row_sum = np.sum(grad * self.out, axis=1, keepdims=True)
        return self.out * (grad - row_sum)  