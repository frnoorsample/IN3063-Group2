import numpy as np


# Stochastic Gradient Descent (SGD)
class SGD:
    def __init__(self, lr=0.01):
        # Set the learning rate, which controls the size of each update
        self.lr = lr

    def step(self, params, grads):
        # params: list of weights and biases
        # grads: corresponding gradients calculated during backpropagation

        # Pair each parameter with its corresponding gradient
        for param, grad in zip(params, grads):

            # Apply the SGD update rule: w_new = w_old - lr * grad
    
            param -= self.lr * grad

# Stochastic Gradient Descent with Momentum
class SGDMomentum:
    def __init__(self, lr=0.01, beta=0.9):
        # Set the learning rate and momentum coefficient
        self.lr = lr
        self.beta = beta

        # Velocity will store the moving average of gradients
        self.velocity = None

    def step(self, params, grads):
        # Initialise velocity to zero for each parameter
        # This is only done during the first update
        if self.velocity is None:
            self.velocity = [np.zeros_like(param) for param in params]

        for i, (param, grad) in enumerate(zip(params, grads)):

            # Calculate the moving average of past and current gradients
            self.velocity[i] = (
                self.beta * self.velocity[i]
                + (1 - self.beta) * grad
            )

            # Update the parameter using the calculated velocity
            param -= self.lr * self.velocity[i]