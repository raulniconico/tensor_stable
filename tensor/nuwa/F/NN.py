import numpy as np

from ...nuwa import DTYPE


class BatchNorm:
    def __init__(self, d, epsilon=1e-5, momentum=0.9, dtype=DTYPE):
        """
        Initialize Batch Normalization.
        :param d: Dimension of the input features.
        :param epsilon: Small constant to avoid division by zero.
        :param momentum: Momentum for running mean and variance.
        """
        self.d = d
        self.epsilon = epsilon
        self.momentum = momentum

        self.gamma = np.ones(d).astype(DTYPE)  # Scale parameter
        self.beta = np.zeros(d).astype(DTYPE)  # Shift parameter

        self.running_mean = np.zeros(d).astype(DTYPE)
        self.running_var = np.zeros(d).astype(DTYPE)
        self.dtype = dtype

    def __call__(self, U_t):
        return self.forward(U_t)

    def forward(self, x, training=True):
        """
        Forward pass for Batch Normalization.
        :param x: Input array of shape (N, d).
        :param training: Whether the forward pass is in training mode.
        :return: Normalized output of shape (N, d).
        """
        if training:
            self.batch_mean = np.mean(x, axis=0)
            self.batch_var = np.var(x, axis=0)

            self.x_normalized = (x - self.batch_mean) / np.sqrt(self.batch_var + self.epsilon)
            out = self.gamma * self.x_normalized + self.beta

            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.batch_mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.batch_var
        else:
            x_normalized = (x - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
            out = self.gamma * x_normalized + self.beta

        return out.astype(DTYPE)

    def backward(self, dout):
        """
        Backward pass for Batch Normalization.
        :param dout: Upstream gradients of shape (N, d).
        :return: Gradient w.r.t input x of shape (N, d).
        """
        N, d = dout.shape

        # Gradients of scale and shift parameters
        self.gamma_grad = np.sum(dout * self.x_normalized, axis=0)
        self.beta_grad = np.sum(dout, axis=0)

        # Gradient of the normalized input
        dx_normalized = dout * self.gamma

        # Gradient w.r.t variance
        dvar = np.sum(dx_normalized * (self.batch_mean - dout) * -0.5 * (self.batch_var + self.epsilon) ** -1.5, axis=0)

        # Gradient w.r.t mean
        dmean = np.sum(dx_normalized * -1 / np.sqrt(self.batch_var + self.epsilon), axis=0)
        dmean += dvar * np.sum(-2 * (self.x_normalized), axis=0) / N

        # Gradient w.r.t input
        dx = dx_normalized / np.sqrt(self.batch_var + self.epsilon)
        dx += dvar * 2 * (self.batch_mean - dout) / N
        dx += dmean / N

        return dx.astype(DTYPE)


class LayerNorm:
    def __init__(self, d, epsilon=1e-5, dtype=DTYPE):
        """
        Layer Normalization

        Parameters
        ----------
        d : int
            Feature dimension.
        epsilon : float
            Small constant for numerical stability.
        dtype : np.dtype
            Data type for parameters.
        """
        self.d = d
        self.epsilon = epsilon
        self.dtype = dtype

        # Learnable parameters
        self.gamma = np.ones(d, dtype=dtype)
        self.beta = np.zeros(d, dtype=dtype)

        # Parameter gradients
        self.gamma_grad = np.zeros_like(self.gamma)
        self.beta_grad = np.zeros_like(self.beta)

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        """
        Forward pass.

        Parameters
        ----------
        x : ndarray, shape (N, d)

        Returns
        -------
        out : ndarray, shape (N, d)
        """
        self.x = x

        # Statistics per sample
        self.mean = np.mean(x, axis=1, keepdims=True)
        self.var = np.var(x, axis=1, keepdims=True)

        self.centered = x - self.mean
        self.inv_std = 1.0 / np.sqrt(self.var + self.epsilon)

        self.x_norm = self.centered * self.inv_std

        out = self.gamma * self.x_norm + self.beta

        return out

    def backward(self, grad_out):

        d = grad_out.shape[1]

        # Parameter gradients
        self.gamma_grad = np.sum(
            grad_out * self.x_norm,
            axis=0
        )

        self.beta_grad = np.sum(
            grad_out,
            axis=0
        )

        # Gradient wrt normalized input
        dxhat = grad_out * self.gamma

        # Compact LayerNorm gradient
        grad_input = (
            self.inv_std
            * (
                dxhat
                - np.mean(dxhat, axis=1, keepdims=True)
                - self.x_norm
                * np.mean(
                    dxhat * self.x_norm,
                    axis=1,
                    keepdims=True
                )
            )
        )

        return grad_input.astype(self.dtype)


class Activation:
    """
    Activation function
    It is a wrapper around the activation function that can be used in the optim.tree

    The child class of Activation should implement the gradient function: grad and __call__ function.
    It should also need to specify the name of activation
    """
    def __init__(self, name: str):
        self.name = name

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    def grad(self, *args, **kwargs):
        raise NotImplementedError


class ReLU(Activation):
    """
    ReLu activation function: f = max(0., X)
    """
    def __init__(self):
        super(ReLU, self).__init__("ReLU")

    def __call__(self, X: np.ndarray):
        return np.maximum(0., X)

    def grad(self, X, grad):
        grad[np.where(X < 0)] = 0
        return grad


"""implemented activation functions"""
ACTIVATIONS = {"ReLU": ReLU}