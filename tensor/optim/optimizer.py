from typing import Any

import numpy as np
from numba import njit
from numpy import ndarray, dtype, floating, unsignedinteger

from .optim_btree import Optim_Btree
from ..nuwa.util import tensorise, matricise
from ..nuwa import DTYPE, Node


##############################################################################
"""
Potential conflict with Optim_Tree in 2.0.0 since it highly relied on the tree structure
Should be updated in 3.0.0 using Tensor
"""
##############################################################################

class Optimizer:
    NAME = ["SGD", "Adam", "AdaMax"]

    def __init__(self, btree: Optim_Btree, name: str, dtype=DTYPE) -> None:
        self.btree = btree
        self.name = name
        self.dtype = dtype

    @property
    def btree(self):
        return self._btree

    @btree.setter
    def btree(self, btree: Optim_Btree):
        self._btree = btree

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        assert name in self.NAME, "Optimizer name must be one of: {}".format(self.NAME)
        self._name = name

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, dtype=DTYPE):
        self._dtype = dtype

    def init(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self,
                 btree: Optim_Btree,
                 lr: float,
                 momentum: float = 0.9,
                 decay: bool = False,
                 decay_rate: float = 1,
                 decay_min: float=1e-4):

        super().__init__(btree=btree, name="SGD")
        self._lr_0 = lr
        self.lr = lr
        self.momentum = momentum
        self.decay = decay
        self.decay_rate = decay_rate
        self.decay_min = decay_min

        self.nodes = None
        self.params = None
        self.momentum_buffer = None
        self.grad_buffer = None
        self.iter = None


        self.init()

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, iter: int):
        self._iter = iter

    @property
    def lr(self):
        if self.decay:
            lr = self._lr_0 * self.decay_rate / np.sqrt(self.iter)
        else:
            lr = self._lr_0

        if lr < self.decay_min:
            lr = self.decay_min
        self.lr = lr
        return lr

    @lr.setter
    def lr(self, lr: float):
        self._lr = lr

    def init(self):

        self.iter = 0
        self.params = []
        self.grad_buffer = []
        self.momentum_buffer = []

        self.nodes = self.btree.get_non_leaf_node()

        for i, node in enumerate(self.nodes):
            self.momentum_buffer.append({})
            B_t = node.get_param("B_t")
            self.momentum_buffer[-1].update({"B_t": np.zeros(B_t.shape).astype(self.dtype)})

            if self.btree.BN and node.is_inner():
                Beta = node.get_param("BN").beta
                Gamma = node.get_param("BN").gamma
                self.momentum_buffer[-1].update({"BN_beta": np.zeros(Beta.shape).astype(self.dtype)})
                self.momentum_buffer[-1].update({"BN_gamma": np.zeros(Gamma.shape).astype(self.dtype)})

            if self.btree.LN and node.is_inner():
                Beta = node.get_param("LN").beta
                Gamma = node.get_param("LN").gamma
                self.momentum_buffer[-1].update({"LN_beta": np.zeros(Beta.shape).astype(self.dtype)})
                self.momentum_buffer[-1].update({"LN_gamma": np.zeros(Gamma.shape).astype(self.dtype)})

    def step(self):
        self.iter += 1
        for i, node in enumerate(self.nodes):
            B_t = node.get_param("B_t")
            B_t_grad = node.get_buffer("B_t_grad")

            B_t, self.momentum_buffer[i]["B_t"] = self.SGD(B_t,
                                                       B_t_grad,
                                                       self.lr,
                                                       self.momentum_buffer[i]["B_t"],
                                                       self.momentum)
            node.update_param({"B_t": B_t})

            if self.btree.BN and node.is_inner():
                Beta = node.get_param("BN").beta
                Gamma = node.get_param("BN").gamma
                Beta_grad = node.get_param("BN").beta_grad
                Gamma_grad = node.get_param("BN").gamma_grad

                Beta, self.momentum_buffer[i]["BN_beta"] = self.SGD(Beta,
                                                            Beta_grad,
                                                            self.lr,
                                                            self.momentum_buffer[i]["BN_beta"],
                                                            self.momentum)
                Gamma, self.momentum_buffer[i]["BN_gamma"] = self.SGD(Gamma,
                                                             Gamma_grad,
                                                             self.lr,
                                                             self.momentum_buffer[i]["BN_gamma"],
                                                             self.momentum)
                node.get_param("BN").beta = Beta
                node.get_param("BN").gamma = Gamma

            if self.btree.LN and node.is_inner():
                Beta = node.get_param("LN").beta
                Gamma = node.get_param("LN").gamma
                Beta_grad = node.get_param("LN").beta_grad
                Gamma_grad = node.get_param("LN").gamma_grad

                Beta, self.momentum_buffer[i]["LN_beta"] = self.SGD(Beta,
                                                                    Beta_grad,
                                                                    self.lr,
                                                                    self.momentum_buffer[i]["LN_beta"],
                                                                    self.momentum)
                Gamma, self.momentum_buffer[i]["LN_gamma"] = self.SGD(Gamma,
                                                                      Gamma_grad,
                                                                      self.lr,
                                                                      self.momentum_buffer[i]["LN_gamma"],
                                                                      self.momentum)
                node.get_param("LN").beta = Beta
                node.get_param("LN").gamma = Gamma

    def zero_grad(self):
        for i, buffer in enumerate(self.grad_buffer):
            self.grad_buffer[i] = np.zeros(buffer.shape)

    @staticmethod
    @njit(fastmath=True, parallel=True, nogil=True)
    def SGD(param: np.ndarray,
            grad: np.ndarray,
            lr: float,
            momentum_buffer: np.ndarray,
            momentum: float = 0.9) -> tuple[
        ndarray[Any, dtype[unsignedinteger[Any]]], ndarray[Any, dtype[floating[Any]]]]:

        assert momentum_buffer.shape == param.shape, "Momentum shape must be the same as param shape"
        momentum_buffer = momentum * momentum_buffer + (1 - momentum) * grad
        param = param - lr * momentum_buffer
        return param, momentum_buffer



class Adam(Optimizer):
    EPSILON = 1e-8

    def __init__(self,
                 btree: Optim_Btree,
                 lr: float,
                 Beta_m: float = 0.9,
                 Beta_v: float = 0.999,
                 decay: float = 0.,
                 decay_rate: float = 1,
                 decay_min: float = 0.,
                 dtype: np.dtype = DTYPE):

        super().__init__(btree=btree, name="Adam")
        self._lr_0 = lr
        self.lr = lr
        self.Beta_m = Beta_m
        self.Beta_v = Beta_v
        self.decay = decay
        self.decay_rate = decay_rate
        self.decay_min = decay_min
        self.dtype = dtype

        self.nodes = None
        self.params = None
        self.momentum_buffer = None
        self.velocity_buffer = None
        self.grad_buffer = None
        self.iter = None

        self.init()

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, iter: int):
        self._iter = iter

    @property
    def lr(self):
        if self.decay:
            lr = self._lr_0 * self.decay_rate / np.sqrt(self.iter)
        else:
            lr = self._lr_0

        if lr < self.decay_min:
            lr = self.decay_min

        self.lr = lr
        return lr

    @lr.setter
    def lr(self, lr: float):
        self._lr = lr

    def init(self):
        self.iter = 0

        self.momentum_buffer = []
        self.velocity_buffer = []

        self.nodes = self.btree.get_non_leaf_node()

        for i, node in enumerate(self.nodes):
            self.momentum_buffer.append({})
            self.velocity_buffer.append({})
            B_t = node.get_param("B_t")
            self.momentum_buffer[-1].update({"B_t": np.zeros(B_t.shape).astype(self.dtype)})
            self.velocity_buffer[-1].update({"B_t": np.zeros(B_t.shape).astype(self.dtype)})

            if self.btree.BN and node.is_inner():
                Beta = node.get_param("BN").beta
                Gamma = node.get_param("BN").gamma
                self.momentum_buffer[-1].update({"BN_beta": np.zeros(Beta.shape).astype(self.dtype)})
                self.momentum_buffer[-1].update({"BN_gamma": np.zeros(Gamma.shape).astype(self.dtype)})
                self.velocity_buffer[-1].update({"BN_beta": np.zeros(Beta.shape).astype(self.dtype)})
                self.velocity_buffer[-1].update({"BN_gamma": np.zeros(Gamma.shape).astype(self.dtype)})

            if self.btree.LN and node.is_inner():
                Beta = node.get_param("LN").beta
                Gamma = node.get_param("LN").gamma
                self.momentum_buffer[-1].update({"LN_beta": np.zeros(Beta.shape).astype(self.dtype)})
                self.momentum_buffer[-1].update({"LN_gamma": np.zeros(Gamma.shape).astype(self.dtype)})
                self.velocity_buffer[-1].update({"LN_beta": np.zeros(Beta.shape).astype(self.dtype)})
                self.velocity_buffer[-1].update({"LN_gamma": np.zeros(Gamma.shape).astype(self.dtype)})


    def step(self):
        self.iter += 1

        for i, node in enumerate(self.nodes):
            B_t = node.get_param("B_t")
            B_t_grad = node.get_buffer("B_t_grad")
            B_t, self.momentum_buffer[i]["B_t"], self.velocity_buffer[i]["B_t"] = self.Adam(B_t,
                                                                                    B_t_grad,
                                                                                    self.lr,
                                                                                    self.iter + 1,
                                                                                    self.momentum_buffer[i]["B_t"],
                                                                                    self.velocity_buffer[i]["B_t"],
                                                                                    self.Beta_m,
                                                                                    self.Beta_v,
                                                                                    self.EPSILON)
            node.update_param({"B_t": B_t})

            if self.btree.BN and node.is_inner():
                Beta = node.get_param("BN").beta
                Gamma = node.get_param("BN").gamma
                Beta_grad = node.get_param("BN").beta_grad
                Gamma_grad = node.get_param("BN").gamma_grad

                Beta, self.momentum_buffer[i]["BN_beta"], self.velocity_buffer[i]["BN_beta"] = self.Adam(Beta,
                                                                                    Beta_grad,
                                                                                    self.lr,
                                                                                    self.iter + 1,
                                                                                    self.momentum_buffer[i]["BN_beta"],
                                                                                    self.velocity_buffer[i]["BN_beta"],
                                                                                    self.Beta_m,
                                                                                    self.Beta_v,
                                                                                    self.EPSILON)
                Gamma, self.momentum_buffer[i]["BN_gamma"], self.velocity_buffer[i]["BN_gamma"] = self.Adam(Gamma,
                                                                                                         Gamma_grad,
                                                                                                         self.lr,
                                                                                                         self.iter + 1,
                                                                                                         self.momentum_buffer[
                                                                                                             i][
                                                                                                             "BN_gamma"],
                                                                                                         self.velocity_buffer[
                                                                                                             i][
                                                                                                             "BN_gamma"],
                                                                                                         self.Beta_m,
                                                                                                         self.Beta_v,
                                                                                                         self.EPSILON)
                node.get_param("BN").beta = Beta
                node.get_param("BN").gamma = Gamma

            if self.btree.LN and node.is_inner():
                Beta = node.get_param("LN").beta
                Gamma = node.get_param("LN").gamma
                Beta_grad = node.get_param("LN").beta_grad
                Gamma_grad = node.get_param("LN").gamma_grad


                Beta, self.momentum_buffer[i]["LN_beta"], self.velocity_buffer[i]["LN_beta"] = self.Adam(Beta,
                                                                                    Beta_grad,
                                                                                    self.lr,
                                                                                    self.iter + 1,
                                                                                    self.momentum_buffer[i]["LN_beta"],
                                                                                    self.velocity_buffer[i]["LN_beta"],
                                                                                    self.Beta_m,
                                                                                    self.Beta_v,
                                                                                    self.EPSILON)

                Gamma, self.momentum_buffer[i]["LN_gamma"], self.velocity_buffer[i]["LN_gamma"] = self.Adam(Gamma,
                                                                                                         Gamma_grad,
                                                                                                         self.lr,
                                                                                                         self.iter + 1,
                                                                                                         self.momentum_buffer[
                                                                                                             i][
                                                                                                             "LN_gamma"],
                                                                                                         self.velocity_buffer[
                                                                                                             i][
                                                                                                             "LN_gamma"],
                                                                                                         self.Beta_m,
                                                                                                         self.Beta_v,
                                                                                                         self.EPSILON)
                node.get_param("LN").beta = Beta
                node.get_param("LN").gamma = Gamma



    def zero_grad(self):
        for i, buffer in enumerate(self.grad_buffer):
            self.grad_buffer[i] = np.zeros(buffer.shape)

    @staticmethod
    @njit(fastmath=True, parallel=True, nogil=True)
    def Adam(param: np.ndarray,
             grad: np.ndarray,
             lr: float,
             iter: int,
             momentum: np.ndarray,
             velocity: np.ndarray,
             Beta_m: float = 0.9,
             Beta_v: float = 0.999,
             epsilon: float = EPSILON,
             ) -> tuple[ndarray[Any, dtype[Any]] | Any, ndarray[Any, dtype[floating[Any]]], ndarray[
        Any, dtype[floating[Any]]] | float | Any]:

        assert momentum.shape == param.shape, "Momentum shape must be the same as param shape"
        assert param.shape == velocity.shape, "velocity must have the same shape as param"

        momentum = Beta_m * momentum + (1 - Beta_m) * grad
        velocity = Beta_v * velocity + (1 - Beta_v) * grad ** 2

        momentum_cor = momentum / (1 - Beta_m ** iter)
        velocity_cor = velocity / (1 - Beta_v ** iter)

        param = param - lr * momentum_cor / (np.sqrt(velocity_cor) + epsilon)

        return param, momentum, velocity


class AdaMax(Optimizer):
    EPSILON = 1e-8

    def __init__(self,
                 btree: Optim_Btree,
                 lr: float,
                 Beta_m: float = 0.9,
                 Beta_u: float = 0.999,
                 decay: float = 0.,
                 dtype: np.dtype = DTYPE):
        """
        AdaMax optimizer (Kingma & Ba, 2015), the infinity-norm variant of Adam.

        :param btree: Optim_Btree, the tree to optimize
        :param lr: float, learning rate
        :param Beta_m: float, decay rate of the first moment
        :param Beta_u: float, decay rate of the exponentially weighted infinity norm
        :param decay: float, multiplicative learning rate decay applied after each step: lr <- lr * (1 - decay)
        """

        super().__init__(btree=btree, name="AdaMax")
        self.lr = lr
        self.Beta_m = Beta_m
        self.Beta_u = Beta_u
        self.decay = decay
        self.dtype = dtype

        self.nodes = None
        self.momentum_buffer = None
        self.exp_weight_buffer = None
        self.iter = None

        self.init()

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, iter: int):
        self._iter = iter

    @property
    def lr(self):
        return self._lr

    @lr.setter
    def lr(self, lr: float):
        self._lr = lr

    def _norm_keys(self, node):
        """Normalisation layers (BN / LN) of the node whose weights are optimized."""
        keys = []
        if node.is_inner():
            if self.btree.BN:
                keys.append("BN")
            if self.btree.LN:
                keys.append("LN")
        return keys

    def init(self):
        self.iter = 0

        self.momentum_buffer = []
        self.exp_weight_buffer = []

        self.nodes = self.btree.get_non_leaf_node()

        for node in self.nodes:
            momentum, exp_weight = {}, {}
            B_t = node.get_param("B_t")
            momentum["B_t"] = np.zeros(B_t.shape).astype(self.dtype)
            exp_weight["B_t"] = np.zeros(B_t.shape).astype(self.dtype)

            for norm in self._norm_keys(node):
                layer = node.get_param(norm)
                for name in ("beta", "gamma"):
                    shape = np.shape(getattr(layer, name))
                    momentum[f"{norm}_{name}"] = np.zeros(shape).astype(self.dtype)
                    exp_weight[f"{norm}_{name}"] = np.zeros(shape).astype(self.dtype)

            self.momentum_buffer.append(momentum)
            self.exp_weight_buffer.append(exp_weight)

    def _update(self, i: int, key: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        param, self.momentum_buffer[i][key], self.exp_weight_buffer[i][key] = self.AdaMax(
            np.asarray(param, dtype=self.dtype),
            np.asarray(grad, dtype=self.dtype),
            self.lr,
            self.iter,
            self.momentum_buffer[i][key],
            self.exp_weight_buffer[i][key],
            self.Beta_m,
            self.Beta_u,
            self.EPSILON)
        return param

    def step(self):
        self.iter += 1

        for i, node in enumerate(self.nodes):
            B_t = self._update(i, "B_t", node.get_param("B_t"), node.get_buffer("B_t_grad"))
            node.update_param({"B_t": B_t})

            for norm in self._norm_keys(node):
                layer = node.get_param(norm)
                layer.beta = self._update(i, f"{norm}_beta", layer.beta, layer.beta_grad)
                layer.gamma = self._update(i, f"{norm}_gamma", layer.gamma, layer.gamma_grad)

        self.lr = self.lr * (1 - self.decay)

    def zero_grad(self):
        for node in self.nodes:
            if "B_t_grad" in node.get_buffer():
                node.update_buffer({"B_t_grad": np.zeros(node.get_buffer("B_t_grad").shape, dtype=self.dtype)})

    @staticmethod
    @njit(fastmath=True, nogil=True)
    def AdaMax(param: np.ndarray,
               grad: np.ndarray,
               lr: float,
               iter: int,
               momentum: np.ndarray,
               exp_weight: np.ndarray,
               Beta_m: float = 0.9,
               Beta_u: float = 0.999,
               epsilon: float = 1e-8,
               ) -> tuple[ndarray[Any, dtype[Any]] | Any, ndarray[Any, dtype[floating[Any]]], ndarray[
        Any, dtype[floating[Any]]] | float | Any]:

        assert momentum.shape == param.shape, "Momentum shape must be the same as param shape"
        assert param.shape == exp_weight.shape, "exponentially weight must have the same shape as param"

        momentum = Beta_m * momentum + (1 - Beta_m) * grad
        exp_weight = np.maximum(Beta_u * exp_weight, np.abs(grad))

        param = param - (lr / (1 - Beta_m ** iter)) * (momentum / (exp_weight + epsilon))

        return param, momentum, exp_weight
