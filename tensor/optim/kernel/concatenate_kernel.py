import numpy as np
from numba import prange, njit

from tensor.nuwa import reconstruction_polynomial, DTYPE
from tensor.nuwa import Node
from .kernel import Kernel

"""
Concatenate kernel

The indices are propagated by the dimension.
"""

class Concatenate_Kernel(Kernel):
    """
    IN PROGRAMING

    """

    def __init__(self):
        super().__init__(name="Concatenate_Kernel")


    @staticmethod
    def node_forward(self: Node,
                     coor,
                     U_l,
                     U_r,
                     activation,
                     LN,
                     DO_rate,
                     poly,
                     dtype=DTYPE,
                     *args,
                     **kwargs):
        """
        Forward propagation

        :param dtype:
        :param DO_rate:
        :param BN:
        :param node:
        :return:
        """
        if self.is_root():
            B_t = self.get_param("B_t")
            kron_prod = kron_concatenate(U_l, U_r, np.zeros((U_l.shape[0], U_l.shape[1] * U_r.shape[1])))
            A_predict = kron_prod @ B_t

            self.update_buffer({"kron_prod": kron_prod})
            return A_predict

        if self.is_inner():
            """
            index flow in preparation
            """
            B_t = self.get_param("B_t")

            kron_prod = kron_concatenate(U_l=U_l,
                                         U_r=U_r,
                                         prod=np.zeros((U_l.shape[0], U_l.shape[1] * U_r.shape[1])))

            U_t = kron_prod @ B_t

            # activation function
            if activation is not None:
                U_t = activation(U_t)

            # layer normalisation
            if LN:
                layer_norm = self.get_param("LN")
                U_t = layer_norm(U_t)
                self.update_param({"LN": layer_norm})

            # Dropout layer
            thres = np.random.rand(*U_t.shape)
            U_t[thres <= DO_rate] = 0

            self.update_buffer({"thres": thres})
            self.update_buffer({"kron_prod": kron_prod})
            self.update_buffer({"U_t": U_t})

            return U_t.astype(dtype)

        if self.is_leaf():
            mode = self.get_buffer("mode")
            coor_node = coor[:, mode]
            self.update_buffer({"coor": coor_node})

            U_c = self.get_buffer("U_c")
            U_t = reconstruction_polynomial(U_c, poly, coor_node, dtype)
            self.update_buffer({"U_t": U_t})

            return U_t.astype(dtype)


    @staticmethod
    def node_backward(self,
                      U_l,
                      U_r,
                      grad_0,
                      l_is_leaf,
                      r_is_leaf,
                      activation,
                      BN,
                      LN,
                      DO_rate,
                      dtype=DTYPE):

        if self.is_root():
            # 0: read cached C and W and initial gradient
            buffer = self.get_buffer()
            params = self.get_param()
            kron_prod = buffer["kron_prod"]
            B_t = params["B_t"]


            U_l_x, U_l_y = U_l.shape
            U_r_x, U_r_y = U_r.shape

            # 1: calculate C and W gradient
            grad_B_t = kron_prod.T @ grad_0
            grad_0 = grad_0 @ B_t.T

            self.update_buffer({"B_t_grad": grad_B_t.astype(dtype)})

            if l_is_leaf:
                grad_kron_left = None
            else:
                grad_kron_left = np.zeros((U_l_x, U_l_y))

            if r_is_leaf:
                grad_kron_right = None
            else:
                grad_kron_right = np.zeros((U_r_x, U_r_y))

            if grad_kron_left is not None or grad_kron_right is not None:
                grad_kron_left, grad_kron_right = kron_grad_concatenate(sample_index=None,
                                                                U_l=U_l,
                                                                U_r=U_r,
                                                                grad_0=grad_0,
                                                                grad_l=grad_kron_left,
                                                                grad_r=grad_kron_right)

                return grad_kron_left, grad_kron_right


        if self.is_inner():
            # 0. read cache
            buffer = self.get_buffer()
            params = self.get_param()
            kron_prod = buffer["kron_prod"]
            B_t = params["B_t"]
            U_t = buffer["U_t"]
            thres = buffer["thres"]

            # 1. Drop out gradient
            grad_0[thres < DO_rate] = 0

            # 2. LN gradient
            if LN:
                layer_norm = self.get_param("LN")
                grad_0 = layer_norm.backward(grad_0)

            # 2.activation gradient
            if activation is not None:
                grad_0 = activation.grad(U_t, grad_0)

            # 4. inner product to children
            grad_B_t = kron_prod.T @ grad_0
            grad_0 = grad_0 @ B_t.T

            self.update_buffer({"B_t_grad": grad_B_t.astype(dtype)})

            # leaf update gradient

            U_l_x, U_l_y = U_l.shape
            U_r_x, U_r_y = U_r.shape

            if l_is_leaf:
                grad_kron_left = None
            else:
                grad_kron_left = np.zeros((U_l_x, U_l_y))

            if r_is_leaf:
                grad_kron_right = None
            else:
                grad_kron_right = np.zeros((U_r_x, U_r_y))

            if grad_kron_left is not None or grad_kron_right is not None:
                grad_kron_left, grad_kron_right = kron_grad_concatenate(sample_index=None,
                                                                U_l=U_l,
                                                                U_r=U_r,
                                                                grad_0=grad_0,
                                                                grad_l=grad_kron_left,
                                                                grad_r=grad_kron_right)

                return grad_kron_left, grad_kron_right

        return None, None


@njit(parallel=True, nogil=True, fastmath=True)
def kron_concatenate(U_l: np.ndarray,
                     U_r: np.ndarray,
                     prod: np.ndarray) -> np.ndarray:
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape

    assert U_l_x == U_r_x, "left and right factor should have same shape 0"

    for v in prange(U_l_x):
        for i in prange(U_l_y * U_r_y):
            prod[v, i] = U_l[v, i // U_r_y] * U_r[v, i % U_r_y]
    return prod


@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def kron_grad_concatenate(sample_index: None,
                          U_l: np.ndarray,
                          U_r: np.ndarray,
                          grad_0: np.ndarray,
                          grad_l: np.ndarray,
                          grad_r: np.ndarray):
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape
    grad_0_x, grad_0_y = grad_0.shape

    assert U_l_x == U_r_x and U_r_x == grad_0_x, f"U_l, U_r and grad_0 should have same shape 0"

    for i in prange(grad_0_x):
        for j in prange(grad_0_y):

            if grad_l is not None:
                grad_l[i, j // U_r_y] += grad_0[i, j] * U_r[i, j % U_r_y]

            if grad_r is not None:
                grad_r[i, j % U_r_y] += grad_0[i, j] * U_l[i, j // U_r_y]

    return grad_l, grad_r
