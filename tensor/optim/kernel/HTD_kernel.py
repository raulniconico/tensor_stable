from numba import njit, prange

from .kernel import Kernel
import numpy as np

from ...nuwa import Node
from ...nuwa import DTYPE


class HTD_kernel(Kernel):
    def __init__(self):
        super().__init__(name="HTD_Kernel")

    @staticmethod
    def node_forward(self: Node,
                     index,
                     U_l,
                     U_r,
                     activation,
                     BN: bool,
                     LN:bool,
                     DO_rate: float,
                     dtype=DTYPE,
                     *args,
                     **kwargs):
        """
        Forward propagation

        :param node:
        :param feature:
        :param activation:
        :param BN:

        The factors (rows) of truncation of U_t by tmm and mmm are concat in row major

        :param dtype:

        :return:
        """
        if self.is_leaf():
            return self.get_buffer("U_t")

        if self.is_inner() or self.is_root():
            B_t = self.get_param("B_t")

            """ root """
            if self.is_root():
                A_predict = np.zeros((np.size(index), 1), dtype=dtype)
                kron_prod = np.zeros((np.size(index), B_t.shape[0]), dtype=dtype)

                A_predict, kron_prod = t_m_m_with_kron_prod_HTD(
                    index.reshape((-1,)), B_t, U_l, U_r, A_predict, kron_prod)

                self.update_buffer({"kron_prod": kron_prod.astype(dtype)})
                self.update_buffer({"index": index.reshape((-1,))})
                return A_predict.astype(dtype)

            """ inner """
            if self.is_inner():

                U_t = np.zeros((U_l.shape[0] * U_r.shape[0], B_t.shape[1]), dtype=dtype)
                index_inner = np.linspace(0,
                                    U_l.shape[0] * U_r.shape[0] * B_t.shape[1] - 1,
                                    U_l.shape[0] * U_r.shape[0] * B_t.shape[1], dtype=int)
                kron_prod = np.zeros((U_l.shape[0] * U_r.shape[0], B_t.shape[0]), dtype=dtype)
                U_t, kron_prod = t_m_m_with_kron_prod_HTD(index_inner, B_t, U_l, U_r, U_t, kron_prod)

                """ batch normalisation """
                if BN:
                    batch_norm = self.get_param("BN")
                    U_t = batch_norm(U_t)
                    self.update_param({"BN": batch_norm})

                # activation function
                if activation is not None:
                    U_t = activation(U_t.astype(dtype))

                # Dropout layer
                thres = np.random.rand(*U_t.shape).astype(dtype)
                U_t[thres <= DO_rate] = 0
                self.update_buffer({"thres": thres})

                self.update_buffer({"kron_prod": kron_prod, "U_t": U_t})
                return U_t


    @staticmethod
    def node_backward(self: Node,
                      U_l,
                      U_r,
                      grad_0,
                      l_is_leaf,
                      r_is_leaf,
                      activation,
                      BN,
                      LN,
                      DO_rate,
                      dtype=DTYPE,
                      *args,
                      **kwargs):
        ##################### root
        if self.is_root():
            """ 0: read cached C and W and initial gradient """
            buffer = self.get_buffer()
            params = self.get_param()
            kron_prod = buffer["kron_prod"]
            B_t = params["B_t"]
            index = buffer["index"]

            U_l_x, U_l_y = U_l.shape
            U_r_x, U_r_y = U_r.shape

            """ 1: calculate C and W gradient """
            grad_B_t = kron_prod.T @ grad_0
            grad_0 = grad_0 @ B_t.T

            """ 2: calculate left and right gradient """
            grad_kron_left, grad_kron_right = kron_grad_HTD(index=index,
                                                            U_l=U_l,
                                                            U_r=U_r,
                                                            grad_0=grad_0,
                                                            grad_l=np.zeros((U_l_x, U_l_y)),
                                                            grad_r=np.zeros((U_r_x, U_r_y)))

            self.update_buffer({"B_t_grad": grad_B_t.astype(dtype)})
            return grad_kron_left.astype(dtype), grad_kron_right.astype(dtype)


        ##################### inner
        elif self.is_inner():
            buffer = self.get_buffer()
            param = self.get_param()
            B_t = param["B_t"]
            kron_prod = buffer["kron_prod"]
            U_t = buffer["U_t"]
            thres = buffer["thres"]

            """ 0 DO layer """
            grad_0[thres < DO_rate] = 0

            """ 1 activation gradient """
            if activation is not None:
                grad_0 = activation.grad(U_t, grad_0)

            """ 2 Batch normalisation gradient """
            if BN:
                batch_norm = self.get_param("BN")
                grad_0 = batch_norm.backward(grad_0)

            """ 3 inner product to children """
            grad_B_t = kron_prod.T @ grad_0
            grad_0 = grad_0 @ B_t.T

            self.update_buffer({"B_t_grad": grad_B_t.astype(dtype)})

            """ 4 gradient of child node"""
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
                grad_kron_left, grad_kron_right = kron_grad_HTD(index=np.linspace(0, U_t.shape[0] - 1, U_t.shape[0], dtype=int),
                                                                U_l=U_l,
                                                                U_r=U_r,
                                                                grad_0=grad_0,
                                                                grad_l=grad_kron_left,
                                                                grad_r=grad_kron_right)

                return grad_kron_left, grad_kron_right

            else:
                return None, None

        elif self.is_leaf():
            return None, None


@njit(parallel=True, nogil=True, fastmath=True)
def t_m_m_with_kron_prod_HTD(index: np.ndarray,
                             B: np.ndarray,
                             U_l: np.ndarray,
                             U_r: np.ndarray,
                             values: np.ndarray,
                             kron_prod: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """

    The single entry method compute only one point in the initial tensor A

    The performance is not optimal since every outer product need to be calculated
    for each point occurs in A.

    !!! B is matricised

    :param B:
    :param U_l:
    :param U_r:
    :return:
    """
    assert index.size == values.size, "the size of index of values is different than the size of values"

    U_t_x, U_t_y = values.shape
    kron_prod_x, kron_prod_y = kron_prod.shape
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape

    len_val = values.size

    for v in prange(len_val):
        for i in prange(B.shape[0]):

            a = (index[v] % (U_l_x * U_r_x)) // U_r_x
            b = i // U_r_y
            x = (index[v] % (U_l_x * U_r_x)) % U_r_x
            y = i % U_r_y

            if v < kron_prod_x:
                kron_prod[v, b * U_r_y + y] = U_l[a, b] * U_r[x, y]

            values[v % U_t_x, v // U_t_x] += (B[i, index[v] // (U_l_x * U_r_x)] * (U_l[a, b] * U_r[x, y]))
    return values, kron_prod


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def kron_grad_HTD(
        index: np.ndarray,
        U_l: np.ndarray,
        U_r: np.ndarray,
        grad_0: np.ndarray,
        grad_l: np.ndarray,
        grad_r: np.ndarray):
    U_l_x, U_l_y = U_l.shape
    U_r_x, U_r_y = U_r.shape
    grad_0_x, grad_0_y = grad_0.shape

    for i in prange(len(index)):
        for j in prange(grad_0_y):
            " U_l index "
            a = index[i] // U_r_x
            b = j // U_r_y
            " U_r index "
            x = index[i] % U_r_x
            y = j % U_r_y

            if grad_l is not None:
                grad_l[a, b] += grad_0[i, j] * U_r[x, y]

            if grad_r is not None:
                grad_r[x, y] += grad_0[i, j] * U_l[a, b]

    return grad_l, grad_r
