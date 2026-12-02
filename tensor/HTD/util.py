from typing import Union

import numpy as np
from ..nuwa import BNode, construction_polynomial, reconstruction_polynomial, NodeTask, DTYPE


def node_construction_FBR(node: BNode,
               poly,
               deg: int = 3,
               quad: Union[np.ndarray, list] = None,
               dtype: type = DTYPE):
    """
    Calculate polynomials of U_t in the target node with given coordinates or no coordinate by using numpy poly_fit.

    :param node: Node
    :param poly_fit: function, np.Polynomial's fit function
    :param deg: int, degree of the polynomial
    :param quad: coordinates for an interpolation.
    :param dtype: type, dtype of data

    :return: None
    """

    ############### leaves and inner
    if node.is_leaf():
        U_t = node.get_buffer('U_t')
        # update d: dimension 1 of U_t for polynomial reconstruction

        # polynomial interpolation of U_t
        if quad is not None:
            mode = node.get_buffer("mode")
            quad_node = quad[mode[0]].astype(dtype)
        else:
            quad_node = np.linspace(0, U_t.shape[0] - 1, U_t.shape[0]).astype(dtype)
        node.update_buffer({"quad": quad_node})


        U_c = construction_polynomial(U_t=U_t, poly=poly, deg=deg, quad=quad_node, dtype=dtype)

        node.update_buffer({"U_c": U_c})
        node.clean_buffer("U_t")

def node_reconstruction_FBR(btree,
                            poly: str = None,
                            quad: np.ndarray = None) -> None:
    """
    Reconstruction

    :param btree: Btree, binary tree
    :param poly: str, polynomials to be used, None by default
    :param quad: np.ndarray, quadrature for the polynomials, None by default
    :return: None
    """

    def node_reconstruction_polynomial_on_leaf(node: BNode,
                                               poly_base,
                                               quad: Union[np.ndarray, list] = None,
                                               dtype=DTYPE) -> None:
        """


        Node method, reconstruction U_t from U_c
        :param node: Node
        :param poly_base: list of int, polynomial base
        :param quad: np.ndarray,
        :param dtype: np.dtype
        :return: None
        """
        if node.is_leaf():
            # customized coordinates
            if quad is not None:
                mode = node.get_buffer("mode")
                quad_node = quad[mode[0]]
            else:
                quad_node = node.get_buffer("quad")

            # reconstruction
            U_c = node.get_buffer("U_c")
            U_t = reconstruction_polynomial(U_c, poly_base, quad_node, dtype)
            node.update_buffer({"U_t": U_t})

    btree.distribute_task(
        NodeTask(node_reconstruction_polynomial_on_leaf,
                 poly,
                 quad),
        sequence="leaves_to_root", start_node_task=True)