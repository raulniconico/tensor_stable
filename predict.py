import os
import sys

import numpy as np

from tensor.optim import Optim_Btree, load


# normalisation data of each surface: the trained trees predict the normalised energy (E - mean) / std
SURFACE_ENERGY = {1: "data/12D_db/energy_1.npy",
                  2: "data/12D_db/energy_4.npy",
                  3: "data/12D_db/energy_6.npy"}


def resource_path(relative_path):
    """Get absolute path to resource, works for dev and PyInstaller"""
    if hasattr(sys, '_MEIPASS'):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def load_btree(btree_path: str) -> Optim_Btree:
    """
    Load a trained tree. Accepts a tree saved by btree.save() (".btree" file) or a checkpoint saved by
    tensor.optim.save() holding the tree under the key "tree".
    """
    obj = load(btree_path)
    if isinstance(obj, dict):
        assert "tree" in obj, f"checkpoint {btree_path} has no 'tree' entry"
        obj = obj["tree"]
    if not isinstance(obj, Optim_Btree):
        raise TypeError(f"{btree_path} does not contain an Optim_Btree, got {type(obj).__name__}")
    return obj


def predict(surface: int, btree_path: str, coef: np.ndarray) -> np.ndarray:
    """
    Predict the energy of the surface at the coordinates coef.

    :param surface: int, the surface (1, 2 or 3)
    :param btree_path: str, path of the trained tree
    :param coef: np.ndarray, coordinates with shape (N, 12)
    :return: np.ndarray, energy with shape (N, 1)
    """
    if surface not in SURFACE_ENERGY:
        raise ValueError(f"surface should be one of {list(SURFACE_ENERGY)}, given {surface}")
    energy_12 = np.load(resource_path(SURFACE_ENERGY[surface]))

    btree = load_btree(btree_path)

    # normalisation of the input
    mean = energy_12.mean()
    std = energy_12.std()

    coef = np.asarray(coef, dtype=btree.dtype).reshape((-1, btree.dim))
    return btree(coef) * std + mean
