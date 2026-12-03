"""Load existing project exports and express all modes in Abaqus strain order."""
from pathlib import Path
import numpy as np


def read_array(directory, name):
    shape = np.fromfile(directory / (name + ".shape"), dtype="<i4")
    values = np.fromfile(directory / (name + ".bin"), dtype="<f8")
    if shape.size == 0 or np.any(shape <= 0) or values.size != np.prod(shape):
        raise ValueError(f"Invalid parameter file {directory / name}")
    values = values.reshape(tuple(shape), order="F")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite parameters in {directory / name}")
    return values


def rotation(a, b, g):
    """Same three Mandel rotations and signs as DMN_calculator_3D.py."""
    def axis(t, block, cross):
        c, s = np.cos(t), np.sin(t)
        sc = np.sqrt(2.0) * s * c
        out = np.eye(6)
        out[np.ix_(block, block)] = [[c*c, s*s, sc], [s*s, c*c, -sc],
                                     [-sc, sc, c*c-s*s]]
        out[np.ix_(cross, cross)] = [[c, -s], [s, c]]
        return out
    return (axis(-g, [0, 1, 5], [3, 4]) @ axis(b, [0, 2, 4], [3, 5])
            @ axis(-a, [1, 2, 3], [4, 5]))


def dmn_modes(weights, angles):
    """Construct independent balanced strain-jump modes for a trained tree."""
    leaves = len(weights)
    if leaves == 0 or leaves & (leaves - 1) or angles.shape != (2*leaves-1, 3):
        raise ValueError("Expected complete binary DMN tree")
    modes = np.zeros((leaves, 6, 3*(leaves-1)))
    local_jump = np.eye(6)[:, [2, 3, 4]]  # 33,23,13 in training Mandel order
    def visit(node, start, end, outer):
        if end - start == 1:
            return
        transform = outer @ rotation(*angles[node])
        mid = (start + end)//2
        left, right = weights[start:mid].sum(), weights[mid:end].sum()
        if left > 0 and right > 0:
            columns = slice(3*node, 3*node+3)
            jump = transform @ local_jump
            modes[start:mid, :, columns] = right/(left+right)*jump
            modes[mid:end, :, columns] = -left/(left+right)*jump
        visit(2*node+1, start, mid, transform)
        visit(2*node+2, mid, end, transform)
    visit(0, 0, leaves, np.eye(6))
    modes = modes[:, [0, 1, 2, 5, 4, 3], :]
    modes[:, 3:, :] *= np.sqrt(2.0)
    return modes


def load_network(kind, directory, phases, imn_order="abaqus"):
    directory = Path(directory)
    if kind == "IMN":
        w = read_array(directory, "w_0")
        D = read_array(directory, "D_0")
        if D.ndim != 3 or D.shape[:2] != (len(w), 6):
            raise ValueError("Expected IMN D with shape (nodes,6,dofs)")
        # GNN_IMN uses IMN_calculator.H_matrix, already in Abaqus order.
        # Standalone IMNModel uses IMN_Network.H_matrix, with 23 before 31.
        if imn_order == "12-23-31":
            D = D[:, [0, 1, 2, 3, 5, 4], :]
        elif imn_order != "abaqus":
            raise ValueError(f"Unknown IMN export order: {imn_order}")
    elif kind == "DMN":
        w = read_array(directory, "dmn_w_bottom")
        angles = np.column_stack([read_array(directory, "dmn_" + x)
                                  for x in ("alpha", "beta", "gamma")])
        meta = directory / "dmn_meta_0.npz"
        if meta.exists():
            with np.load(meta, allow_pickle=False) as data:
                if list(data["phases"]) != list(phases):
                    raise ValueError("DMN export phase order differs from configured order")
        D = dmn_modes(w, angles)
    else:
        raise ValueError(kind)
    if w.ndim != 1 or np.any(w < 0) or not w.sum() > 0:
        raise ValueError("Weights must be a nonnegative vector with positive total")
    ids = np.arange(len(w)) % len(phases)
    keep = w > 0
    w, D, ids = w[keep], D[keep], ids[keep]
    w = w / w.sum()
    # Material amplitudes are internal. Use a well-conditioned basis of their
    # strain-mode span. This removes null mechanisms without changing the model.
    if D.shape[2]:
        weighted = (np.sqrt(w)[:, None, None] * D).reshape(6*len(w), -1)
        U, singular, _ = np.linalg.svd(weighted, full_matrices=False)
        rank = np.count_nonzero(singular > max(weighted.shape)*np.finfo(float).eps*singular[0])
        D = U[:, :rank].reshape(len(w), 6, rank) / np.sqrt(w)[:, None, None]
    return w, D, ids


def umat_properties(weights, modes, phase_ids, materials):
    """Pack a generic weighted network into the UMAT PROPS array."""
    props = [len(weights), modes.shape[2]]
    for i, phase in enumerate(phase_ids):
        props.extend([weights[i], *materials[phase]])
        props.extend(modes[i].ravel(order="F"))
    return props, 7*len(weights) + modes.shape[2]
