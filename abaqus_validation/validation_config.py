"""Edit RVE to select phases. The entries in MATERIALS are reusable by name."""
from math import pi

RVE = {
    "MATRIX": {"size": [2.0, 2.0, 2.0]},
    "UD1": {"FVC": 0.10, "dia": [0.30, 0, 0.30, 0, 0, 0],
            "ori": [0, 0, pi / 2, 0], "len": [3, 0]},
    # Add, replace, or remove entries to select the phases for this RVE.
    # "UD2": {"FVC": 0.05, "dia": [0.20, 0, 0.20, 0, 0, 0],
    #         "ori": [0, 0, 0, 0], "len": [3, 0]},
    # "PR1": {"FVC": 0.05, "dia": [0.50, 0, 0.50, 0, 0, 0],
    #         "ori": [0, 0, pi / 2, 0], "len": [3, 0]},
    # "SFR1": {"FVC": 0.05, "dia": [0.50, 0.05, 0.40, 0.05, pi / 3, 0.1],
    #          "ori": [0, 0.1, pi / 2, 0.2], "len": [2, 0]},
}

MATERIALS = {
    "MATRIX": {"law": "linear", "E": 1500, "nu": 0.35, "Y0": 1, "Hlin": 8},
    "UD1": {"law": "elastic", "E": 7500, "nu": 0.20},
    "UD2": {"law": "elastic", "E": 7500, "nu": 0.20},
    "PR1": {"law": "elastic", "E": 7500, "nu": 0.20},
    "SFR1": {"law": "elastic", "E": 7500, "nu": 0.20},
}

CONFIG = {
    "rve": RVE,
    "materials": MATERIALS,
    "imn_checkpoint": "IMN_training/msf7003",
    "dmn_checkpoint": "IMN_training/msf7002",
    "imn_mode": "GNN_IMN",
    "dmn_mode": "GNN_DMN",
    "mesh_size": 0.35,
    "seed": 42,
    "strain": 0.01,
    "increments": 50,
    "components": ["11", "22", "33", "12", "13", "23"],
    "path": [[0.0, 0.0], [1.0, 1.0]],
}
