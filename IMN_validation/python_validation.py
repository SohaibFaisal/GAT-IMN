"""Run validation decks and feed their CSV histories into the existing plots."""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

from python_fe.deck import read_deck
from .plotting_results import plot_cases

PROJECT = Path(__file__).resolve().parents[1]
STRESS_COLUMNS = ("S11", "S22", "S33", "S12", "S23", "S31")


def create_validation_graphs(mesh_folder, stage, rve, mesh, mode):
    """Run the project's existing NumPy graph script in its mesh directory."""
    script = ("Extracting_graph_from_mesh_DMN.py" if mode == "GNN_DMN"
              else "Extracting_graph_from_mesh.py")
    subprocess.run(
        [sys.executable, str(PROJECT / script), str(stage), str(rve), str(mesh)],
        cwd=mesh_folder,
        check=True,
    )


def _read_history(csv_path, model):
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = ("time", *STRESS_COLUMNS)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"{csv_path}: missing time or stress columns")
        data = np.asarray([[float(row[k]) for k in columns] for row in reader])
    expected_times = model.times if model.initial else model.times[1:]
    if (data.shape != (len(expected_times), len(columns))
            or not np.isfinite(data).all()
            or not np.allclose(data[:, 0], expected_times, rtol=1e-10, atol=1e-12)):
        raise ValueError(f"{csv_path}: incomplete or mismatched increment history")
    if model.gradient is None or any(row[0] == "disp" for row in model.nodal) or any(
            row[0] == "edis" for row in model.faces):
        raise ValueError(f"{csv_path}: plotting requires the periodic macroscopic strain deck")
    H = model.gradient
    engineering = np.array([H[0, 0], H[1, 1], H[2, 2],
                            H[0, 1]+H[1, 0], H[1, 2]+H[2, 1], H[2, 0]+H[0, 2]])
    strain = np.interp(data[:, 0], *model.curve.T)[:, None] * engineering
    return data[:, 1:], strain


def validation(new_folder, val_solve, val_plot, stage, r, g_id, loads_cases,
               *, network_dir=None, training_mode=None, plastic_law="linear"):
    """Keep the original validation entry point and job naming convention."""
    if not (val_solve or val_plot):
        return
    cases = tuple(dict.fromkeys(loads_cases))
    if not cases or any(lc not in range(1, 7) for lc in cases):
        raise ValueError("Select load cases from 1 through 6")
    folder = Path(new_folder).resolve()
    stresses = {"DNS": {}, "IMN": {}}
    strains = {"DNS": {}, "IMN": {}}
    model_kind = None
    for lc in cases:
        for deck_name in ("DNS", "IMN"):
            suffix = f"val_{deck_name}_stage_{stage}_{lc}"
            deck = folder / f"I_{suffix}"
            output = folder / f"O_{suffix}.csv"
            spec = read_deck(deck, plastic_law)
            options = []
            if deck_name == "IMN":
                kinds = {m["kind"] for m in spec.materials.values()} & {"imn", "dmn"}
                if len(kinds) != 1:
                    raise ValueError(f"{deck}: expected one surrogate type")
                kind = kinds.pop()
                if model_kind is not None and kind != model_kind:
                    raise ValueError("The surrogate type must be consistent across load cases")
                model_kind = kind
                if training_mode and training_mode.upper().split("_")[-1] != kind.upper():
                    raise ValueError(f"{deck}: surrogate type differs from {training_mode}")
                if network_dir is not None:
                    options += [f"--{kind}-dir", str(Path(network_dir).resolve())]
                if kind == "imn" and training_mode == "IMN":
                    options += ["--imn-order", "12-23-31"]
            if val_solve:
                print(f"Solving {deck_name} load case {lc} for RVE {r}, mesh {g_id}", flush=True)
                subprocess.run(
                    [sys.executable, "-m", "python_fe.main", str(deck), "-o", str(output),
                     "--plastic-law", plastic_law, *options],
                    cwd=PROJECT,
                    check=True,
                )
            if val_plot:
                stresses[deck_name][lc], strains[deck_name][lc] = _read_history(output, spec)

    if val_plot:
        label = ("GAT " if training_mode is None or training_mode.startswith("GNN_") else "")
        plot_cases(folder, stresses["DNS"], strains["DNS"], stresses["IMN"],
                   strains["IMN"], label + model_kind.upper())
