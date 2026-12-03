"""Generate, run and compare DNS, IMN and DMN Abaqus/Standard jobs."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import random
import re
import runpy
import shutil
import subprocess
import sys

import numpy as np

from abaqus_decks import COMPONENTS, brick, read_gmsh, write_deck
from network_basis import dmn_modes, load_network, umat_properties

HERE = Path(__file__).resolve().parent
MODELS = ("DNS", "IMN", "DMN")


def material_values(material):
    law = {"elastic": 0, "linear": 1, "voce": 2}[material["law"]]
    e, nu = material["E"], material["nu"]
    y = material.get("Y0", 0.0)
    yinf = material.get("Yinf", y)
    beta, h = material.get("beta", 0.0), material.get("Hlin", 0.0)
    values = [law, e, nu, y, yinf, beta, h]
    if (not np.all(np.isfinite(values)) or e <= 0 or not -1 < nu < 0.5
            or (law != 0 and y <= 0) or (law == 1 and h < 0)
            or (law == 2 and (yinf < y or beta < 0))):
        raise ValueError(f"Invalid phase material: {material}")
    return values


def run_abaqus(command, arguments, cwd, log):
    command_line = [command, *map(str, arguments)]
    if os.name == "nt":
        command_line = subprocess.list2cmdline(command_line)
    with log.open("w") as file:
        result = subprocess.run(command_line, cwd=cwd, shell=os.name == "nt",
                                stdout=file, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Abaqus command failed. See {log}")


def prepare_inputs(args, cfg, work, lengths):
    names = list(cfg["rve"])
    surrogate_mesh = brick(lengths)
    if args.smoke:
        # Splits have identical phases, so every path must give the same answer.
        mat = [1, 1500., 0.35, 1., 5., 20., 8.]
        w = np.array([0.3, 0.7])
        modes = dmn_modes(w, np.zeros((3, 3)))
        props = {"DNS": {"NETWORK": umat_properties([1.], np.zeros((1,6,0)), [0], [mat])}}
        for kind in ("IMN", "DMN"):
            props[kind] = {"NETWORK": umat_properties(w, modes, [0,0], [mat])}
        return surrogate_mesh, surrogate_mesh, props

    materials = [material_values(cfg["materials"][name]) for name in names]
    print("Phase order:", ", ".join(names), flush=True)
    stage, rve_id, mesh_id = (cfg.get(key, default) for key, default in
                               (("stage", 2), ("rve_id", 0), ("mesh_id", 0)))
    mesh_dir = (args.mesh_dir or work / "mesh").resolve()
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tag = f"stage_{stage}_rve_{rve_id}_mesh_{mesh_id}"
    mesh_path = mesh_dir / f"gmsh_{tag}.inp"
    if not mesh_path.exists():
        if args.mesh_dir:
            raise FileNotFoundError(mesh_path)
        from Training_data_generation import data_generation as gen
        attempts = cfg.get("mesh_attempts", 5)
        for attempt in range(attempts):
            seed = cfg.get("seed", 42) + attempt
            random.seed(seed)
            np.random.seed(seed)
            if not gen.gmsh.isInitialized():
                gen.gmsh.initialize()
            try:
                gen.create_mesh(copy.deepcopy(cfg["rve"]), cfg["mesh_size"],
                                cfg.get("fiber_collision_tolerance", cfg["mesh_size"]/2),
                                mesh_dir, False, stage, rve_id, mesh_id)
            except Exception as error:
                if attempt + 1 == attempts:
                    raise RuntimeError(f"Mesh generation failed after {attempts} attempts") from error
                print(f"Mesh attempt {attempt + 1} failed: {error}. Retrying.", flush=True)
            else:
                break
            finally:
                if gen.gmsh.isInitialized():
                    gen.gmsh.finalize()
    dns_mesh = read_gmsh(mesh_path, names)
    props = {"DNS": {name: umat_properties([1.], np.zeros((1,6,0)), [i], materials)
                     for i, name in enumerate(names)}}
    supplied = {"IMN": args.imn_export, "DMN": args.dmn_export}
    needs_export = [kind for kind in ("IMN", "DMN") if supplied[kind] is None]
    if needs_export:
        from IMN_training import GNN_IMN as exporters
        modes = {kind: cfg[kind.lower()+"_mode"] for kind in needs_export}
        for kind, mode in modes.items():
            if mode not in (kind, "GNN_"+kind):
                raise ValueError(f"Incorrect {kind} checkpoint mode: {mode}")
        if any(mode.startswith("GNN_") for mode in modes.values()) and not args.reuse_graphs:
            scripts = {"IMN": "Extracting_graph_from_mesh.py",
                       "DMN": "Extracting_graph_from_mesh_DMN.py"}
            for kind, mode in modes.items():
                if mode.startswith("GNN_"):
                    # The existing graph scripts only need NumPy. Run them in
                    # project Python with the same arguments and working directory.
                    with (work / f"graph_{kind.lower()}.log").open("w") as log:
                        result = subprocess.run([sys.executable, str(args.project / scripts[kind]),
                                                 str(stage), str(rve_id), str(mesh_id)],
                                                cwd=mesh_dir, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        raise RuntimeError(f"Graph generation failed. See {work / log.name}")
        for kind, mode in modes.items():
            checkpoint = args.project / cfg[kind.lower()+"_checkpoint"]
            out = work / (kind.lower() + "_export")
            out.mkdir(exist_ok=True)
            basename = kind.lower()
            if mode.startswith("GNN_"):
                export = getattr(exporters, f"generate_{basename}_params_for_new_graph_validation")
                export(mesh_dir, names, checkpoint, out, stage, rve_id, mesh_id, None, 0, 1)
            else:
                export = getattr(exporters, f"generate_{basename}_params")
                export(checkpoint, out, 1)
            supplied[kind] = out
    for kind in ("IMN", "DMN"):
        imn_order = args.imn_export_order or (
            "abaqus" if cfg["imn_mode"] == "GNN_IMN" else "12-23-31")
        w, D, ids = load_network(kind, supplied[kind], names, imn_order)
        props[kind] = {"NETWORK": umat_properties(w, D, ids, materials)}
        print(f"{kind}: {len(w)} active material nodes, {D.shape[2]} independent modes")
    return dns_mesh, surrogate_mesh, props


def compare(work, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    amp_t, amp_v = np.asarray(cfg["path"]).T
    with (work / "errors.csv").open("w", newline="") as file:
        errors = csv.writer(file)
        errors.writerow(["load", "model", "history_error_percent", "endpoint_error_percent"])
        for component in cfg["components"]:
            curves = {}
            for kind in MODELS:
                name = f"{kind}_{component}"
                data = np.genfromtxt(work / name / (name+".csv"), delimiter=",", skip_header=1, ndmin=2)
                if (data.shape[1] != 7 or len(data) < 2 or not np.all(np.isfinite(data))
                        or abs(data[-1,0]-1) > 1e-8 or np.any(np.diff(data[:,0]) <= 0)):
                    raise ValueError(f"Incomplete stress history: {name}")
                curves[kind] = data
            # Include path vertices, and interpolate all models on the same time grid.
            times = np.unique(np.concatenate([amp_t, np.linspace(0, 1, 1001)]))
            eps = cfg["strain"]*np.interp(times, amp_t, amp_v)
            align = {kind: np.column_stack([np.interp(times, data[:,0], data[:,j])
                       for j in range(1,7)]) for kind, data in curves.items()}
            ref = align["DNS"]
            integrate = getattr(np, "trapezoid", None)
            if integrate is None:
                integrate = np.trapz
            ref_energy = integrate(np.sum(ref**2, axis=1), times)
            endpoint_norm = np.linalg.norm(ref[-1])
            for kind in ("IMN", "DMN"):
                diff = align[kind] - ref
                error = 100*np.sqrt(integrate(np.sum(diff**2, axis=1), times)/ref_energy) if ref_energy else np.nan
                endpoint_error = 100*np.linalg.norm(diff[-1])/endpoint_norm if endpoint_norm else np.nan
                errors.writerow([component, kind, error, endpoint_error])
            columns = [times, eps] + [align[kind] for kind in MODELS]
            names = ["time", "macro_strain"] + [kind+"_S"+c for kind in MODELS for c in COMPONENTS]
            np.savetxt(work / f"comparison_{component}.csv", np.column_stack(columns),
                       delimiter=",", header=",".join(names), comments="")
            fig, ax = plt.subplots(figsize=(6,4), layout="constrained")
            for kind, style in zip(MODELS, ("-", "--", "-.")):
                ax.plot(eps, align[kind][:,COMPONENTS.index(component)], style, label=kind)
            prefix = "Engineering shear strain γ" if component[0] != component[1] else "Normal strain ε"
            ax.set(xlabel=prefix+component, ylabel="Stress σ"+component)
            ax.legend()
            ax.grid(alpha=0.25)
            fig.savefig(work / f"comparison_{component}.svg")
            plt.close(fig)


def config_from_file(path, smoke):
    if path.suffix.lower() == ".py":
        cfg = runpy.run_path(str(path))["CONFIG"]
    else:
        cfg = json.loads(path.read_text())
    rve = cfg["rve"]
    if "MATRIX" not in rve:
        raise ValueError("Define MATRIX with the RVE size")
    # Keep the user's reinforcement order, with the matrix first for node assignment.
    cfg = {**cfg, "rve": {"MATRIX": rve["MATRIX"], **{k: v for k, v in rve.items() if k != "MATRIX"}}}
    if not smoke:
        missing = set(rve) - set(cfg["materials"])
        if missing:
            raise ValueError("Missing material definitions for: " + ", ".join(sorted(missing)))
        invalid = [name for name in rve if not re.fullmatch(r"[A-Z][A-Z0-9]*", name)]
        if invalid:
            raise ValueError("Use uppercase phase names such as MATRIX, UD1, UD2, PR1, SFR1: " + ", ".join(invalid))
    lengths = np.asarray(cfg["rve"]["MATRIX"]["size"], dtype=float)
    points = np.asarray(cfg["path"], dtype=float)
    if lengths.shape != (3,) or np.any(~np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("Provide three positive RVE dimensions")
    if (points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points))
            or list(points[0]) != [0,0] or points[-1,0] != 1
            or np.any(np.diff(points[:,0]) <= 0)):
        raise ValueError("Path must start at [0,0] and end at time 1, with increasing times")
    if (not cfg["components"] or len(set(cfg["components"])) != len(cfg["components"])
            or any(c not in COMPONENTS for c in cfg["components"])):
        raise ValueError(f"Choose distinct load cases from {COMPONENTS}")
    if cfg.get("mesh_attempts", 5) < 1:
        raise ValueError("mesh_attempts must be positive")
    if not np.isfinite(cfg["strain"]) or cfg["strain"] == 0 or cfg["increments"] < 1:
        raise ValueError("Expected finite nonzero strain and positive increments")
    return cfg, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    parser.add_argument("--config", type=Path, default=HERE / "validation_config.py")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mesh-dir", type=Path)
    parser.add_argument("--imn-export", type=Path)
    parser.add_argument("--imn-export-order", choices=("abaqus", "12-23-31"))
    parser.add_argument("--dmn-export", type=Path)
    parser.add_argument("--reuse-graphs", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--abaqus", default="abaqus")
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--action", choices=("prepare","run","extract","compare","all"), default="all")
    args = parser.parse_args()
    args.project = args.project.resolve()
    sys.path.insert(0, str(args.project))
    work = args.work.resolve()
    if args.action in ("prepare", "all"):
        cfg, lengths = config_from_file(args.config, args.smoke)
        if work.exists() and any(work.iterdir()):
            raise ValueError(f"Choose a fresh output directory for prepare: {work}")
        work.mkdir(parents=True, exist_ok=True)
        dns, surrogate, props = prepare_inputs(args, cfg, work, lengths)
        for component in cfg["components"]:
            for kind in MODELS:
                name = f"{kind}_{component}"
                job_dir = work / name
                job_dir.mkdir()
                shutil.copyfile(HERE / "umat_network.f90", job_dir / "umat_network.f90")
                write_deck(job_dir / (name+".inp"), dns if kind == "DNS" else surrogate,
                           lengths, props[kind], component, cfg["strain"], cfg["increments"],
                           cfg["path"], cfg.get("periodic_tolerance", 1e-7))
        (work / "resolved_config.json").write_text(json.dumps(cfg, indent=2))
    else:
        cfg = json.loads((work / "resolved_config.json").read_text())
    if args.action in ("run", "extract", "all"):
        if args.cpus < 1:
            raise ValueError("cpus must be positive")
        for component in cfg["components"]:
            for kind in MODELS:
                name = f"{kind}_{component}"
                job_dir = work / name
                odb = job_dir / (name+".odb")
                csv_path = job_dir / (name+".csv")
                locked = job_dir / (name+".lck")
                if locked.exists():
                    raise RuntimeError(f"{name} is locked. Inspect {job_dir}")
                if not odb.is_file() and args.action != "extract":
                    print(f"Running {name}", flush=True)
                    run_abaqus(args.abaqus, [f"job={name}", f"input={name}.inp", "user=umat_network.f90",
                                            f"cpus={args.cpus}", "interactive"], job_dir, job_dir / "run.log")
                if not odb.is_file() or locked.exists():
                    raise RuntimeError(f"{name} did not produce a closed ODB. Inspect {job_dir}")
                run_abaqus(args.abaqus, ["python", HERE / "read_odb.py", odb.name, csv_path.name],
                           job_dir, job_dir / "extract.log")
    if args.action in ("compare", "all"):
        compare(work, cfg)
    print(work)


if __name__ == "__main__":
    main()
