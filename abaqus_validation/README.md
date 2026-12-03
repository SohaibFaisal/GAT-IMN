# Abaqus/Standard validation for DNS, IMN and DMN

Place this entire `abaqus_validation` directory in the root of your Python project, next to its existing `main.py`, `Training_data_generation` and `IMN_training`. Run the new `abaqus_validation/main.py` from your existing project Python environment. The original mesh, graph and trained-model code stays in the project.

## 1. Check Abaqus and the Fortran compiler

Use an Abaqus/Standard command prompt with the Fortran toolchain supported by your installed release. From a writable scratch directory, run:

```text
abaqus verify -user_std
```

The driver submits `user=umat_network.f90`. Use a free-form Fortran compiler configuration for `.f90`. If your executable is exposed under another name, pass `--abaqus <command>`. Python needs NumPy, SciPy and Matplotlib, plus the same project dependencies currently used for mesh generation and checkpoint inference. Only ODB postprocessing runs through `abaqus python`.

## 2. Run the homogeneous smoke case

```text
python abaqus_validation/main.py --smoke --work abaqus_smoke
```

This creates six load cases for each of the three paths without needing Gmsh, graphs or checkpoints. All three models use the same material. The stress histories should overlap in tension and all three engineering shear directions. Inspect `abaqus_smoke/errors.csv` and the SVG figures. The initial slope for each pure shear case in the default configuration is (1500/[2(1+0.35)]).

## 3. Configure the RVE

Edit `RVE` in `validation_config.py` exactly as you would edit one entry in the original `rve_info_validation_data` list. Keep the MATRIX size entry and add any mix of supported reinforcement keys such as UD1, UD2, PR1 and SFR1. Only the keys in `RVE` are used. You may keep material definitions for other phases in `MATERIALS` to reuse later. An active phase must have its own entry in `MATERIALS`.

The driver passes MATRIX first, then the active reinforcements in the order written, to both network exporters. Each DNS phase uses its named element set. IMN and DMN assign their network nodes cyclically in the selected phase order, and the loader checks DMN metadata when present. Existing JSON configurations work with `--config your_config.json`. The two bundled GNN checkpoints can be used to prepare multiphase decks, while their accuracy for a new phase combination still needs comparison against DNS. Standalone checkpoints and pre-exported networks must match the selected phases and order.

| Phase law | JSON fields |
|---|---|
| `elastic` | `E`, `nu` |
| `linear` | `E`, `nu`, `Y0`, `Hlin` |
| `voce` | `E`, `nu`, `Y0`, `Yinf`, `beta` |

For Voce with initial yield 1, saturation yield 5 and rate 8, use `"law": "voce", "Y0": 1, "Yinf": 5, "beta": 8` with that phase's elastic properties. For linear hardening, `Hlin` is the slope of yield stress versus accumulated plastic strain. The same chosen phase law goes into all three jobs.

`strain` is the magnitude of the prescribed component. For shears it is engineering shear `gamma`. The two entries in each `path` point are step time and a strain multiplier. A load–unload–reload example is `[[0,0],[0.35,1],[0.65,0],[1,1]]`.

## 4. Generate the decks and solve

```text
python abaqus_validation/main.py --work abaqus_rve01 --action prepare
python abaqus_validation/main.py --work abaqus_rve01 --action run
python abaqus_validation/main.py --work abaqus_rve01 --action compare
```

Use a new work directory when preparing. Omit `--action` to do all three operations in one command. With a validation package located elsewhere, specify `--project <original-project-root>`.

- **Mesh** uses the existing `create_mesh` function and its periodic Gmsh output. Use `--mesh-dir <directory>` to reuse an existing `gmsh_stage_2_rve_0_mesh_0.inp`. The `stage`, `rve_id` and `mesh_id` configuration settings change that filename. If the geometry generator fails, the driver tries up to `mesh_attempts` seeds (five by default). A valid matching mesh can also be supplied through `--mesh-dir`.
- **Graphs** use the existing `Extracting_graph_from_mesh.py` and `Extracting_graph_from_mesh_DMN.py` under project Python. These scripts only need NumPy. `--reuse-graphs` uses compatible existing NPZ graphs in the mesh directory.
- **Parameters** use the existing project inference functions with `mode=1`. The example sets `GNN_IMN` and `GNN_DMN`. If you already exported the networks, use `--imn-export <dir> --dmn-export <dir>`. The IMN needs `D_0` and `w_0` binary/shape pairs. The DMN needs `dmn_w_bottom`, `dmn_alpha`, `dmn_beta` and `dmn_gamma`. Use `--imn-export-order 12-23-31` for older or standalone exports with that shear order. Configure `imn_mode=IMN` or `dmn_mode=DMN` for compatible standalone checkpoints. The original standalone DMN exporter is hard-coded to MATRIX/UD1, so that path requires those phases or a matching pre-exported DMN.
- **DNS** uses the full Gmsh RVE mesh and assigns the phase-specific UMAT to each element set. **IMN** and **DMN** each use one fully integrated C3D8 brick. All three receive the same periodic macroscopic strain path through displacement-jump equations. There are 18 jobs by default, one for each of six load components and three models.
- **ODB extraction** uses integration-point stress weighted by `IVOL`. The solver folder for each case contains its `.inp`, `.odb`, `run.log`, `extract.log` and stress-history CSV. If you submit the jobs manually, use `--action extract` and then `--action compare`. The comparison writes all six stress components to aligned CSVs, the driven component to SVG curves, and full-vector history and endpoint errors against DNS to `errors.csv`. A zero DNS norm makes the corresponding relative error undefined.

## 5. Constitutive implementation

All Abaqus-facing vectors use `[11,22,33,12,13,23]` with engineering shear strain. The GNN-IMN exporter already produces that order. The standalone IMN and DMN have dedicated conversions in `network_basis.py`. The DMN loader converts the trained tree into volume-balanced, rotated laminate strain-jump modes, with three independent jump components per active split.

Both surrogate UMATs solve `r = sum(w_i D_i^T sigma_i) = 0` at each increment using the phase stress updates. The macroscopic stress is the weighted phase average. The tangent condenses the internal-mode Jacobian. Abaqus stores the per-leaf plastic history and internal amplitudes in `STATEV`. The update computes trials from the history passed by Abaqus and requests an increment cutback if local convergence fails. DNS is the zero-mode case of the same constitutive kernel, so the comparison isolates spatial homogenization from differences between material-law implementations.

The package covers three-dimensional small-strain isotropic elasticity and J2 plasticity with linear or Voce isotropic hardening. Finite-strain hyperelasticity, orthotropy, cohesive interfaces and 2D element formulations require additional material or kinematic implementations. The UMAT populates stress, tangent and state for this validation. Abaqus energy outputs are outside its scope.
