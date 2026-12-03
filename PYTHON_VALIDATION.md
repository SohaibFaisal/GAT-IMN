# Run project validation with the Python solver

This update applies to the project layout in the supplied archive. Extract the files into the folder that already contains `main.py`, `IMN_training`, `IMN_validation` and `Training_data_generation`. If you have local edits in those files, merge the relevant validation changes so you can keep your settings. The added `python_fe` directory is required.

Run from the project root using your existing project Python environment. Install SciPy and Matplotlib if your environment lacks them.

```text
python -m pip install scipy matplotlib
python main.py
```

Set `imn_validation = True` in `main.py`. Use the usual validation geometry, material, checkpoint and mesh settings. `validation_load_cases` selects the jobs in both the new-mesh and existing-mesh branches. The default is `[1, 2, 4, 5, 6]` from the original new-mesh branch. Use `[1, 2, 3, 4, 5, 6]` for all six or `[4]` for the previous shear-only selection. Load cases 1 through 6 correspond to 11, 22, 33, 12, 23 and 31. `validation_plastic_law` defaults to linear hardening and can be set to `"voce"`.

- `val_solve=True` creates the decks, exports parameters for the selected mode and runs one DNS job and one network job per selected case.
- `val_plot=True` reads each generated CSV history and the strain loading from its input deck.
- For plotting only, set `val_solve=False` and keep `val_plot=True`. The stage, RVE, mesh, validation folder and load case selection must match the completed run.

The active model is selected by `training_mode`. The nonlinear path accepts GNN_IMN, IMN, GNN_DMN and DMN. It uses the project checkpoints and existing graph scripts. Graph extraction for this path runs in the project Python environment. The elastic-constant evaluation elsewhere in `main.py` retains its existing entry points.

Outputs go to `IMN_validation/ValidationXXXX/Val_stage_<stage>_rve_<rve>_mesh_<mesh>`. The original deck names are preserved. The solver writes `O_val_DNS_stage_<stage>_<case>.csv` and `O_val_IMN_stage_<stage>_<case>.csv`, where IMN in the filename denotes the surrogate slot even when DMN is selected. Exported network parameters are stored beside each RVE's decks. They are regenerated for that RVE on a solve run.

CSV files contain only time and six homogenized stress components. The existing plotting code writes the SVG curves and `LC*_stress_*.npz` / `LC*_strain_*.npz` series to `plots/` for the selected cases. Historical surrogate NPZ filenames keep the IMN suffix for compatibility with the comparison scripts. Plot legends report the selected surrogate. Strain follows the periodic deck load history, with engineering shear for the shear cases. FEAP-format inputs are used as deck files. The nonlinear validation does not require the FEAP executable or an Abaqus session.
