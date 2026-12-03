"""Abaqus/Standard decks for the Gmsh DNS mesh and one-element surrogates."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

COMPONENTS = ("11", "22", "33", "12", "13", "23")


def keyword(line):
    fields = [x.strip().upper() for x in line[1:].split(",")]
    return fields[0], dict(tuple(x.split("=", 1)) if "=" in x else (x, "")
                           for x in fields[1:])


def read_gmsh(path, phases):
    nodes, elements, sets = {}, {}, defaultdict(set)
    mode, arg = "", {}
    counts = {"C3D4": 4, "C3D10": 10, "C3D8": 8, "C3D6": 6}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            mode, arg = keyword(line)
            continue
        fields = [x.strip() for x in line.split(",") if x.strip()]
        if mode == "NODE":
            nodes[int(fields[0])] = tuple(map(float, fields[1:4]))
        elif mode == "ELEMENT" and arg["TYPE"].startswith("C3D"):
            eid, *conn = map(int, fields)
            typ = arg["TYPE"]
            if len(conn) != counts.get(typ):
                raise ValueError(f"Unsupported solid element record: {typ}: {line}")
            elements[eid] = typ, conn
            if "ELSET" in arg:
                sets[arg["ELSET"]].add(eid)
        elif mode == "ELSET":
            labels = list(map(int, fields))
            if "GENERATE" in arg:
                lo, hi, stride = labels
                labels = range(lo, hi+1, stride)
            sets[arg["ELSET"]].update(labels)
    if not elements:
        raise ValueError(f"No supported 3D continuum elements in {path}")
    used = {node for _, conn in elements.values() for node in conn}
    groups = {phase: set() for phase in phases}
    for name, labels in sets.items():
        phase = name.split("_", 1)[0]
        if phase in groups:
            groups[phase].update(labels.intersection(elements))
    assigned = set()
    for phase in phases:
        if not groups[phase] or assigned.intersection(groups[phase]):
            raise ValueError(f"Missing or overlapping solid ELSET for phase {phase}")
        assigned.update(groups[phase])
    if assigned != set(elements):
        raise ValueError("Some solid elements have no configured phase")
    return {i: nodes[i] for i in sorted(used)}, elements, groups


def brick(lengths):
    x, y, z = lengths
    coords = [(0,0,0),(x,0,0),(x,y,0),(0,y,0),
              (0,0,z),(x,0,z),(x,y,z),(0,y,z)]
    return dict(enumerate(coords, 1)), {1: ("C3D8", list(range(1,9)))}, {"NETWORK": {1}}


def periodic_constraints(nodes, lengths, relative_tolerance):
    xyz = np.asarray(list(nodes.values()))
    labels = np.asarray(list(nodes))
    low = xyz.min(axis=0)
    tolerance = relative_tolerance * max(lengths)
    if not np.allclose(xyz.max(axis=0)-low, lengths, rtol=0, atol=tolerance):
        raise ValueError("Mesh bounding box differs from the configured RVE dimensions")
    lo = abs(xyz-low) <= tolerance
    hi = abs(xyz-low-lengths) <= tolerance
    primary = np.flatnonzero(np.any(lo, axis=1) & ~np.any(hi, axis=1))
    slave = np.flatnonzero(np.any(hi, axis=1))
    tree = cKDTree(xyz[primary])
    pairs = []
    observed = set()
    for i in slave:
        shift = tuple(np.flatnonzero(hi[i]))
        target = xyz[i] - hi[i]*lengths
        choices = tree.query_ball_point(target, tolerance)
        if len(choices) != 1:
            raise ValueError(f"Node {labels[i]} has {len(choices)} periodic partners at {target}")
        j = primary[choices[0]]
        key = (j, shift)
        if key in observed:
            raise ValueError(f"Duplicate periodic counterpart for node {labels[j]}")
        observed.add(key)
        pairs.append((labels[i], labels[j], shift))
    for j in primary:
        axes = np.flatnonzero(lo[j])
        for bits in range(1, 1 << len(axes)):
            shift = tuple(ax for k, ax in enumerate(axes) if bits & (1 << k))
            if (j, shift) not in observed:
                raise ValueError(f"Missing periodic counterpart for node {labels[j]}")
    anchor = labels[np.argmin(np.linalg.norm(xyz-low, axis=1))]
    if np.linalg.norm(np.asarray(nodes[anchor])-low) > tolerance:
        raise ValueError("Missing origin corner")
    return anchor, pairs


def write_values(file, values, n, format_value=str):
    values = list(values)
    for start in range(0, len(values), n):
        file.write(", ".join(format_value(x) for x in values[start:start+n]) + "\n")


def write_deck(path, mesh, lengths, properties, component, strain, increments, path_points, tolerance):
    nodes, elements, groups = mesh
    anchor, pairs = periodic_constraints(nodes, lengths, tolerance)
    controls = np.arange(max(nodes)+1, max(nodes)+4)
    H = np.zeros((3,3))
    i, j = (int(k)-1 for k in component)
    H[i,j] = H[j,i] = strain if i == j else strain/2
    with Path(path).open("w") as file:
        file.write("*Heading\nSmall-strain periodic RVE validation\n*Node\n")
        for label, point in nodes.items():
            write_values(file, [label, *point], 4)
        for label in controls:
            file.write(f"{label}, 0., 0., 0.\n")
        for typ in sorted({record[0] for record in elements.values()}):
            file.write(f"*Element, type={typ}\n")
            for label, (element_type, conn) in elements.items():
                if element_type == typ:
                    write_values(file, [label, *conn], 16)
        for phase, labels in groups.items():
            file.write(f"*Elset, elset=PH_{phase}\n")
            write_values(file, sorted(labels), 16)
            file.write(f"*Solid Section, elset=PH_{phase}, material=MAT_{phase}\n,\n")
        for phase, (props, nstate) in properties.items():
            file.write(f"*Material, name=MAT_{phase}\n*Depvar\n{nstate}\n")
            file.write(f"*User Material, constants={len(props)}\n")
            write_values(file, props, 8, lambda x: f"{x:.16e}")
        for slave, master, axes in pairs:
            for dof in (1,2,3):
                file.write(f"*Equation\n{2+len(axes)}\n")
                terms = [f"{slave}, {dof}, 1.", f"{master}, {dof}, -1."]
                terms += [f"{controls[axis]}, {dof}, -1." for axis in axes]
                write_values(file, terms, 4)
        file.write(f"*Boundary\n{anchor}, 1, 3, 0.\n")
        file.write("*Amplitude, name=MACRO\n")
        write_values(file, [v for pair in path_points for v in pair], 8)
        file.write("*Time Points, name=VALIDATION_TIMES\n")
        output_times = np.unique(np.round([*np.linspace(0, 1, increments+1),
                                           *(p[0] for p in path_points)], 14))
        write_values(file, output_times[output_times > 0], 8, lambda x: f"{x:.14g}")
        dt = 1/increments
        file.write(f"*Step, name=LOAD, nlgeom=NO, inc={max(1000, increments*20)}\n"
                   f"*Static\n{dt:.16g}, 1., 1.e-10, {dt:.16g}\n"
                   "*Boundary, amplitude=MACRO\n")
        for axis, label in enumerate(controls):
            for dof in range(3):
                file.write(f"{label}, {dof+1}, {dof+1}, {H[dof,axis]*lengths[axis]:.16g}\n")
        file.write("*Output, field, time points=VALIDATION_TIMES, time marks=YES\n*Element Output\n"
                   "S, IVOL\n*End Step\n")
