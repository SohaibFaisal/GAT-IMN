"""Read the 3D mechanical subset used by the FEAP validation decks."""
import ast
from dataclasses import dataclass
import operator
import re
from pathlib import Path
import numpy as np

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.UAdd: operator.pos,
       ast.USub: operator.neg}


def number(token, parameters):
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return node.value
        if isinstance(node, ast.Name):
            return parameters[node.id]
        if isinstance(node, ast.BinOp):
            return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp):
            return OPS[type(node.op)](evaluate(node.operand))
        raise ValueError(f"Invalid numeric expression {token!r}")

    token = re.sub(r"(?<=\d)d(?=[+-]?\d)", "e", token.lower())
    result = float(evaluate(ast.parse(token, mode="eval").body))
    if not np.isfinite(result):
        raise ValueError(f"Invalid number {token!r}")
    return result


@dataclass(frozen=True)
class Model:
    xyz: np.ndarray
    labels: dict
    elements: list
    materials: dict
    nodal: list
    faces: list
    gradient: np.ndarray | None
    curve: np.ndarray
    times: np.ndarray
    initial: bool


def integer(value):
    if value != int(value):
        raise ValueError(f"Expected an integer, got {value}")
    return int(value)


def brick_mesh(corners, divisions):
    """Trilinearly subdivide a parent brick in FEAP corner order."""
    a, b, c = divisions
    if min(divisions) < 1:
        raise ValueError("Block divisions must be positive")

    def label(i, j, k):
        return 1 + i + (a+1)*(j + (b+1)*k)

    nodes, elements = {}, []
    for k in range(c+1):
        for j in range(b+1):
            for i in range(a+1):
                x, y, z = i/a, j/b, k/c
                N = np.array([(1-x)*(1-y), x*(1-y), x*y, (1-x)*y])
                nodes[label(i,j,k)] = np.r_[(1-z)*N, z*N] @ corners
    for k in range(c):
        for j in range(b):
            for i in range(a):
                elements.append([label(i+di,j+dj,k+dk) for di,dj,dk in (
                    (0,0,0),(1,0,0),(1,1,0),(0,1,0),
                    (0,0,1),(1,0,1),(1,1,1),(0,1,1))])
    return nodes, elements


def read_deck(path, plastic_law="linear"):
    lines = [line.split("!",1)[0].strip() for line in Path(path).read_text().splitlines()]
    if not lines or not lines[0].lower().startswith("feap"):
        raise ValueError("Expected FEAP-style header")
    header = re.split(r"[,\s]+", lines[1])
    if len(header) < 6 or header[3:5] != ["3","3"]:
        raise ValueError("Expected a 3D solid with three translational DOFs")
    i = 2
    params, nodes, elements, materials, corners = {}, {}, {}, {}, {}
    nodal, faces = [], []
    gradient = None
    curve = None
    dt, steps, initial, analysis = None, None, False, False
    material = None
    in_batch = False

    def values(fields):
        return [number(t, params) for t in fields]

    while i < len(lines):
        line = lines[i]
        i += 1
        if not line:
            continue
        fields = re.split(r"[\s,]+", line.lower())
        key, args = fields[0][:4], fields[1:]
        try:
            if key == "para":
                while i < len(lines) and re.match(r"^\w+\s*=", lines[i]):
                    k, expression = lines[i].split("=",1)
                    params[k.strip().lower()] = number(expression.strip(), params)
                    i += 1
            elif key == "mate":
                mid, = map(integer, values(args))
                if mid in materials:
                    raise ValueError(f"Duplicate material {mid}")
                material = materials[mid] = {"kind": "solid", "phases": {}}
            elif key == "soli":
                if args:
                    if material is None or not materials or not corners:
                        raise ValueError("BLEN requires a material and SNOD corner points")
                    # SOLI,a,b,c then BRIC,8, MATE,n and eight corner IDs.
                    dimensions = list(map(integer, values(args)))
                    if i+2 >= len(lines) or not re.fullmatch(r"bric(?:k)?[, ]+8", lines[i].lower()):
                        raise ValueError("Only BRIC,8 blocks are supported")
                    block_mat = integer(number(re.split(r"[,\s]+",lines[i+1])[1], params))
                    ids = list(map(integer, values(re.split(r"[,\s]+", lines[i+2]))))
                    if len(ids) != 8 or nodes or elements or not lines[i+1].lower().startswith("mate"):
                        raise ValueError("Expected a single BLEN brick block")
                    nodes, block = brick_mesh(np.array([corners[n] for n in ids]), dimensions)
                    elements.update({k: (block_mat, conn) for k, conn in enumerate(block, 1)})
                    i += 3
            elif key == "ucon":
                name, data = args[0], values(args[1:])
                if name in ("imn1", "dmn1"):
                    ident, count = map(integer, data)
                    material.update(kind=name[:3], export_id=ident, phase_count=count)
                elif name in ("plss", "voce"):
                    if len(data) not in (6,7):
                        raise ValueError("Expected E nu Y0 Yinf beta Hlin [Voce flag]")
                    law = "voce" if name == "voce" or (len(data)==7 and data[6]==1) else plastic_law
                    material["phases"][1] = (law, *data[:6])
                else:
                    raise ValueError(f"Unsupported material ucon {name}")
            elif key in ("elas", "plas"):
                option, data = args[0][:4], values(args[1:])
                if material["kind"] == "solid":
                    phase = 1
                else:
                    phase, data = integer(data[0]), data[1:]
                phases = material["phases"]
                if key == "elas" and option == "isot":
                    E, nu = data
                    phases[phase] = ("elastic", E, nu, 0., 0., 0., 0.)
                elif key == "plas" and option == "mise":
                    y0, yinf, beta = data
                    _, E, nu, _, _, _, h = phases[phase]
                    phases[phase] = (plastic_law,E,nu,y0,yinf,beta,h)
                elif key == "plas" and option == "hard":
                    h, = data
                    phases[phase] = (*phases[phase][:-1], h)
                elif key == "plas" and option == "voce" and not data:
                    phases[phase] = ("voce", *phases[phase][1:])
                else:
                    raise ValueError(f"Unsupported material record {line}")
            elif key in ("coor", "elem", "snod", "ebou", "edis", "boun", "disp", "forc"):
                while i < len(lines) and re.match(r"^[+\-\d.]", lines[i]):
                    row = values(re.split(r"[,\s]+", lines[i]))
                    if key == "coor":
                        n, inc, *xyz = row
                        if inc or len(xyz)!=3 or integer(n) in nodes:
                            raise ValueError("Expected explicit unique coordinate records with zero increment")
                        nodes[integer(n)] = xyz
                    elif key == "elem":
                        n, inc, m, *conn = map(integer, row)
                        if inc or n in elements or len(conn) not in (4,8):
                            raise ValueError("Expected explicit TET4 or HEX8 records with zero increment")
                        elements[n] = (m, conn)
                    elif key == "snod":
                        if len(row) != 4:
                            raise ValueError("Expected SNOD label x y z")
                        corners[integer(row[0])] = row[1:]
                    elif key in ("ebou", "edis"):
                        if len(row) != 5 or integer(row[0]) not in (1,2,3):
                            raise ValueError(f"Expected {key} axis coordinate v1 v2 v3")
                        faces.append((key,integer(row[0])-1,row[1],row[2:]))
                    else:
                        if len(row) != 5 or row[1] != 0:
                            raise ValueError(f"Expected {key} node 0 v1 v2 v3")
                        nodal.append((key,integer(row[0]),row[2:]))
                    i += 1
            elif key == "peri":
                if args != ["hill"] or lines[i].lower() not in ("mech","mechanical"):
                    raise ValueError("Expected Periodic Hill followed by Mech")
                gradient = np.array([values(re.split(r"[,\s]+",r)) for r in lines[i+1:i+4]])
                if gradient.shape != (3,3):
                    raise ValueError("Expected three rows of displacement gradient")
                i += 4
            elif key == "batc":
                in_batch = True
            elif key == "prop" and in_batch:
                if args != ["1"] or lines[i].lower() != "end":
                    raise ValueError("Only the supplied proportional load table 1 is supported")
                table_type, index = values(re.split(r"[,\s]+",lines[i+1]))
                if (table_type,index) != (2,1) or curve is not None:
                    raise ValueError("Expected a single type-2 linear load table with index 1")
                i += 2
                rows = []
                while i < len(lines) and re.match(r"^[+\-\d.]",lines[i]):
                    rows.append(values(re.split(r"[,\s]+",lines[i])))
                    i += 1
                curve = np.array(rows)
                if curve.ndim != 2 or curve.shape[1]!=2 or len(curve)<2 or np.any(np.diff(curve[:,0])<=0):
                    raise ValueError("Expected increasing time, multiplier pairs")
                in_batch = False
            elif key == "dt" and in_batch:
                dt, = values(args)
                analysis = True
            elif key == "loop" and in_batch and args[0] == "timestep":
                steps = integer(number(args[1], params))
            elif key == "stre" and in_batch and args == ["aver"]:
                initial |= steps is None
            elif key == "end":
                in_batch = False
            elif key == "stop":
                break
            elif key == "blen" or (in_batch and key in ("chec","tol","time","tang","solv","next")):
                pass  # The solver performs equilibrium iterations for every load step.
            else:
                raise ValueError(f"Unsupported FEAP command {line!r}")
        except (ValueError, KeyError, TypeError, IndexError, SyntaxError) as error:
            raise ValueError(f"{path}:{i}: {error}") from error

    if not nodes or not elements or not analysis or not dt or dt<=0 or not steps or steps<1:
        raise ValueError("Deck needs a mesh and BATCH with positive DT and LOOP,timestep")
    used = sorted({n for _,conn in elements.values() for n in conn})
    labels = {n:k for k,n in enumerate(used)}
    if any(n not in nodes for n in used):
        raise ValueError("Element references a missing node")
    for mat in materials.values():
        count = mat.get("phase_count",1)
        if count < 1 or sorted(mat["phases"]) != list(range(1,count+1)):
            raise ValueError("Missing or nonconsecutive phase cards")
    if any(m not in materials for m,_ in elements.values()):
        raise ValueError("Element references a missing material")
    times = dt*np.arange(steps+1)
    if curve is None:
        curve = np.array([[0.,0.],[times[-1],times[-1]]])
    if curve[0,0] > 0 or curve[-1,0] < times[-1] - 1e-10*max(1.,times[-1]):
        raise ValueError("Load table must cover the entire analysis time")
    return Model(np.array([nodes[n] for n in used]), labels,
                 [(m,[labels[n] for n in conn]) for m,conn in elements.values()],
                 materials,nodal,faces,gradient,curve,times,initial)
