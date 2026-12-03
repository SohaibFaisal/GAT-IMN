import numpy as np
import random as rnd
from pathlib import Path
import os
import gmsh
from math import isclose
import math
import coal

from .material_sampling_new import RangeSpec, sample_many_orthotropic_materials, sample_many_interface_materials





def extract_engineering_constants(C, notation='voigt'):
    """
    Extract 9 engineering constants from 6x6 stiffness matrix C.

    Parameters:
        C (6x6 numpy array): stiffness matrix

    Returns:
        dict with E1, E2, E3, nu12, nu13, nu23, G12, G23, G13
    """

    # ----------------------------
    # Check input
    # ----------------------------
    C = np.array(C, dtype=float)
    if C.shape != (6, 6):
        raise ValueError("C must be a 6x6 matrix")

    # print(C)
    # ----------------------------
    # Invert stiffness -> compliance
    # ----------------------------
    S = np.linalg.inv(C)
    # print(S)

    # ----------------------------
    # Extract Young's moduli
    # ----------------------------
    E1 = 1.0 / S[0, 0]
    E2 = 1.0 / S[1, 1]
    E3 = 1.0 / S[2, 2]

    # ----------------------------
    # Extract Poisson ratios
    # ----------------------------
    nu12 = -S[0, 1] / S[0, 0]
    nu13 = -S[0, 2] / S[0, 0]

    nu21 = -S[1, 0] / S[1, 1]
    nu23 = -S[1, 2] / S[1, 1]

    nu31 = -S[2, 0] / S[2, 2]
    nu32 = -S[2, 1] / S[2, 2]

    # ----------------------------
    # Shear moduli
    # ----------------------------
    if notation == 'voigt':  #strictly following abaqus order (initially it was written G12, G23, G13 and returned G12, G23, G13)
        G12 = 1.0 / S[3, 3]
        G13 = 1.0 / S[4, 4]
        G23 = 1.0 / S[5, 5]
    else:
        G23 = 1.0 / S[3, 3]
        G13 = 1.0 / S[4, 4]
        G12 = 1.0 / S[5, 5]

    # ----------------------------
    # Return dictionary
    # ----------------------------
    # print({
    #     "E1": E1, "E2": E2, "E3": E3,
    #     "nu12": nu12, "nu13": nu13, "nu23": nu23,
    #     "G12": G12, "G23": G23, "G13": G13,
    #
    # })
    # return [E1,E2,E3,nu12,nu13,nu23,G12,G23,G13,]  #this was like this previously/
    #corrected this to
    return [E1,E2,E3,nu12,nu13,nu23,G12,G13,G23,]


def split_annulus_face_transfinite(faceTag, cy, cz, ri, ro, xconst,
                                   nThetaQuarter=12, nRad=3):
    """
    faceTag: surface tag (dim=2) of the annulus face on x = xconst
    cy, cz: center in the yz-plane
    ri, ro: inner/outer radii
    nThetaQuarter: divisions per 90deg arc
    nRad: divisions across cohesive thickness
    """
    angles = [0, math.pi/2, math.pi, 3*math.pi/2]

    # Points on inner/outer circles in the face plane (x fixed)
    p_in, p_out = [], []
    for a in angles:
        p_in.append(gmsh.model.occ.addPoint(xconst, cy + ri*math.cos(a), cz + ri*math.sin(a)))
        p_out.append(gmsh.model.occ.addPoint(xconst, cy + ro*math.cos(a), cz + ro*math.sin(a)))

    # Radial lines
    radials = [gmsh.model.occ.addLine(p_in[i], p_out[i]) for i in range(4)]
    gmsh.model.occ.synchronize()

    # Fragment the annulus face with the radial lines -> 4 patches
    outDimTags, _ = gmsh.model.occ.fragment([(2, faceTag)], [(1, l) for l in radials],
                                            removeObject=True, removeTool=True)
    gmsh.model.occ.synchronize()

    patches = [t for (d, t) in outDimTags if d == 2]

    # Set transfinite constraints on each patch
    for s in patches:
        bnd = gmsh.model.getBoundary([(2, s)], oriented=False)
        curves = [tag for (d, tag) in bnd if d == 1]

        # Classify curves by radius using midpoint
        for c in curves:
            x, y, z = gmsh.model.getValue(1, c, [0.5])
            r = math.hypot(y - cy, z - cz)
            if abs(r - ri) < 1e-4 or abs(r - ro) < 1e-4:
                gmsh.model.mesh.setTransfiniteCurve(c, nThetaQuarter)
            else:
                gmsh.model.mesh.setTransfiniteCurve(c, nRad)

        gmsh.model.mesh.setTransfiniteSurface(s)
        gmsh.model.mesh.setRecombine(2, s)

    return patches


def surfaces_on_plane(dim=2, axis="x", value=0.0, L=(1,1,1), eps=None):
    """
    Return surface tags whose bounding box touches the plane axis=value
    (within eps).
    """
    if eps is None:
        eps = 1e-8 * max(L)  # scale-aware tolerance

    tags = []
    for (d, s) in gmsh.model.getEntities(dim):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(d, s)
        if axis == "x":
            if isclose(xmin, value, abs_tol=eps) or isclose(xmax, value, abs_tol=eps):
                tags.append(s)
        elif axis == "y":
            if isclose(ymin, value, abs_tol=eps) or isclose(ymax, value, abs_tol=eps):
                tags.append(s)
        elif axis == "z":
            if isclose(zmin, value, abs_tol=eps) or isclose(zmax, value, abs_tol=eps):
                tags.append(s)
        else:
            raise ValueError("axis must be x, y, or z")
    return tags

def bbox_signature(surf_tag, axis, eps):
    """
    Signature based on bbox ranges in the two directions orthogonal to 'axis'.
    This is usually more stable than CenterOfMass for boolean-fragmented faces.
    """
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, surf_tag)

    # quantize to eps to make hashing robust
    def q(v):
        return round(v / eps)

    if axis == "x":
        return (q(ymin), q(ymax), q(zmin), q(zmax))
    if axis == "y":
        return (q(xmin), q(xmax), q(zmin), q(zmax))
    if axis == "z":
        return (q(xmin), q(xmax), q(ymin), q(ymax))

def set_periodic_pairs(axis, master_tags, slave_tags, shift, L, eps=None):
    """
    Match master/slave by bbox signature and set periodicity.
    shift is (dx,dy,dz) from master -> slave.
    """
    if eps is None:
        eps = 1e-8 * max(L)

    master_map = {}
    for m in master_tags:
        sig = bbox_signature(m, axis, eps)
        master_map.setdefault(sig, []).append(m)

    # affine transform matrix (4x4) flattened row-major for gmsh
    dx, dy, dz = shift
    T = [1,0,0,dx,
         0,1,0,dy,
         0,0,1,dz,
         0,0,0,1]

    used = set()
    for s in slave_tags:
        sig = bbox_signature(s, axis, eps)
        candidates = master_map.get(sig, [])
        if not candidates:
            # If you hit this often, your geometry is not perfectly periodic/imprinted.
            continue

        # Usually there should be exactly one candidate; take first unused
        m = next((c for c in candidates if c not in used), candidates[0])
        used.add(m)

        gmsh.model.mesh.setPeriodic(2, [s], [m], T)

def apply_periodic(Lx, Ly, Lz):
    L = (Lx, Ly, Lz)
    eps = 1e-8 * max(L)   # scale-aware tolerance

    gmsh.model.occ.synchronize()  # IMPORTANT: do once before querying model entities

    # Collect surfaces on each boundary plane
    x0 = surfaces_on_plane(axis="x", value=0.0,   L=L, eps=eps)
    x1 = surfaces_on_plane(axis="x", value=Lx,    L=L, eps=eps)
    y0 = surfaces_on_plane(axis="y", value=0.0,   L=L, eps=eps)
    y1 = surfaces_on_plane(axis="y", value=Ly,    L=L, eps=eps)
    z0 = surfaces_on_plane(axis="z", value=0.0,   L=L, eps=eps)
    z1 = surfaces_on_plane(axis="z", value=Lz,    L=L, eps=eps)

    # Define master->slave shifts (choose your convention)
    set_periodic_pairs("x", master_tags=x0, slave_tags=x1, shift=(Lx, 0, 0), L=L, eps=eps)
    set_periodic_pairs("y", master_tags=y0, slave_tags=y1, shift=(0, Ly, 0), L=L, eps=eps)
    set_periodic_pairs("z", master_tags=z0, slave_tags=z1, shift=(0, 0, Lz), L=L, eps=eps)

# Example:
# apply_periodic(rve_size[0], rve_size[1], rve_size[2])

def check_collision_gmsh( fnc_new_origin, fnc_new_direction_vector, fnc_new_length, fnc_new_diameter,fnc_fiber_shape,fiber_info,rve_info):
    #print('Checking collision gmsh ...')
    gmsh.model.setCurrent("collision_check")

    #for rm3 in gmsh.model.getEntities(3):
    #    gmsh.model.remove_entities([rm3],True)

    if (fnc_fiber_shape == 'cylinder') or (fnc_fiber_shape == 'UD'):
        new_fiber = gmsh.model.occ.addCylinder(fnc_new_origin[0]-fnc_new_length/2*fnc_new_direction_vector[0],
                                   fnc_new_origin[1]-fnc_new_length/2*fnc_new_direction_vector[1],
                                   fnc_new_origin[2]-fnc_new_length/2*fnc_new_direction_vector[2],
                                   fnc_new_length*fnc_new_direction_vector[0],
                                   fnc_new_length*fnc_new_direction_vector[1],
                                   fnc_new_length*fnc_new_direction_vector[2], fnc_new_diameter/2)
    elif fnc_fiber_shape == 'sphere':
        new_fiber = gmsh.model.occ.addSphere(fnc_new_origin[0], fnc_new_origin[1], fnc_new_origin[2], fnc_new_diameter/2)

    gmsh.model.occ.synchronize()
    for a in range(1,new_fiber):
        out, _ = gmsh.model.occ.cut([(3, new_fiber)], [(3, int(a))],-1,False,False)
        if out == []:
            gmsh.model.occ.remove([(3, new_fiber)])
            gmsh.model.occ.synchronize()
            return True
        elif out[0][1] != new_fiber:
            gmsh.model.occ.remove([(3, new_fiber)])
            gmsh.model.occ.remove(out)
            gmsh.model.occ.synchronize()
            return True
    return False

def ellipse_matrix(h,k,a,b,theta):
    c=np.cos(theta)
    s=np.sin(theta)
    Q11= (c**2/a**2)  +  (s**2/b**2)
    Q12 = c * s * (1/a**2 - 1/b**2)
    Q22 = (s**2 / a**2) + (c**2 / b**2)
    Q13 = -h * Q11 - k * Q12
    Q23 = -h * Q12 - k * Q22
    Q33 = h**2 * Q11 + 2 * h * k * Q12 + k**2 * Q22 - 1
    M=np.array([
        [Q11, Q12, Q13],
        [Q12, Q22, Q23],
        [Q13, Q23, Q33]
    ])
    return M


def calculate_s0(A, B):
    # coeff=[a0,a1,a2,a3]
    a3 = np.linalg.det(A)
    a0 = np.linalg.det(B)

    a2 = (-2 * A[1, 1] * B[0, 2] + 2 * A[1, 2] * B[0, 1]) * A[0, 2] + (
                2 * A[0, 2] * B[1, 2] + 2 * A[1, 2] * B[0, 2] - 2 * A[2, 2] * B[0, 1]) * A[0, 1] + (
                     A[1, 1] * B[2, 2] - 2 * A[1, 2] * B[1, 2] + A[2, 2] * B[1, 1]) * A[0, 0] - A[0, 1] ** 2 * B[2, 2] - \
         A[0, 2] ** 2 * B[1, 1] + A[1, 1] * A[2, 2] * B[0, 0] - A[1, 2] ** 2 * B[0, 0]
    a1 = (B[0, 0] * B[1, 1] - B[0, 1] ** 2) * A[2, 2] + (-2 * B[0, 0] * B[1, 2] + 2 * B[0, 1] * B[0, 2]) * A[1, 2] + (
                B[0, 0] * B[2, 2] - B[0, 2] ** 2) * A[1, 1] + (2 * B[0, 1] * B[1, 2] - 2 * B[0, 2] * B[1, 1]) * A[
             0, 2] + (-2 * B[0, 1] * B[2, 2] + 2 * B[0, 2] * B[1, 2]) * A[0, 1] + (B[1, 1] * B[2, 2] - B[1, 2] ** 2) * \
         A[0, 0]

    if a1 > 0 or a2 > 0:
        s0 = a3 * (27 * (a0 * a3) ** 2 - 18 * a0 * a1 * a2 * a3 + 4 * a0 * a2 ** 3 + 4 * a3 * a1 ** 3 - (a1 * a2) ** 2)
    else:
        s0 = -1

    return s0


def aabb(theta, phi, beta, l, a, b):
    # 1. Calculate the X, Y, and Z components of the rotated major semi-axis (v)
    vx = -np.cos(beta) * np.cos(theta) * np.cos(phi) - np.sin(beta) * np.sin(theta)
    vy = np.sin(beta) * np.cos(theta) - np.cos(beta) * np.sin(theta) * np.cos(phi)
    vz = np.cos(beta) * np.sin(phi)

    # 2. Calculate the X, Y, and Z components of the rotated minor semi-axis (w)
    wx = np.sin(beta) * np.cos(theta) * np.cos(phi) - np.cos(beta) * np.sin(theta)
    wy = np.cos(beta) * np.cos(theta) + np.sin(beta) * np.sin(theta) * np.cos(phi)
    wz = -np.sin(beta) * np.sin(phi)

    # 3. Calculate the absolute maximum extents (Support Function)
    x_max = 0.5 * l * abs(np.sin(phi) * np.cos(theta)) + np.sqrt(a ** 2 * vx ** 2 + b ** 2 * wx ** 2)
    y_max = 0.5 * l * abs(np.sin(phi) * np.sin(theta)) + np.sqrt(a ** 2 * vy ** 2 + b ** 2 * wy ** 2)
    z_max = 0.5 * l * abs(np.cos(phi)) + np.sqrt(a ** 2 * vz ** 2 + b ** 2 * wz ** 2)

    return [x_max, y_max, z_max]


def coal_rotation_matrix(theta, phi, beta):
    # 0. The Base Alignment (Z to X)
    # Pitch 90 degrees (pi/2) around the Y-axis so the default Z-aligned cylinder
    # falls flat onto the X-axis before we apply any of your fiber orientations.
    R_align = np.array([
        [0, 0, 1],
        [0, 1, 0],
        [-1, 0, 0]
    ])

    # 1. Roll around the local X-axis
    beta = -beta
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(beta), -np.sin(beta)],
        [0, np.sin(beta), np.cos(beta)]
    ])

    # 2. Pitch around the Y-axis
    p = phi - (np.pi / 2)
    Ry = np.array([
        [np.cos(p), 0, np.sin(p)],
        [0, 1, 0],
        [-np.sin(p), 0, np.cos(p)]
    ])

    # 3. Yaw around the Z-axis
    Rz = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])

    # Multiply them Right-to-Left: R_align happens FIRST, then Rx, Ry, Rz
    return Rz @ Ry @ Rx @ R_align


def narrow_phase_gmsh(rve_size, fnc_new_origin, theta, phi, beta, fnc_new_length, a, b, fnc_fiber_shape,
                      conflicting_fibers, all_fiber_info):  # changehere
    gmsh.model.setCurrent("narrowphase")

    existing_occ_entities = gmsh.model.occ.getEntities()
    if existing_occ_entities:
        gmsh.model.occ.remove(existing_occ_entities, recursive=True)

    conflicting_fiber_tags = []
    if fnc_fiber_shape == 'UCD':
        direction = [1, 0, 0]
        current_fiber = gmsh.model.occ.addCylinder(fnc_new_origin[0] - rve_size[0] * direction[0],
                                                   fnc_new_origin[1] - rve_size[0] * direction[1],
                                                   fnc_new_origin[2] - rve_size[0] * direction[2],
                                                   2 * rve_size[0] * direction[0],
                                                   2 * rve_size[0] * direction[1],
                                                   2 * rve_size[0] * direction[2], a)
    elif fnc_fiber_shape == 'UED':
        direction = [1, 0, 0]
        r1 = a
        r2 = b
        if r2 > r1:
            temp = r1
            r1 = r2
            r2 = temp
            beta = beta + np.pi / 2
        major_axis = [0, np.sin(beta), np.cos(beta)]

        cx = fnc_new_origin[0] - rve_size[0] * direction[0]
        cy = fnc_new_origin[1] - rve_size[0] * direction[1]
        cz = fnc_new_origin[2] - rve_size[0] * direction[2]
        ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction, xAxis=major_axis)
        loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
        surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

        extrude_len = 2 * rve_size[0]
        out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                              extrude_len * direction[0],
                                              extrude_len * direction[1],
                                              extrude_len * direction[2])

        current_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

    elif fnc_fiber_shape == 'cylinder':
        direction = [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
        current_fiber = gmsh.model.occ.addCylinder(fnc_new_origin[0] - fnc_new_length / 2 * direction[0],
                                                   fnc_new_origin[1] - fnc_new_length / 2 * direction[1],
                                                   fnc_new_origin[2] - fnc_new_length / 2 * direction[2],
                                                   fnc_new_length * direction[0],
                                                   fnc_new_length * direction[1],
                                                   fnc_new_length * direction[2], a)
    elif fnc_fiber_shape == 'ellcyl':
        direction = [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
        r1 = a
        r2 = b

        if r2 > r1:
            temp = r1
            r1 = r2
            r2 = temp
            beta = beta + np.pi / 2

        vx = -np.cos(beta) * np.cos(theta) * np.cos(phi) - np.sin(beta) * np.sin(theta)
        vy = np.sin(beta) * np.cos(theta) - np.cos(beta) * np.sin(theta) * np.cos(phi)
        vz = np.cos(beta) * np.sin(phi)
        major_axis = [vx, vy, vz]

        cx = fnc_new_origin[0] - fnc_new_length / 2 * direction[0]
        cy = fnc_new_origin[1] - fnc_new_length / 2 * direction[1]
        cz = fnc_new_origin[2] - fnc_new_length / 2 * direction[2]

        ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction, xAxis=major_axis)

        loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
        surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

        extrude_len = fnc_new_length
        out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                              extrude_len * direction[0],
                                              extrude_len * direction[1],
                                              extrude_len * direction[2])

        current_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

    for c in conflicting_fibers:
        if all_fiber_info[c[0]][c[1]][5] == 'UCD':
            direction = [1, 0, 0]
            conflicting_fiber = gmsh.model.occ.addCylinder(
                all_fiber_info[c[0]][c[1]][0][0] - rve_size[0] * direction[0],
                all_fiber_info[c[0]][c[1]][0][1] - rve_size[0] * direction[1],
                all_fiber_info[c[0]][c[1]][0][2] - rve_size[0] * direction[2],
                2 * rve_size[0] * direction[0],
                2 * rve_size[0] * direction[1],
                2 * rve_size[0] * direction[2], all_fiber_info[c[0]][c[1]][1][0] * 1.0001 / 2)
        elif all_fiber_info[c[0]][c[1]][5] == 'cylinder':
            direction = [np.sin(all_fiber_info[c[0]][c[1]][4]) * np.cos(all_fiber_info[c[0]][c[1]][3]),
                         np.sin(all_fiber_info[c[0]][c[1]][4]) * np.sin(all_fiber_info[c[0]][c[1]][3]),
                         np.cos(all_fiber_info[c[0]][c[1]][4])]
            conflicting_fiber = gmsh.model.occ.addCylinder(
                all_fiber_info[c[0]][c[1]][0][0] - all_fiber_info[c[0]][c[1]][2] / 2 * direction[0],
                all_fiber_info[c[0]][c[1]][0][1] - all_fiber_info[c[0]][c[1]][2] / 2 * direction[1],
                all_fiber_info[c[0]][c[1]][0][2] - all_fiber_info[c[0]][c[1]][2] / 2 * direction[2],
                all_fiber_info[c[0]][c[1]][2] * direction[0],
                all_fiber_info[c[0]][c[1]][2] * direction[1],
                all_fiber_info[c[0]][c[1]][2] * direction[2], all_fiber_info[c[0]][c[1]][1][0] * 1.0001 / 2)

        elif all_fiber_info[c[0]][c[1]][5] == 'UED':
            direction = [1, 0, 0]
            r1 = all_fiber_info[c[0]][c[1]][1][0] * 1.0001 / 2
            r2 = all_fiber_info[c[0]][c[1]][1][1] * 1.0001 / 2
            beta = all_fiber_info[c[0]][c[1]][1][2]

            if r2 > r1:
                temp = r1
                r1 = r2
                r2 = temp
                beta = beta + np.pi / 2

            major_axis = [0, np.sin(beta), np.cos(beta)]

            cx = all_fiber_info[c[0]][c[1]][0][0] - rve_size[0] * direction[0]
            cy = all_fiber_info[c[0]][c[1]][0][1] - rve_size[0] * direction[1]
            cz = all_fiber_info[c[0]][c[1]][0][2] - rve_size[0] * direction[2]

            ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction, xAxis=major_axis)
            loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
            surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

            extrude_len = 2 * rve_size[0]
            out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                                  extrude_len * direction[0],
                                                  extrude_len * direction[1],
                                                  extrude_len * direction[2])

            conflicting_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

        elif all_fiber_info[c[0]][c[1]][5] == 'ellcyl':
            theta = all_fiber_info[c[0]][c[1]][3]
            phi = all_fiber_info[c[0]][c[1]][4]
            beta = all_fiber_info[c[0]][c[1]][1][2]
            direction = [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]

            r1 = all_fiber_info[c[0]][c[1]][1][0] * 1.0001 / 2
            r2 = all_fiber_info[c[0]][c[1]][1][1] * 1.0001 / 2
            length = all_fiber_info[c[0]][c[1]][2]

            if r2 > r1:
                temp = r1
                r1 = r2
                r2 = temp
                beta = beta + np.pi / 2

            vx = -np.cos(beta) * np.cos(theta) * np.cos(phi) - np.sin(beta) * np.sin(theta)
            vy = np.sin(beta) * np.cos(theta) - np.cos(beta) * np.sin(theta) * np.cos(phi)
            vz = np.cos(beta) * np.sin(phi)
            major_axis = [vx, vy, vz]

            cx = all_fiber_info[c[0]][c[1]][0][0] - length / 2 * direction[0]
            cy = all_fiber_info[c[0]][c[1]][0][1] - length / 2 * direction[1]
            cz = all_fiber_info[c[0]][c[1]][0][2] - length / 2 * direction[2]

            ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction, xAxis=major_axis)
            loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
            surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

            extrude_len = length
            out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                                  extrude_len * direction[0],
                                                  extrude_len * direction[1],
                                                  extrude_len * direction[2])

            conflicting_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

        conflicting_fiber_tags.append(conflicting_fiber)

    for fiber_tag in conflicting_fiber_tags:
        out, _ = gmsh.model.occ.intersect([(3, current_fiber)], [(3, fiber_tag)], -1, False, False)

        if len(out) > 0:
            return True

    return False


def coal_phase(rve_size, fnc_new_origin, theta, phi, beta, fnc_new_length, a, b, fnc_fiber_shape, all_fiber_info,
               fnc_coal_collision_fiber, existing_fibers, registered_objects_list):
    fnc_coal_collision_fiber.computeAABB()
    req = coal.CollisionRequest()

    conflicting_fibers = []

    registered_objects = registered_objects_list

    for old_fiber in registered_objects:

        if not fnc_coal_collision_fiber.getAABB().overlap(old_fiber.getAABB()):
            continue

            # NARROW PHASE
        res = coal.CollisionResult()
        coal.collide(fnc_coal_collision_fiber, old_fiber, req, res)

        if res.isCollision():
            # Narrow phase failed
            fi_index, str_f = existing_fibers[id(old_fiber)]
            failed_shape = all_fiber_info[fi_index][str_f][5]

            if failed_shape in ['cylinder', 'UCD'] and fnc_fiber_shape in ['cylinder', 'UCD']:
                return True

            conflicting_fibers.append([fi_index, str_f])

    if len(conflicting_fibers) == 0:
        return False
    elif len(conflicting_fibers) > 3:
        return True

    return narrow_phase_gmsh(rve_size, fnc_new_origin, theta, phi, beta, fnc_new_length, a, b, fnc_fiber_shape,
                             conflicting_fibers, all_fiber_info)


def check_collision_gmsh_new(fnc_new_origin, theta, phi, fnc_new_length, fnc_new_diameter_a, fiber_collision_tolerance,
                             fnc_fiber_shape, all_fiber_info, fiber_info, rve_info, fnc_new_diameter_b, beta,
                             fnc_coal_collision_fiber, existing_fibers, registered_objects_list):
    # if not existing_fibers:
    #     return False
    rve_size = rve_info['MATRIX']['size']
    fnc_new_length = fnc_new_length + fiber_collision_tolerance
    a = (fnc_new_diameter_a + fiber_collision_tolerance) * 1.001 / 2
    b = (fnc_new_diameter_b + fiber_collision_tolerance) * 1.001 / 2
    fnc_new_diameter = fnc_new_diameter_a + fiber_collision_tolerance
    fnc_new_direction_vector = np.array([np.sin(phi) * np.cos(theta), np.sin(phi) *
                                         np.sin(theta), np.cos(phi)])
    new_angle = beta
    for fi in all_fiber_info + [fiber_info]:
        for k, v in fi.items():
            if v[0][0] == -1:
                return False
            else:
                # for parallel checking
                v_dir = np.array([np.sin(v[4]) * np.cos(v[3]), np.sin(v[4]) * np.sin(v[3]), np.cos(v[4])])
                # is_parallel = math.isclose(abs(np.dot(fnc_new_direction_vector, v_dir)), 1.0, abs_tol=1e-5)
                is_parallel = math.isclose(theta, v[3], abs_tol=1e-8) and math.isclose(phi, v[4], abs_tol=1e-8)

                if fnc_fiber_shape == 'sphere' and v[5] in ['cylinder', 'ellcyl', 'UCD', 'UED']:
                    # print('hello')
                    r_sphere = fnc_new_diameter * 1.001 / 2
                    a_fiber = v[1][0] * 1.001 / 2
                    b_fiber = v[1][1] * 1.001 / 2 if v[5] in ['ellcyl', 'UED'] else a_fiber
                    L_fiber = v[2] if v[5] not in ['UCD', 'UED'] else rve_size[0] * 3

                    R_fiber = coal_rotation_matrix(v[3], v[4], v[1][2])

                    origins_to_check = [v[0]]
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            origins_to_check.append(
                                fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0])

                    for center_fiber in origins_to_check:
                        offset_local = np.dot(R_fiber.T, np.array(fnc_new_origin) - np.array(center_fiber))
                        local_axial_dist = abs(offset_local[2])
                        local_k = offset_local[1]
                        local_h = -offset_local[0]

                        if local_axial_dist < (L_fiber / 2) + r_sphere:
                            mat_sphere = ellipse_matrix(local_h, local_k, r_sphere, r_sphere, 0.0)
                            mat_ellcyl = ellipse_matrix(0.0, 0.0, a_fiber, b_fiber, 0.0)
                            if calculate_s0(mat_sphere, mat_ellcyl) <= 0:
                                return True

                elif fnc_fiber_shape in ['cylinder', 'ellcyl', 'UCD', 'UED'] and v[5] == 'sphere':
                    # print('hello')
                    r_sphere = v[1][0] * 1.001 / 2
                    a_fiber = a
                    b_fiber = b if fnc_fiber_shape in ['ellcyl', 'UED'] else a
                    L_fiber = fnc_new_length if fnc_fiber_shape not in ['UCD', 'UED'] else rve_size[0] * 3

                    R_fiber = coal_rotation_matrix(theta, phi, beta)

                    origins_to_check = [v[0]]
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            origins_to_check.append(
                                fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0])

                    for center_sphere in origins_to_check:
                        offset_local = np.dot(R_fiber.T, np.array(center_sphere) - np.array(fnc_new_origin))
                        local_axial_dist = abs(offset_local[2])
                        local_k = offset_local[1]
                        local_h = -offset_local[0]

                        if local_axial_dist < (L_fiber / 2) + r_sphere:
                            mat_sphere = ellipse_matrix(local_h, local_k, r_sphere, r_sphere, 0.0)
                            mat_ellcyl = ellipse_matrix(0.0, 0.0, a_fiber, b_fiber, 0.0)
                            if calculate_s0(mat_sphere, mat_ellcyl) <= 0:
                                return True

                elif fnc_fiber_shape == 'sphere' and v[5] == 'sphere':
                    # print('hello')
                    r_new = fnc_new_diameter * 1.001 / 2
                    r_old = v[1][0] * 1.001 / 2

                    origins_to_check = [v[0]]
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            origins_to_check.append(
                                fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0])

                    for center_sphere in origins_to_check:
                        distance = ((fnc_new_origin[0] - center_sphere[0]) ** 2 +
                                    (fnc_new_origin[1] - center_sphere[1]) ** 2 +
                                    (fnc_new_origin[2] - center_sphere[2]) ** 2) ** 0.5
                        if distance < r_new + r_old:
                            return True

                elif fnc_fiber_shape in ['cylinder', 'ellcyl'] and v[5] in ['cylinder', 'ellcyl'] and is_parallel:

                    a_new = a if fnc_fiber_shape == 'ellcyl' else fnc_new_diameter * 1.001 / 2
                    b_new = b if fnc_fiber_shape == 'ellcyl' else a_new
                    L_new = fnc_new_length

                    aa_old = v[1][0] * 1.001 / 2
                    bb_old = v[1][1] * 1.001 / 2 if v[5] == 'ellcyl' else aa_old
                    L_old = v[2]

                    # Align frame to the shared trajectory (theta, phi) with ZERO twist
                    R_align = coal_rotation_matrix(v[3], v[4], 0.0)

                    origins_to_check = [v[0]]
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            origins_to_check.append(
                                fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0])

                    for center_fiber in origins_to_check:
                        offset_local = np.dot(R_align.T, np.array(fnc_new_origin) - np.array(center_fiber))
                        local_h = -offset_local[0]
                        local_k = offset_local[1]
                        local_axial_dist = abs(offset_local[2])

                        if local_axial_dist < (L_new + L_old) * 1.0001 / 2:
                            # 2D Bounding Box fast check using their native betas
                            x_dist = np.sqrt(((a_new * np.cos(beta)) ** 2) + ((b_new * np.sin(beta)) ** 2)) + np.sqrt(
                                ((aa_old * np.cos(v[1][2])) ** 2) + ((bb_old * np.sin(v[1][2])) ** 2))
                            y_dist = np.sqrt(((b_new * np.cos(beta)) ** 2) + ((a_new * np.sin(beta)) ** 2)) + np.sqrt(
                                ((bb_old * np.cos(v[1][2])) ** 2) + ((aa_old * np.sin(v[1][2])) ** 2))

                            if abs(local_h) < x_dist and abs(local_k) < y_dist:
                                mat_new = ellipse_matrix(local_h, local_k, a_new, b_new, beta)
                                mat_old = ellipse_matrix(0.0, 0.0, aa_old, bb_old, v[1][2])
                                if calculate_s0(mat_new, mat_old) <= 0:
                                    return True

                elif fnc_fiber_shape == 'UCD' and ((v[5] == 'UCD' or (
                        v[5] == 'cylinder' and math.isclose(v[3], 0, abs_tol=1e-5) and math.isclose(v[4], np.pi / 2,
                                                                                                    abs_tol=1e-5))) or (
                                                           v[5] == 'UED' or (v[5] == 'ellcyl' and math.isclose(v[3], 0,
                                                                                                               abs_tol=1e-5) and math.isclose(
                                                           v[4], np.pi / 2, abs_tol=1e-5)))):

                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            new_origin = fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0]
                            if v[5] == 'UCD' or (
                                    v[5] == 'cylinder' and math.isclose(v[3], 0, abs_tol=1e-5) and math.isclose(v[4],
                                                                                                                np.pi / 2,
                                                                                                                abs_tol=1e-5)):
                                distance = ((new_origin[1] - fnc_new_origin[1]) ** 2 + (
                                            new_origin[2] - fnc_new_origin[2]) ** 2) ** 0.5
                                if distance < (fnc_new_diameter + v[1][0]) * 1.0001 / 2:
                                    return True
                            elif v[5] == 'UED' or (
                                    v[5] == 'ellcyl' and math.isclose(v[3], 0, abs_tol=1e-5) and math.isclose(v[4],
                                                                                                              np.pi / 2,
                                                                                                              abs_tol=1e-5)):
                                a = fnc_new_diameter * 1.001 / 2
                                b = fnc_new_diameter * 1.001 / 2
                                h_a = fnc_new_origin[2]
                                k_a = fnc_new_origin[1]
                                h_b = new_origin[2]
                                k_b = new_origin[1]
                                aa = (v[1][0]) * 1.001 / 2
                                bb = (v[1][1]) * 1.001 / 2
                                angle = v[1][2]
                                dist_y = abs(k_a - k_b)
                                dist_z = abs(h_a - h_b)
                                y_dist = np.sqrt(
                                    ((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                                    ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                                z_dist = np.sqrt(
                                    ((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                                    ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                                if dist_y < y_dist and dist_z < z_dist:
                                    s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                                      ellipse_matrix(h_b, k_b, aa, bb, angle))
                                    if s0 <= 0:
                                        return True
                    if v[5] == 'UCD' or (
                            v[5] == 'cylinder' and math.isclose(v[3], 0, abs_tol=1e-5) and math.isclose(v[4], np.pi / 2,
                                                                                                        abs_tol=1e-5)):
                        distance = ((v[0][2] - fnc_new_origin[2]) ** 2 + (v[0][1] - fnc_new_origin[1]) ** 2) ** 0.5
                        if distance < (fnc_new_diameter + v[1][0]) * 1.0001 / 2:
                            return True
                    elif v[5] == 'UED' or (
                            v[5] == 'ellcyl' and math.isclose(v[3], 0, abs_tol=1e-5) and math.isclose(v[4], np.pi / 2,
                                                                                                      abs_tol=1e-5)):
                        a = fnc_new_diameter * 1.001 / 2
                        b = fnc_new_diameter * 1.001 / 2
                        h_a = fnc_new_origin[2]
                        k_a = fnc_new_origin[1]
                        new_origin = v[0]
                        h_b = new_origin[2]
                        k_b = new_origin[1]
                        aa = (v[1][0]) * 1.001 / 2
                        bb = (v[1][1]) * 1.001 / 2
                        angle = v[1][2]
                        dist_y = abs(k_a - k_b)
                        dist_z = abs(h_a - h_b)
                        y_dist = np.sqrt(((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                            ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                        z_dist = np.sqrt(((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                            ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                        if dist_y < y_dist and dist_z < z_dist:
                            s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                              ellipse_matrix(h_b, k_b, aa, bb, angle))
                            if s0 <= 0:
                                return True

                elif fnc_fiber_shape == 'cylinder' and np.allclose(fnc_new_direction_vector, [1, 0, 0], atol=1e-5) and (
                        (v[5] == 'UCD') or (v[5] == 'UED')):
                    print('hello2')
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            new_origin = fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0]
                            if v[5] == 'UCD':
                                distance = ((new_origin[1] - fnc_new_origin[1]) ** 2 + (
                                            new_origin[2] - fnc_new_origin[2]) ** 2) ** 0.5
                                if distance < (fnc_new_diameter + v[1][0]) * 1.0001 / 2:
                                    return True
                            elif v[5] == 'UED':
                                a = fnc_new_diameter * 1.001 / 2
                                b = fnc_new_diameter * 1.001 / 2
                                h_a = fnc_new_origin[2]
                                k_a = fnc_new_origin[1]
                                h_b = new_origin[2]
                                k_b = new_origin[1]
                                aa = (v[1][0]) * 1.001 / 2
                                bb = (v[1][1]) * 1.001 / 2
                                angle = v[1][2]
                                dist_y = abs(k_a - k_b)
                                dist_z = abs(h_a - h_b)
                                y_dist = np.sqrt(
                                    ((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                                    ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                                z_dist = np.sqrt(
                                    ((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                                    ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                                if dist_y < y_dist and dist_z < z_dist:
                                    s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                                      ellipse_matrix(h_b, k_b, aa, bb, angle))
                                    if s0 <= 0:
                                        return True

                    if v[5] == 'UCD':
                        distance = ((v[0][2] - fnc_new_origin[2]) ** 2 + (v[0][1] - fnc_new_origin[1]) ** 2) ** 0.5
                        if distance < (fnc_new_diameter + v[1][0]) * 1.0001 / 2:
                            return True
                    elif v[5] == 'UED':
                        a = fnc_new_diameter * 1.001 / 2
                        b = fnc_new_diameter * 1.001 / 2
                        h_a = fnc_new_origin[2]
                        k_a = fnc_new_origin[1]
                        new_origin = v[0]
                        h_b = new_origin[2]
                        k_b = new_origin[1]
                        aa = (v[1][0]) * 1.001 / 2
                        bb = (v[1][1]) * 1.001 / 2
                        angle = v[1][2]
                        dist_y = abs(k_a - k_b)
                        dist_z = abs(h_a - h_b)
                        y_dist = np.sqrt(((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                            ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                        z_dist = np.sqrt(((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                            ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                        if dist_y < y_dist and dist_z < z_dist:
                            s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                              ellipse_matrix(h_b, k_b, aa, bb, angle))
                            if s0 <= 0:
                                return True

                elif fnc_fiber_shape == 'UED' and (
                        (math.isclose(v[3], 0, abs_tol=1e-5) and math.isclose(v[4], np.pi / 2, abs_tol=1e-5)) or v[
                    5] == 'UCD' or v[5] == 'UED'):

                    h_a = fnc_new_origin[2]
                    k_a = fnc_new_origin[1]
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            new_origin = fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0]
                            h_b = new_origin[2]
                            k_b = new_origin[1]
                            aa = (v[1][0]) * 1.001 / 2
                            bb = (v[1][1]) * 1.001 / 2
                            angle = v[1][2]
                            dist_y = abs(k_a - k_b)
                            dist_z = abs(h_a - h_b)
                            y_dist = np.sqrt(((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                                ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                            z_dist = np.sqrt(((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                                ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                            if dist_y < y_dist and dist_z < z_dist:
                                s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                                  ellipse_matrix(h_b, k_b, aa, bb, angle))
                                if s0 <= 0:
                                    return True
                    h_b = v[0][2]
                    k_b = v[0][1]
                    aa = (v[1][0]) * 1.001 / 2
                    bb = (v[1][1]) * 1.001 / 2
                    angle = v[1][2]
                    dist_y = abs(k_a - k_b)
                    dist_z = abs(h_a - h_b)
                    y_dist = np.sqrt(((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                        ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                    z_dist = np.sqrt(((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                        ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                    if dist_y < y_dist and dist_z < z_dist:
                        s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                          ellipse_matrix(h_b, k_b, aa, bb, angle))
                        if s0 <= 0:
                            return True

                elif fnc_fiber_shape == 'ellcyl' and np.allclose(fnc_new_direction_vector, [1, 0, 0], atol=1e-5) and (
                        v[5] == 'UCD' or v[5] == 'UED'):
                    print('hello3')
                    h_a = fnc_new_origin[2]
                    k_a = fnc_new_origin[1]
                    if v[-1] == 'yes_periodicity':
                        for p in v[6]:
                            new_origin = fi['p' + str(k) + ',' + str(p[3]) + ',' + str(p[4]) + ',' + str(p[5])][0]
                            h_b = new_origin[2]
                            k_b = new_origin[1]
                            aa = (v[1][0]) * 1.001 / 2
                            bb = (v[1][1]) * 1.001 / 2
                            angle = v[1][2]
                            dist_y = abs(k_a - k_b)
                            dist_z = abs(h_a - h_b)
                            y_dist = np.sqrt(((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                                ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                            z_dist = np.sqrt(((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                                ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                            if dist_y < y_dist and dist_z < z_dist:
                                s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                                  ellipse_matrix(h_b, k_b, aa, bb, angle))
                                if s0 <= 0:
                                    return True
                    new_origin = v[0]
                    h_b = new_origin[2]
                    k_b = new_origin[1]
                    aa = (v[1][0]) * 1.001 / 2
                    bb = (v[1][1]) * 1.001 / 2
                    angle = v[1][2]
                    dist_y = abs(k_a - k_b)
                    dist_z = abs(h_a - h_b)
                    y_dist = np.sqrt(((b * np.cos(new_angle)) ** 2) + ((a * np.sin(new_angle)) ** 2)) + np.sqrt(
                        ((bb * np.cos(angle)) ** 2) + ((aa * np.sin(angle)) ** 2))
                    z_dist = np.sqrt(((a * np.cos(new_angle)) ** 2) + ((b * np.sin(new_angle)) ** 2)) + np.sqrt(
                        ((aa * np.cos(angle)) ** 2) + ((bb * np.sin(angle)) ** 2))
                    if dist_y < y_dist and dist_z < z_dist:
                        s0 = calculate_s0(ellipse_matrix(h_a, k_a, a, b, new_angle),
                                          ellipse_matrix(h_b, k_b, aa, bb, angle))
                        if s0 <= 0:
                            return True

                else:
                    # print('check')
                    return coal_phase(rve_size, fnc_new_origin, theta, phi, beta, fnc_new_length, a, b, fnc_fiber_shape,
                                      all_fiber_info + [fiber_info], fnc_coal_collision_fiber, existing_fibers,
                                      registered_objects_list)

def check_collision_gmsh_new_2d(fnc_new_origin, fnc_new_diameter_a, fnc_new_diameter_b, fiber_collision_tolerance, all_fiber_info, fiber_info, rve_info, beta):
    # if not existing_fibers:
    #     return False
    rve_size = rve_info['MATRIX']['size']
    a = (fnc_new_diameter_a + fiber_collision_tolerance) * 1.001 / 2
    b = (fnc_new_diameter_b + fiber_collision_tolerance) * 1.001 / 2
    for fi in all_fiber_info + [fiber_info]:
        for k, v in fi.items():
            if v[0][0] == -1:
                return False
            else:
                a_new = a
                b_new = b
                mat_new = ellipse_matrix(fnc_new_origin[0], fnc_new_origin[1], a_new, b_new, beta)

                # origins_to_check = [v[0]]
                if v[-1] == 'yes_periodicity': #comebackhere
                    for p in v[2]:
                        h_old = fi['p' + str(k) + ',' + str(p[2]) + ',' + str(p[3])][0][0]
                        k_old = fi['p' + str(k) + ',' + str(p[2]) + ',' + str(p[3])][0][1]
                        a_old = fi['p' + str(k) + ',' + str(p[2]) + ',' + str(p[3])][1][0] * 1.001 / 2
                        b_old = fi['p' + str(k) + ',' + str(p[2]) + ',' + str(p[3])][1][1] * 1.001 / 2
                        beta_old = fi['p' + str(k) + ',' + str(p[2]) + ',' + str(p[3])][1][2]
                        mat_old = ellipse_matrix(h_old,k_old,a_old,b_old,beta_old)
                        if calculate_s0(mat_new, mat_old) <= 0:
                            return True
                mat_old = ellipse_matrix(v[0][0],v[0][1],v[1][0]*1.001/2.0,v[1][1]*1.001/2.0,v[1][2])
                if calculate_s0(mat_new, mat_old) <= 0:
                    return True

def clean_collision_check(a):
    if a == 0:
        return
    gmsh.model.setCurrent("collision_check")
    for xx in gmsh.model.occ.getEntities(3)[-a:]:
        gmsh.model.occ.remove([xx])
    gmsh.model.occ.synchronize()




def check_periodicity_gmsh(fnc_new_origin, fnc_new_direction_vector,fnc_new_length, fnc_new_diameter, fnc_rve, fnc_fiber_shape):
    periodic_origins = []
    final_periodic_origins = []
    periodic_possibilities = [-1, 0, 1]
    min_distance = 0.01
    #print('checking periodicity gmsh ...')
    gmsh.model.setCurrent("periodicity_check")
    # for rm3 in gmsh.model.getEntities(3):
    #     gmsh.model.remove_entities([rm3],True)
    gmsh.model.removeEntities(gmsh.model.getEntities(), recursive=True)
    gmsh.model.occ.synchronize()

    if (fnc_fiber_shape == 'cylinder') :
        fiber = gmsh.model.occ.addCylinder(fnc_new_origin[0]-fnc_new_length/2*fnc_new_direction_vector[0],
                                   fnc_new_origin[1]-fnc_new_length/2*fnc_new_direction_vector[1],
                                   fnc_new_origin[2]-fnc_new_length/2*fnc_new_direction_vector[2],
                                   fnc_new_length*fnc_new_direction_vector[0],
                                   fnc_new_length*fnc_new_direction_vector[1],
                                   fnc_new_length*fnc_new_direction_vector[2], fnc_new_diameter/2)

    elif fnc_fiber_shape == 'UD':
        direction = [1, 0, 0]
        fiber = gmsh.model.occ.addCylinder(fnc_new_origin[0]-fnc_rve[0]/2,
                                   fnc_new_origin[1],
                                   fnc_new_origin[2],
                                   fnc_rve[0]*direction[0],
                                   fnc_rve[1]*direction[1],
                                   fnc_rve[2]*direction[2], fnc_new_diameter/2)

    elif fnc_fiber_shape == 'sphere':
        fiber = gmsh.model.occ.addSphere(fnc_new_origin[0], fnc_new_origin[1], fnc_new_origin[2], fnc_new_diameter / 2)

    if fnc_fiber_shape == 'UD':

        box = gmsh.model.occ.addBox(-fnc_rve[0], 0, 0, fnc_rve[0]*3, fnc_rve[1], fnc_rve[2])
    else:
        box = gmsh.model.occ.addBox(0, 0, 0, fnc_rve[0], fnc_rve[1], fnc_rve[2])
    gmsh.model.occ.synchronize()
    vol = gmsh.model.occ.getMass(3, fiber)
    a = gmsh.model.occ.cut([(3, fiber)], [(3, box)], -1, True, True)

    gmsh.model.occ.synchronize()
    if a[0] == []:
        gmsh.model.occ.synchronize()
        return []
    else:
        new_vol = gmsh.model.occ.getMass(3, a[0][0][1])
        if new_vol > 0.96*vol or new_vol < 0.04*vol:
            gmsh.model.occ.synchronize()
            return False

        gmsh.model.occ.remove([(3, box)])
        box = gmsh.model.occ.addBox(0, 0, 0, fnc_rve[0], fnc_rve[1], fnc_rve[2])
        if fnc_fiber_shape == 'UD':


            for y in periodic_possibilities:
                for z in periodic_possibilities:
                    if y == 0 and z == 0:
                        continue
                    else:
                        xx = fnc_new_origin[0]
                        yy = fnc_new_origin[1] + y * fnc_rve[1]
                        zz = fnc_new_origin[2] + z * fnc_rve[2]
                        periodic_origins.append([xx, yy, zz, 0,y,z])

        else:

            for x in periodic_possibilities:
                for y in periodic_possibilities:
                    for z in periodic_possibilities:
                        if x == 0 and y == 0 and z == 0:
                            continue
                        else:
                            xx = fnc_new_origin[0] + x * fnc_rve[0]
                            yy = fnc_new_origin[1] + y * fnc_rve[1]
                            zz = fnc_new_origin[2] + z * fnc_rve[2]
                            periodic_origins.append([xx, yy, zz, x, y, z])

        if (fnc_fiber_shape == 'cylinder') or (fnc_fiber_shape == 'UD'):
            for p in periodic_origins:
                p_cyl = gmsh.model.occ.addCylinder(p[0]-fnc_new_length/2*fnc_new_direction_vector[0],
                                   p[1]-fnc_new_length/2*fnc_new_direction_vector[1],
                                   p[2]-fnc_new_length/2*fnc_new_direction_vector[2],
                                   fnc_new_length*fnc_new_direction_vector[0],
                                   fnc_new_length*fnc_new_direction_vector[1],
                                   fnc_new_length*fnc_new_direction_vector[2], fnc_new_diameter/2)
                b = gmsh.model.occ.intersect([(3, p_cyl)],[(3,box)],-1,True,False)
                if b[0] == []:
                    gmsh.model.occ.remove([(3, p_cyl)],True)
                else:
                    final_periodic_origins.append(p)
                    gmsh.model.occ.remove([(3, p_cyl)], True)
        elif fnc_fiber_shape == 'sphere':
            for p in periodic_origins:
                p_sph = gmsh.model.occ.addSphere(p[0], p[1], p[2], fnc_new_diameter / 2)
                b = gmsh.model.occ.intersect([(3, p_sph)], [(3, box)], -1, True, False)
                if b[0] == []:
                    gmsh.model.occ.remove([(3, p_sph)], True)
                else:
                    final_periodic_origins.append(p)
                    gmsh.model.occ.remove([(3, p_sph)], True)

        gmsh.model.occ.remove([(3,box)], True)
        gmsh.model.occ.synchronize()
        return final_periodic_origins



def check_periodicity_new(fnc_new_origin, theta, phi,fnc_new_length, fnc_new_diameter_a, fnc_rve, fnc_fiber_shape,fnc_new_diameter_b,beta):
    periodic_origins = []
    final_periodic_origins = []
    periodic_possibilities = [-1, 0, 1]
    min_distance = 0.01
    a= fnc_new_diameter_a/2
    b=fnc_new_diameter_b/2
    [x_max,y_max,z_max]=aabb(theta,phi,beta,fnc_new_length,a,b)
    # []: No periodicity
    # False: Wrong periodicity
    # True: Yes periodiciity
    periodic = True
    if fnc_fiber_shape == 'UCD' or fnc_fiber_shape == 'UED':
        if fnc_new_origin[1] > fnc_rve[1]-y_max/1.00005 or fnc_new_origin[1] < y_max/1.00005 or fnc_new_origin[2] > fnc_rve[2]-z_max/1.00005 or fnc_new_origin[2] < z_max/1.00005:
            for y in periodic_possibilities:
                for z in periodic_possibilities:
                    if y == 0 and z == 0:
                        continue
                    else:
                        xx = fnc_new_origin[0]
                        yy = fnc_new_origin[1] + y * fnc_rve[1]
                        zz = fnc_new_origin[2] + z * fnc_rve[2]
                        periodic_origins.append([xx, yy, zz, 0,y,z])
            for p in periodic_origins:
                new_origin = [p[0], p[1], p[2]]
                if new_origin[1] > -y_max / 1.00005 and new_origin[1] < fnc_rve[1] + y_max / 1.00005 and new_origin[2] < fnc_rve[
                    2] + z_max / 1.00005 and new_origin[2] > -z_max / 1.00005:
                    final_periodic_origins.append(p)

            return final_periodic_origins
        else:
            return []

    elif fnc_fiber_shape == 'cylinder' or fnc_fiber_shape == 'ellcyl':
        if fnc_new_origin[1] > fnc_rve[1]-y_max/1.00005 or fnc_new_origin[1] < y_max/1.00005 or fnc_new_origin[2] > fnc_rve[2]-z_max/1.00005 or fnc_new_origin[2] < z_max/1.00005 or fnc_new_origin[0]<x_max/1.00005 or fnc_new_origin[0]>fnc_rve[0]- x_max/1.00005:
            for x in periodic_possibilities:
                for y in periodic_possibilities:
                    for z in periodic_possibilities:
                        if x == 0 and y == 0 and z == 0:
                            continue
                        else:
                            xx = fnc_new_origin[0] + x * fnc_rve[0]
                            yy = fnc_new_origin[1] + y * fnc_rve[1]
                            zz = fnc_new_origin[2] + z * fnc_rve[2]
                            periodic_origins.append([xx, yy, zz, x, y, z])
            for p in periodic_origins:
                new_origin = [p[0], p[1], p[2]]
                if new_origin[1] > -y_max / 1.00005 and new_origin[1] < fnc_rve[1] + y_max / 1.00005 and new_origin[2] < fnc_rve[
                    2] + z_max / 1.00005 and new_origin[2] > -z_max / 1.00005 and new_origin[0] > -x_max/1.00005 and new_origin[0] < fnc_rve[0] + x_max/1.00005:
                    final_periodic_origins.append(p)

            return final_periodic_origins
        else:
            return []

    elif fnc_fiber_shape == 'sphere':
        fnc_new_diameter = fnc_new_diameter_a
        if fnc_new_origin[0] > fnc_rve[0]-fnc_new_diameter/2.0001 or fnc_new_origin[0] < fnc_new_diameter/2.0001 or fnc_new_origin[1] > fnc_rve[1]-fnc_new_diameter/2.0001 or fnc_new_origin[1] < fnc_new_diameter/2.0001 or fnc_new_origin[2] > fnc_rve[2]-fnc_new_diameter/2.0001 or fnc_new_origin[2] < fnc_new_diameter/2.0001:
            for x in periodic_possibilities:
                for y in periodic_possibilities:
                    for z in periodic_possibilities:
                        if x == 0 and y == 0 and z == 0:
                            continue
                        else:
                            xx = fnc_new_origin[0] + x * fnc_rve[0]
                            yy = fnc_new_origin[1] + y * fnc_rve[1]
                            zz = fnc_new_origin[2] + z * fnc_rve[2]
                            periodic_origins.append([xx, yy, zz, x, y, z])

            for p in periodic_origins:
                new_origin = [p[0], p[1], p[2]]
                if new_origin[0] > -fnc_new_diameter / 2.0001 and new_origin[0] < fnc_rve[0] + fnc_new_diameter / 2.0001 and new_origin[1] > -fnc_new_diameter / 2.0001 and new_origin[1] < fnc_rve[1] + fnc_new_diameter / 2.0001 and new_origin[2] < fnc_rve[
                    2] + fnc_new_diameter / 2.0001 and new_origin[2] > -fnc_new_diameter / 2.0001:
                    final_periodic_origins.append(p)

            return final_periodic_origins

        else:
            return []
    # else:
    #
    #     for x in periodic_possibilities:
    #         for y in periodic_possibilities:
    #             for z in periodic_possibilities:
    #                 if x == 0 and y == 0 and z == 0:
    #                     continue
    #                 else:
    #                     xx = fnc_new_origin[0] + x * fnc_rve[0]
    #                     yy = fnc_new_origin[1] + y * fnc_rve[1]
    #                     zz = fnc_new_origin[2] + z * fnc_rve[2]
    #                     periodic_origins.append([xx, yy, zz, x, y, z])


def check_periodicity_new_2d(fnc_new_origin, fnc_new_diameter_a, fnc_rve, fnc_new_diameter_b, beta):
    periodic_origins = []
    final_periodic_origins = []
    periodic_possibilities = [-1, 0, 1]

    a = fnc_new_diameter_a / 2
    b = fnc_new_diameter_b / 2

    # Bounding box half-extents
    x_max = np.sqrt((a ** 2 * np.cos(beta) ** 2) + (b ** 2 * np.sin(beta) ** 2))
    y_max = np.sqrt((a ** 2 * np.sin(beta) ** 2) + (b ** 2 * np.cos(beta) ** 2))

    # Check if the ellipse breaches the X or Y boundaries
    breach_x = (fnc_new_origin[0] > fnc_rve[0] - x_max / 1.00005) or (fnc_new_origin[0] < x_max / 1.00005)
    breach_y = (fnc_new_origin[1] > fnc_rve[1] - y_max / 1.00005) or (fnc_new_origin[1] < y_max / 1.00005)

    if breach_x or breach_y:
        # Generate the 8 surrounding periodic possibilities
        for x in periodic_possibilities:
            for y in periodic_possibilities:
                if x == 0 and y == 0:
                    continue
                else:
                    xx = fnc_new_origin[0] + x * fnc_rve[0]
                    yy = fnc_new_origin[1] + y * fnc_rve[1]

                    # Note: Appending [x_coord, y_coord, x_shift, y_shift]
                    # If your downstream code still expects a Z coordinate,
                    # change this to [xx, yy, 0, x, y, 0]
                    periodic_origins.append([xx, yy, x, y])

        # Filter ghosts that don't intersect the primary RVE area
        for p in periodic_origins:
            nx = p[0]
            ny = p[1]

            if (nx > -x_max / 1.00005 and nx < fnc_rve[0] + x_max / 1.00005 and
                    ny > -y_max / 1.00005 and ny < fnc_rve[1] + y_max / 1.00005):
                final_periodic_origins.append(p)

        return final_periodic_origins

    else:
        # No boundary breach
        return []

    if fnc_new_origin[0] > fnc_rve[0]-fnc_new_diameter/2.0001 or fnc_new_origin[0] < fnc_new_diameter/2.0001 or fnc_new_origin[1] > fnc_rve[1]-fnc_new_diameter/2.0001 or fnc_new_origin[1] < fnc_new_diameter/2.0001 or fnc_new_origin[2] > fnc_rve[2]-fnc_new_diameter/2.0001 or fnc_new_origin[2] < fnc_new_diameter/2.0001:
        for x in periodic_possibilities:
            for y in periodic_possibilities:
                for z in periodic_possibilities:
                    if x == 0 and y == 0 and z == 0:
                        continue
                    else:
                        xx = fnc_new_origin[0] + x * fnc_rve[0]
                        yy = fnc_new_origin[1] + y * fnc_rve[1]
                        zz = fnc_new_origin[2] + z * fnc_rve[2]
                        periodic_origins.append([xx, yy, zz, x, y, z])

        for p in periodic_origins:
            new_origin = [p[0], p[1], p[2]]
            if new_origin[0] > -fnc_new_diameter / 2.0001 and new_origin[0] < fnc_rve[0] + fnc_new_diameter / 2.0001 and new_origin[1] > -fnc_new_diameter / 2.0001 and new_origin[1] < fnc_rve[1] + fnc_new_diameter / 2.0001 and new_origin[2] < fnc_rve[
                2] + fnc_new_diameter / 2.0001 and new_origin[2] > -fnc_new_diameter / 2.0001:
                final_periodic_origins.append(p)

        return final_periodic_origins





#-------------------------------MAIN RSA Functions-----------------------------------#

# Uses gmsh boolean operations to detect collision/overlaps. (Slower than new_rsa)
def rsa(rve_info, fiber_collision_tolerance):


    rsa_attempts = 200
    rsa_attempts_per_fiber = 2000

    # Calculate the number of fibers required to achieve FVF
    rve_size = rve_info['MATRIX']['size']
    rve_volume = rve_size[0]*rve_size[1]*rve_size[2]

    for r in rve_info.keys():
        if 'COH' in r:
            continue
        elif 'UD' in r:
            volume = (rve_info[r]['dia'][0] ** 2) * np.pi * rve_size[0] / 4
        elif 'SFR' in r:
            volume = (rve_info[r]['dia'][0] ** 2) * np.pi * rve_info[r]['len'][0] / 4
        elif 'PR' in r:
            volume = ((rve_info[r]['dia'][0] / 2) ** 3) * np.pi * 4 / 3
        else:
            continue

        rve_info[r]['volume'] = volume
        rve_info[r]['numbers'] = int(rve_volume * rve_info[r]['FVC'] / volume)
        # print(rve_volume)
        # print(rve_info[r]['FVC'])
        # print(volume)
        print(f'For inclusion {r} required numbers are: ' , rve_info[r]['numbers'])
        rve_info[r]['fiber_dia_list'] = np.random.normal(rve_info[r]['dia'][0], rve_info[r]['dia'][1], rve_info[r]['numbers'])


        rve_info[r]['fiber_theta_list'] = np.random.normal(rve_info[r]['ori'][0], rve_info[r]['ori'][1],  rve_info[r]['numbers'])
        rve_info[r]['fiber_phi_list'] = np.random.normal(rve_info[r]['ori'][2], rve_info[r]['ori'][3], rve_info[r]['numbers'])
        rve_info[r]['fiber_length_list'] = np.random.normal(rve_info[r]['len'][0], rve_info[r]['len'][1], rve_info[r]['numbers'])




    # Total RSA Attempts
    RVE_achieved = False
    for r_a in range(1,rsa_attempts):

        if RVE_achieved is True:
            #print('RVE achieved')
            break

        # print('RSA Attempt #{}'.format(r_a))
        if r_a == rsa_attempts-1:
            print('ERROR. CANT MAKE RVE')
            break

        all_fiber_info = dict()
        cohesives = False
        coh_thickness = 0
        region = 10
        for r in rve_info.keys():
            fiber_info = dict()
            if 'MATRIX' in r or 'COH' in r:
                continue

            if any('COH-' + r in xx for xx in rve_info.keys()):
                cohesives = True
                coh_thickness = rve_info['COH-' + r]['thickness']

            for x in range(0, rve_info[r]['numbers']):
                fiber_info[str(x)] = [[-1, -1, -1], rve_info[r]['fiber_dia_list'][x], rve_info[r]['fiber_length_list'][x], rve_info[r]['fiber_theta_list'][x],
                                      rve_info[r]['fiber_phi_list'][x], r, [], 'no_periodicity']
            #print('Attempt #', r_a)
            # Loop through each fiber
            fail = False
            for f in range(0, rve_info[r]['numbers']):
                print('placing fiber #', f)
                if fail == True:
                    break
                for r_a_p_f in range(1, rsa_attempts_per_fiber):
                    if r_a_p_f == rsa_attempts_per_fiber-1:
                        fail = True
                        break
                    new_diameter = fiber_info[str(f)][1] + coh_thickness*2
                    if 'SFR' in r:
                        fiber_shape = 'cylinder'
                        new_direction_vector = np.array(
                            [np.sin(fiber_info[str(f)][4]) * np.cos(fiber_info[str(f)][3]), np.sin(fiber_info[str(f)][4]) *
                             np.sin(fiber_info[str(f)][3]), np.cos(fiber_info[str(f)][4])])
                        new_length = fiber_info[str(f)][2]
                        mapping_array_x = [-new_diameter / 3, rve_size[0] + new_diameter / 3]
                        mapping_array_y = [-new_diameter / 3, rve_size[1] + new_diameter / 3]
                        mapping_array_z = [-new_length / 3, rve_size[2] + new_length / 3]
                    elif 'UD' in r:
                        fiber_shape = 'UD'
                        new_direction_vector = np.array([1,0,0])
                        new_length = rve_size[0]*2
                        mapping_array_x = [rve_size[0]/2, rve_size[0]/2 ]
                        mapping_array_y = [-new_diameter / 3, rve_size[1] + new_diameter / 3]
                        mapping_array_z = [-new_diameter / 3, rve_size[2] + new_diameter / 3]


                        # mapping_array_y = [(rve_size[1]/2 - (region)/100*rve_size[1]/2 - new_diameter / 3, rve_size[1]/2 - (region-10)/100*rve_size[1]/2 - new_diameter / 3), (rve_size[1]/2 + region/100*rve_size[1]/2 + new_diameter / 3,rve_size[1]/2 + (region+10)/100*rve_size[1]/2 + new_diameter / 3)]
                        # mapping_array_z = [(rve_size[2]/2 - (region)/100*rve_size[2]/2 - new_diameter / 3, rve_size[2]/2 - (region-10)/100*rve_size[2]/2 - new_diameter / 3), (rve_size[2]/2 + region/100*rve_size[2]/2 + new_diameter / 3,rve_size[2]/2 + (region+10)/100*rve_size[2]/2 + new_diameter / 3)]
                    elif 'PR' in r:
                        fiber_shape = 'sphere'
                        new_direction_vector = np.array([1,0,0]) # Not needed
                        new_length = rve_size[0]*1.1 # Not needed
                        mapping_array_x = [-new_diameter / 3, rve_size[0] + new_diameter / 3]
                        mapping_array_y = [-new_diameter / 3, rve_size[1] + new_diameter / 3]
                        mapping_array_z = [-new_diameter / 3, rve_size[1] + new_diameter / 3]

                    # Generate random coordinates
                    mapping_array = [0,1]
                    new_origin = [np.interp(rnd.random(),mapping_array,mapping_array_x),
                                  np.interp(rnd.random(),mapping_array,mapping_array_y),
                                  np.interp(rnd.random(),mapping_array,mapping_array_z)]

                    #if check_collision(fiber_info.values(), new_origin, new_direction_vector, new_length, new_diameter) == True:
                    #    continue
                    if check_collision_gmsh_new(new_origin, new_direction_vector, new_length, new_diameter,fiber_shape,fiber_info,rve_info) == True:
                        continue
                    else:
                        p = check_periodicity_new(new_origin, new_direction_vector, new_length, new_diameter, rve_size, fiber_shape)


                        if p==False:
                            continue
                        elif p == []:
                            pass
                        else:
                            checked_periodics = 0
                            periodic_clash = False
                            for pp in p:
                                if check_collision_gmsh_new(pp[0:3], new_direction_vector, new_length, new_diameter,fiber_shape,fiber_info,rve_info) == True:
                                    periodic_clash = True
                                    break
                                else:
                                    checked_periodics += 1

                            if periodic_clash == True:
                                # clean_collision_check(checked_periodics)
                                continue

                        fiber_info[str(f)][0] = new_origin
                        if p == []:
                            break # Change
                        else:
                            fiber_info[str(f)][-1] = 'yes_periodicity'
                            for pp in p:
                                fiber_info[str(f)][5].append(pp)
                                fiber_info['p'+str(f) +','+ str(pp[3])+','+ str(pp[4])+','+ str(pp[5])] = [pp[0:3], fiber_info[str(f)][1], fiber_info[str(f)][2], fiber_info[str(f)][3], fiber_info[str(f)][4],
                                                                                            [], 'periodic_counter_part_of' + str(f)]
                            break

            if fail:
                break
            else:
                all_fiber_info[r] = fiber_info
                rve_info[r]['fiber_info'] = fiber_info
        if fail == False:
            RVE_achieved = True
    return


#-------------------------------Generate mesh-----------------------------------#
# def remove_volume_elsets(inp_in, inp_out):
#     with open(inp_in, "r", encoding="utf-8", errors="ignore") as f:
#         lines = f.readlines()
#     skipping = False
#     checking = True
#     with open(inp_out, "w") as f:
#         for l in lines:
#             if checking:
#                 if '*ELSET,ELSET=Volume' in l:
#                     skipping = True
#                 elif '*ELSET,ELSET=MATRIX' in l:
#                     skipping = False
#                     checking = False
#
#             if skipping:
#                 continue
#             else:
#                 f.write(l)


# def create_periodic_mesh(rve_info, mesh_size, file_name_for_mesh, show_mesh, file_name_for_coords):
#     rve_size = rve_info['MATRIX']['size']
#     gmsh.model.setCurrent('final')
#
#     gmsh.option.setNumber('Geometry.Tolerance', 1e-6)
#     gmsh.option.setNumber('Geometry.ToleranceBoolean', 1e-6)
#     gmsh.option.setNumber('Geometry.MatchMeshTolerance', 1e-5)
#
#     final_box = gmsh.model.occ.addBox(0, 0, 0, rve_size[0], rve_size[1], rve_size[2])
#
#     for r in rve_info.keys():
#         fiber_tags = []
#         cohesive_tags = []
#         cohesive_tags_2 = []
#         if 'MATRIX' in r or 'COH' in r:
#             continue
#
#         fiber_info = rve_info[r]['fiber_info']
#         cohesives = False
#         coh_thickness = 0
#         if any('COH-' + r in xx for xx in rve_info.keys()):
#             cohesives = True
#             coh_thickness = rve_info['COH-' + r]['thickness']
#         for a in fiber_info.values():
#             if 'SFR' in r:
#                 direction = [np.sin(a[4]) * np.cos(a[3]), np.sin(a[4]) * np.sin(a[3]), np.cos(a[4])]
#                 if a[1][0] == a[1][1]:
#
#                     final_fiber = gmsh.model.occ.addCylinder(a[0][0] - a[2] / 2 * direction[0],
#                                                              a[0][1] - a[2] / 2 * direction[1],
#                                                              a[0][2] - a[2] / 2 * direction[2],
#                                                              a[2] * direction[0],
#                                                              a[2] * direction[1],
#                                                              a[2] * direction[2], a[1][0] / 2)
#                 else:
#
#                     r1 = a[1][0] / 2
#                     r2 = a[1][1] / 2
#                     beta = a[1][2]
#                     theta = a[3]
#                     phi = a[4]
#
#                     if r2 > r1:
#                         temp = r1
#                         r1 = r2
#                         r2 = temp
#                         beta = beta + np.pi / 2
#
#                     vx = -np.cos(beta) * np.cos(theta) * np.cos(phi) - np.sin(beta) * np.sin(theta)
#                     vy = np.sin(beta) * np.cos(theta) - np.cos(beta) * np.sin(theta) * np.cos(phi)
#                     vz = np.cos(beta) * np.sin(phi)
#                     major_axis = [vx, vy, vz]
#
#                     cx = a[0][0] - a[2] / 2 * direction[0]
#                     cy = a[0][1] - a[2] / 2 * direction[1]
#                     cz = a[0][2] - a[2] / 2 * direction[2]
#
#                     ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction, xAxis=major_axis)
#
#                     loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
#                     surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])
#
#                     extrude_len = a[2]
#                     out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
#                                                           extrude_len * direction[0],
#                                                           extrude_len * direction[1],
#                                                           extrude_len * direction[2])
#
#                     final_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]
#
#             elif 'UD' in r:
#                 if a[1][0] == a[1][1]:
#                     direction = [1, 0, 0]
#                     if cohesives:
#                         final_cohesive = gmsh.model.occ.addCylinder(a[0][0] - rve_size[0] * direction[0],
#                                                                     a[0][1] - rve_size[0] * direction[1],
#                                                                     a[0][2] - rve_size[0] * direction[2],
#                                                                     2 * rve_size[0] * direction[0],
#                                                                     2 * rve_size[0] * direction[1],
#                                                                     2 * rve_size[0] * direction[2], a[1][0] / 2)
#
#                     final_fiber = gmsh.model.occ.addCylinder(a[0][0] - rve_size[0] * direction[0],
#                                                              a[0][1] - rve_size[0] * direction[1],
#                                                              a[0][2] - rve_size[0] * direction[2],
#                                                              2 * rve_size[0] * direction[0],
#                                                              2 * rve_size[0] * direction[1],
#                                                              2 * rve_size[0] * direction[2],
#                                                              -coh_thickness + a[1][0] / 2)
#                 else:
#                     direction = [1, 0, 0]
#
#                     if cohesives:
#                         r1 = a[1][0] / 2
#                         r2 = a[1][1] / 2
#                         beta = a[1][2]
#                         if r2 > r1:
#                             temp = r1
#                             r1 = r2
#                             r2 = temp
#                             beta = beta + np.pi / 2
#                         major_axis = [0, np.sin(beta), np.cos(beta)]
#
#                         cx = a[0][0] - rve_size[0] * direction[0]
#                         cy = a[0][1] - rve_size[0] * direction[1]
#                         cz = a[0][2] - rve_size[0] * direction[2]
#                         ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction,
#                                                                 xAxis=major_axis)
#                         loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
#                         surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])
#
#                         extrude_len = 2 * rve_size[0]
#                         out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
#                                                               extrude_len * direction[0],
#                                                               extrude_len * direction[1],
#                                                               extrude_len * direction[2])
#
#                         final_cohesive = [tag for (dim, tag) in out_dim_tags if dim == 3][0]
#
#                     r1 = -coh_thickness + a[1][0] / 2
#                     r2 = -coh_thickness + a[1][1] / 2
#                     beta = a[1][2]
#                     if r2 > r1:
#                         temp = r1
#                         r1 = r2
#                         r2 = temp
#                         beta = beta + np.pi / 2
#                     major_axis = [0, np.sin(beta), np.cos(beta)]
#
#                     cx = a[0][0] - rve_size[0] * direction[0]
#                     cy = a[0][1] - rve_size[0] * direction[1]
#                     cz = a[0][2] - rve_size[0] * direction[2]
#                     ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction, xAxis=major_axis)
#                     loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
#                     surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])
#
#                     extrude_len = 2 * rve_size[0]
#                     out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
#                                                           extrude_len * direction[0],
#                                                           extrude_len * direction[1],
#                                                           extrude_len * direction[2])
#
#                     final_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]
#
#
#             elif 'PR' in r:
#                 final_fiber = gmsh.model.occ.addSphere(a[0][0], a[0][1], a[0][2], a[1][0] / 2)
#
#             #     fiber_tags.append(final_fiber) ### made this just for checking..... changethis just for debugging
#             #     gmsh.model.occ.synchronize()
#
#             # collision_found = False
#             # for i in range(len(fiber_tags)):
#             #     if collision_found:
#             #         break
#             #     for j in range(i + 1, len(fiber_tags)):
#             #         out, _ = gmsh.model.occ.intersect(
#             #             [(3, fiber_tags[i])], [(3, fiber_tags[j])],
#             #             removeObject=False, removeTool=False
#             #         )
#             #         if out:
#             #             collision_found = True
#             #             gmsh.model.occ.remove(out, recursive=True)
#             #             break
#
#             # print('found' if collision_found else 'nocollision')  ### till here only for debugging... changethis
#
#             if cohesives:
#                 dsa = gmsh.model.occ.intersect([(3, final_cohesive)], [(3, final_box)], -1, True, False)
#
#             asd = gmsh.model.occ.intersect([(3, final_fiber)], [(3, final_box)], -1, True, False)
#             if not asd or len(asd[0]) == 0:
#                 continue
#             fiber_tags.append(asd[0])
#
#             # print(dsa[0])
#             # print(asd[0])
#             if cohesives:
#                 gmsh.model.occ.cut([(3, 1)], dsa[0], -1, True, False)
#                 gmsh.model.occ.cut(dsa[0], asd[0], -1, True, False)
#                 cohesive_tags_2.extend([t for (d, t) in dsa[0] if d == 3])
#                 cohesive_tags.append(dsa[0])
#
#             else:
#                 gmsh.model.occ.cut([(3, 1)], asd[0], -1, True, False)
#
#         rve_info[r]['fiber_tags'] = fiber_tags
#         if cohesives:
#             rve_info['COH-' + r]['fiber_tags'] = cohesive_tags
#
#     # gmsh.model.occ.healShapes()
#     gmsh.model.occ.synchronize()
#     gmsh.model.occ.removeAllDuplicates()
#     gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
#     gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
#
#     # apply_periodic(rve_size[0], rve_size[1], rve_size[2])
#     tol = 0.0001
#     z0_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, rve_size[0] + tol, rve_size[1] + tol, tol,
#                                                       2)
#     z1_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, rve_size[2] - tol, rve_size[0] + tol,
#                                                       rve_size[1] + tol, rve_size[2] + tol, 2)
#
#     x0_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, tol, rve_size[1] + tol, rve_size[2] + tol,
#                                                       2)
#     x1_face = gmsh.model.occ.getEntitiesInBoundingBox(rve_size[0] - tol, -tol, -tol, rve_size[0] + tol,
#                                                       rve_size[1] + tol, rve_size[2] + tol, 2)
#
#     y0_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, rve_size[0] + tol, tol, rve_size[2] + tol,
#                                                       2)
#     y1_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, rve_size[1] - tol, -tol, rve_size[0] + tol,
#                                                       rve_size[1] + tol, rve_size[2] + tol, 2)
#
#     gmsh.model.occ.synchronize()
#
#     # Set cohesives to be transfinite
#     # pf = 0
#     # pc = 0
#     # cf = 0
#     # cc = 0
#     # both_surfs = [x0_face,x1_face]
#     #
#     # for surfs in both_surfs:
#     #     for surf in surfs:
#     #         gmsh.model.occ.synchronize()
#     #         curves = gmsh.model.occ.getCurveLoops(surf[1])
#     #
#     #         if len(curves[0]) == 1:
#     #             if len(curves[1][0]) == 1:
#     #                 pf += 1
#     #                 # print('perfect fiber')
#     #             if len(curves[1][0]) == 2 or len(curves[1][0]) == 3:
#     #                 cf += 1
#     #                 # print('cutted fiber')
#     #             if len(curves[1][0]) == 4 or len(curves[1][0]) == 6:
#     #                 cc += 1
#     #                 # print('cutted cohesive')
#     #
#     #
#     #         elif len(curves[0]) == 2:
#     #             if len(curves[1][0]) == 1 and len(curves[1][1]) == 1:
#     #                 pc += 1
#
#     # print(surf[1])
#     # print(curves)
#
#     gmsh.model.occ.synchronize()
#     tol = 0.01
#     # apply_periodic(rve_size[0], rve_size[1], rve_size[2])
#     found_periodic = 0
#     target_periodic = int(len(x0_face)) + int(len(y0_face)) + int(len(z0_face))
#     for facex0 in x0_face:
#         for facex1 in x1_face:
#             facex0_center = gmsh.model.occ.getCenterOfMass(2, facex0[1])
#             facex1_center = gmsh.model.occ.getCenterOfMass(2, facex1[1])
#             gmsh.model.occ.synchronize()
#             if abs((facex0_center[1]) - (facex1_center[1])) < tol and abs(
#                     (facex0_center[2]) - (facex1_center[2])) < tol:
#                 gmsh.model.mesh.setPeriodic(2, [facex1[1]], [facex0[1]],
#                                             [1, 0, 0, rve_size[0], 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
#                 x1_face.remove(facex1)
#                 found_periodic += 1
#                 break
#
#     for facey0 in y0_face:
#         for facey1 in y1_face:
#             facey0_center = gmsh.model.occ.getCenterOfMass(2, facey0[1])
#             facey1_center = gmsh.model.occ.getCenterOfMass(2, facey1[1])
#             gmsh.model.occ.synchronize()
#             if abs((facey0_center[0]) - (facey1_center[0])) < tol and abs(
#                     (facey0_center[2]) - (facey1_center[2])) < tol:
#                 gmsh.model.mesh.setPeriodic(2, [facey1[1]], [facey0[1]],
#                                             [1, 0, 0, 0, 0, 1, 0, rve_size[1], 0, 0, 1, 0, 0, 0, 0, 1])
#                 y1_face.remove(facey1)
#                 found_periodic += 1
#                 break
#
#     for facez0 in z0_face:
#         for facez1 in z1_face:
#             facez0_center = gmsh.model.occ.getCenterOfMass(2, facez0[1])
#             facez1_center = gmsh.model.occ.getCenterOfMass(2, facez1[1])
#             gmsh.model.occ.synchronize()
#             if abs((facez0_center[1]) - (facez1_center[1])) < tol and abs(
#                     (facez0_center[0]) - (facez1_center[0])) < tol:
#                 gmsh.model.mesh.setPeriodic(2, [facez1[1]], [facez0[1]],
#                                             [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, rve_size[2], 0, 0, 0, 1])
#                 z1_face.remove(facez1)
#                 found_periodic += 1
#                 break
#
#     if found_periodic != target_periodic:
#         raise RuntimeError('Could not find periodic mesh')
#
#     gmsh.model.addPhysicalGroup(3, [final_box], name="MATRIX")
#     for r in rve_info.keys():
#         if 'MATRIX' in r:
#             continue
#         xxx = 0
#         for aaa in rve_info[r]['fiber_tags']:
#             gmsh.model.addPhysicalGroup(3, [aaa[0][1]], name=r + "_" + str(xxx))
#             xxx += 1
#
#     #################################################################################################
#     gmsh.model.occ.removeAllDuplicates()
#     gmsh.model.occ.synchronize()
#     gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size / 5)  # changed
#     gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
#
#     gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 7)
#     # gmsh.option.setNumber("Mesh.MinimumElementsPerTwoPi", 7) #added
#
#     gmsh.model.mesh.generate(3)
#     gmsh.option.setNumber("Mesh.SaveGroupsOfElements", 1)  # Physical groups -> *ELSET
#     gmsh.option.setNumber("Mesh.SaveAll", 0)
#
#     if show_mesh:
#         gmsh.fltk.run()
#     # gmsh.finalize()
#     gmsh.write(str(file_name_for_mesh))
#     # remove_volume_elsets(str(file_name_for_mesh), str(file_name_for_mesh))
#     # write_coh_coords(file_name_for_coords, rve_info)
#
#     with open(str(file_name_for_mesh), 'r') as f:
#         lines = f.readlines()
#
#     lines = lines[2:]
#     with open(str(file_name_for_mesh), 'w') as f:
#         f.write('*PART, Name=RVE\n')
#         for l in lines:
#             f.write(l)
#         f.write('*END PART\n')


# create periodic mesh function for 2d and 3d case
def create_periodic_mesh(rve_info, mesh_size, file_name_for_mesh, show_mesh, file_name_for_coords):
    rve_size = rve_info['MATRIX']['size']
    gmsh.model.setCurrent('final')

    gmsh.option.setNumber('Geometry.Tolerance', 1e-6)
    gmsh.option.setNumber('Geometry.ToleranceBoolean', 1e-6)
    gmsh.option.setNumber('Geometry.MatchMeshTolerance', 1e-5)

    # ---------------------------------------------------------
    # 2D MESH GENERATION (Triggered if Z dimension is 0)
    # ---------------------------------------------------------
    if rve_size[2] == 0:
        final_box = gmsh.model.occ.addRectangle(0, 0, 0, rve_size[0], rve_size[1])

        for r in rve_info.keys():
            fiber_tags = []
            if 'MATRIX' in r or 'COH' in r:
                continue

            fiber_info = rve_info[r]['fiber_info']
            for a in fiber_info.values():
                origin = a[0]
                dia_a, dia_b, beta = a[1][0], a[1][1], a[1][2]

                r1 = dia_a / 2
                r2 = dia_b / 2

                if r2 > r1:
                    temp = r1
                    r1 = r2
                    r2 = temp
                    beta = beta + np.pi / 2

                xAxis = [np.cos(beta), np.sin(beta), 0]
                zAxis = [0, 0, 1]

                ellipse_tag = gmsh.model.occ.addEllipse(origin[0], origin[1], 0, r1, r2, -1, zAxis=zAxis, xAxis=xAxis)
                loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
                final_fiber = gmsh.model.occ.addPlaneSurface([loop_tag])

                asd = gmsh.model.occ.intersect([(2, final_fiber)], [(2, final_box)], -1, True, False)
                if not asd or len(asd[0]) == 0:
                    continue
                fiber_tags.append(asd[0])

                gmsh.model.occ.cut([(2, final_box)], asd[0], -1, True, False)

            rve_info[r]['fiber_tags'] = fiber_tags


        gmsh.model.occ.synchronize()
        gmsh.model.occ.removeAllDuplicates()

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size / 1)  #divided by 5 previously
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
        # gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 7) #uncommented previously

        tol = 0.0001
        y0_edge = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, rve_size[0] + tol, tol, tol, 1)
        y1_edge = gmsh.model.occ.getEntitiesInBoundingBox(-tol, rve_size[1] - tol, -tol, rve_size[0] + tol,
                                                          rve_size[1] + tol, tol, 1)
        x0_edge = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, tol, rve_size[1] + tol, tol, 1)
        x1_edge = gmsh.model.occ.getEntitiesInBoundingBox(rve_size[0] - tol, -tol, -tol, rve_size[0] + tol,
                                                          rve_size[1] + tol, tol, 1)

        gmsh.model.occ.synchronize()

        found_periodic = 0
        target_periodic = int(len(x0_edge)) + int(len(y0_edge))

        for facex0 in x0_edge:
            for facex1 in x1_edge:
                facex0_center = gmsh.model.occ.getCenterOfMass(1, facex0[1])
                facex1_center = gmsh.model.occ.getCenterOfMass(1, facex1[1])
                gmsh.model.occ.synchronize()
                if abs(facex0_center[1] - facex1_center[1]) < tol:
                    gmsh.model.mesh.setPeriodic(1, [facex1[1]], [facex0[1]],
                                                [1, 0, 0, rve_size[0], 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
                    x1_edge.remove(facex1)
                    found_periodic += 1
                    break

        for facey0 in y0_edge:
            for facey1 in y1_edge:
                facey0_center = gmsh.model.occ.getCenterOfMass(1, facey0[1])
                facey1_center = gmsh.model.occ.getCenterOfMass(1, facey1[1])
                gmsh.model.occ.synchronize()
                if abs(facey0_center[0] - facey1_center[0]) < tol:
                    gmsh.model.mesh.setPeriodic(1, [facey1[1]], [facey0[1]],
                                                [1, 0, 0, 0, 0, 1, 0, rve_size[1], 0, 0, 1, 0, 0, 0, 0, 1])
                    y1_edge.remove(facey1)
                    found_periodic += 1
                    break

        if found_periodic != target_periodic:
            raise RuntimeError('Could not find periodic mesh')

        gmsh.model.addPhysicalGroup(2, [final_box], name="MATRIX")
        for r in rve_info.keys():
            if 'MATRIX' in r:
                continue
            xxx = 0
            for aaa in rve_info[r]['fiber_tags']:
                gmsh.model.addPhysicalGroup(2, [aaa[0][1]], name=r + "_" + str(xxx))
                xxx += 1

        gmsh.model.occ.removeAllDuplicates()
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(2)

    # ---------------------------------------------------------
    # 3D MESH GENERATION (Triggered if Z dimension is > 0)
    # ---------------------------------------------------------
    else:
        final_box = gmsh.model.occ.addBox(0, 0, 0, rve_size[0], rve_size[1], rve_size[2])

        for r in rve_info.keys():
            fiber_tags = []
            cohesive_tags = []
            cohesive_tags_2 = []
            if 'MATRIX' in r or 'COH' in r:
                continue

            fiber_info = rve_info[r]['fiber_info']
            cohesives = False
            coh_thickness = 0
            if any('COH-' + r in xx for xx in rve_info.keys()):
                cohesives = True
                coh_thickness = rve_info['COH-' + r]['thickness']
            for a in fiber_info.values():
                if 'SFR' in r:
                    direction = [np.sin(a[4]) * np.cos(a[3]), np.sin(a[4]) * np.sin(a[3]), np.cos(a[4])]
                    if a[1][0] == a[1][1]:
                        final_fiber = gmsh.model.occ.addCylinder(a[0][0] - a[2] / 2 * direction[0],
                                                                 a[0][1] - a[2] / 2 * direction[1],
                                                                 a[0][2] - a[2] / 2 * direction[2],
                                                                 a[2] * direction[0],
                                                                 a[2] * direction[1],
                                                                 a[2] * direction[2], a[1][0] / 2)
                    else:
                        r1 = a[1][0] / 2
                        r2 = a[1][1] / 2
                        beta = a[1][2]
                        theta = a[3]
                        phi = a[4]

                        if r2 > r1:
                            temp = r1
                            r1 = r2
                            r2 = temp
                            beta = beta + np.pi / 2

                        vx = -np.cos(beta) * np.cos(theta) * np.cos(phi) - np.sin(beta) * np.sin(theta)
                        vy = np.sin(beta) * np.cos(theta) - np.cos(beta) * np.sin(theta) * np.cos(phi)
                        vz = np.cos(beta) * np.sin(phi)
                        major_axis = [vx, vy, vz]

                        cx = a[0][0] - a[2] / 2 * direction[0]
                        cy = a[0][1] - a[2] / 2 * direction[1]
                        cz = a[0][2] - a[2] / 2 * direction[2]

                        ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction,
                                                                xAxis=major_axis)
                        loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
                        surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

                        extrude_len = a[2]
                        out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                                              extrude_len * direction[0],
                                                              extrude_len * direction[1],
                                                              extrude_len * direction[2])

                        final_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

                elif 'UD' in r:
                    if a[1][0] == a[1][1]:
                        direction = [1, 0, 0]
                        if cohesives:
                            final_cohesive = gmsh.model.occ.addCylinder(a[0][0] - rve_size[0] * direction[0],
                                                                        a[0][1] - rve_size[0] * direction[1],
                                                                        a[0][2] - rve_size[0] * direction[2],
                                                                        2 * rve_size[0] * direction[0],
                                                                        2 * rve_size[0] * direction[1],
                                                                        2 * rve_size[0] * direction[2], a[1][0] / 2)

                        final_fiber = gmsh.model.occ.addCylinder(a[0][0] - rve_size[0] * direction[0],
                                                                 a[0][1] - rve_size[0] * direction[1],
                                                                 a[0][2] - rve_size[0] * direction[2],
                                                                 2 * rve_size[0] * direction[0],
                                                                 2 * rve_size[0] * direction[1],
                                                                 2 * rve_size[0] * direction[2],
                                                                 -coh_thickness + a[1][0] / 2)
                    else:
                        direction = [1, 0, 0]

                        if cohesives:
                            r1 = a[1][0] / 2
                            r2 = a[1][1] / 2
                            beta = a[1][2]
                            if r2 > r1:
                                temp = r1
                                r1 = r2
                                r2 = temp
                                beta = beta + np.pi / 2
                            major_axis = [0, np.sin(beta), np.cos(beta)]

                            cx = a[0][0] - rve_size[0] * direction[0]
                            cy = a[0][1] - rve_size[0] * direction[1]
                            cz = a[0][2] - rve_size[0] * direction[2]
                            ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction,
                                                                    xAxis=major_axis)
                            loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
                            surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

                            extrude_len = 2 * rve_size[0]
                            out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                                                  extrude_len * direction[0],
                                                                  extrude_len * direction[1],
                                                                  extrude_len * direction[2])

                            final_cohesive = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

                        r1 = -coh_thickness + a[1][0] / 2
                        r2 = -coh_thickness + a[1][1] / 2
                        beta = a[1][2]
                        if r2 > r1:
                            temp = r1
                            r1 = r2
                            r2 = temp
                            beta = beta + np.pi / 2
                        major_axis = [0, np.sin(beta), np.cos(beta)]

                        cx = a[0][0] - rve_size[0] * direction[0]
                        cy = a[0][1] - rve_size[0] * direction[1]
                        cz = a[0][2] - rve_size[0] * direction[2]
                        ellipse_tag = gmsh.model.occ.addEllipse(cx, cy, cz, r1, r2, -1, zAxis=direction,
                                                                xAxis=major_axis)
                        loop_tag = gmsh.model.occ.addCurveLoop([ellipse_tag])
                        surface_tag = gmsh.model.occ.addPlaneSurface([loop_tag])

                        extrude_len = 2 * rve_size[0]
                        out_dim_tags = gmsh.model.occ.extrude([(2, surface_tag)],
                                                              extrude_len * direction[0],
                                                              extrude_len * direction[1],
                                                              extrude_len * direction[2])

                        final_fiber = [tag for (dim, tag) in out_dim_tags if dim == 3][0]

                elif 'PR' in r:
                    final_fiber = gmsh.model.occ.addSphere(a[0][0], a[0][1], a[0][2], a[1][0] / 2)

                if cohesives:
                    dsa = gmsh.model.occ.intersect([(3, final_cohesive)], [(3, final_box)], -1, True, False)

                asd = gmsh.model.occ.intersect([(3, final_fiber)], [(3, final_box)], -1, True, False)
                if not asd or len(asd[0]) == 0:
                    continue
                fiber_tags.append(asd[0])

                if cohesives:
                    gmsh.model.occ.cut([(3, 1)], dsa[0], -1, True, False)
                    gmsh.model.occ.cut(dsa[0], asd[0], -1, True, False)
                    cohesive_tags_2.extend([t for (d, t) in dsa[0] if d == 3])
                    cohesive_tags.append(dsa[0])

                else:
                    gmsh.model.occ.cut([(3, 1)], asd[0], -1, True, False)

            rve_info[r]['fiber_tags'] = fiber_tags
            if cohesives:
                rve_info['COH-' + r]['fiber_tags'] = cohesive_tags

        gmsh.model.occ.synchronize()
        gmsh.model.occ.removeAllDuplicates()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size / 1)  #it was divided by 5 previously
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
        # gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 7) #uncommented previously

        tol = 0.0001
        z0_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, rve_size[0] + tol, rve_size[1] + tol, tol,
                                                          2)
        z1_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, rve_size[2] - tol, rve_size[0] + tol,
                                                          rve_size[1] + tol, rve_size[2] + tol, 2)
        x0_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, tol, rve_size[1] + tol, rve_size[2] + tol,
                                                          2)
        x1_face = gmsh.model.occ.getEntitiesInBoundingBox(rve_size[0] - tol, -tol, -tol, rve_size[0] + tol,
                                                          rve_size[1] + tol, rve_size[2] + tol, 2)
        y0_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, -tol, -tol, rve_size[0] + tol, tol, rve_size[2] + tol,
                                                          2)
        y1_face = gmsh.model.occ.getEntitiesInBoundingBox(-tol, rve_size[1] - tol, -tol, rve_size[0] + tol,
                                                          rve_size[1] + tol, rve_size[2] + tol, 2)

        gmsh.model.occ.synchronize()

        found_periodic = 0
        target_periodic = int(len(x0_face)) + int(len(y0_face)) + int(len(z0_face))
        for facex0 in x0_face:
            for facex1 in x1_face:
                facex0_center = gmsh.model.occ.getCenterOfMass(2, facex0[1])
                facex1_center = gmsh.model.occ.getCenterOfMass(2, facex1[1])
                gmsh.model.occ.synchronize()
                if abs((facex0_center[1]) - (facex1_center[1])) < tol and abs(
                        (facex0_center[2]) - (facex1_center[2])) < tol:
                    gmsh.model.mesh.setPeriodic(2, [facex1[1]], [facex0[1]],
                                                [1, 0, 0, rve_size[0], 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
                    x1_face.remove(facex1)
                    found_periodic += 1
                    break

        for facey0 in y0_face:
            for facey1 in y1_face:
                facey0_center = gmsh.model.occ.getCenterOfMass(2, facey0[1])
                facey1_center = gmsh.model.occ.getCenterOfMass(2, facey1[1])
                gmsh.model.occ.synchronize()
                if abs((facey0_center[0]) - (facey1_center[0])) < tol and abs(
                        (facey0_center[2]) - (facey1_center[2])) < tol:
                    gmsh.model.mesh.setPeriodic(2, [facey1[1]], [facey0[1]],
                                                [1, 0, 0, 0, 0, 1, 0, rve_size[1], 0, 0, 1, 0, 0, 0, 0, 1])
                    y1_face.remove(facey1)
                    found_periodic += 1
                    break

        for facez0 in z0_face:
            for facez1 in z1_face:
                facez0_center = gmsh.model.occ.getCenterOfMass(2, facez0[1])
                facez1_center = gmsh.model.occ.getCenterOfMass(2, facez1[1])
                gmsh.model.occ.synchronize()
                if abs((facez0_center[1]) - (facez1_center[1])) < tol and abs(
                        (facez0_center[0]) - (facez1_center[0])) < tol:
                    gmsh.model.mesh.setPeriodic(2, [facez1[1]], [facez0[1]],
                                                [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, rve_size[2], 0, 0, 0, 1])
                    z1_face.remove(facez1)
                    found_periodic += 1
                    break

        if found_periodic != target_periodic:
            raise RuntimeError('Could not find periodic mesh')

        gmsh.model.addPhysicalGroup(3, [final_box], name="MATRIX")
        for r in rve_info.keys():
            if 'MATRIX' in r:
                continue
            xxx = 0
            for aaa in rve_info[r]['fiber_tags']:
                gmsh.model.addPhysicalGroup(3, [aaa[0][1]], name=r + "_" + str(xxx))
                xxx += 1

        gmsh.model.occ.removeAllDuplicates()
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.generate(3)

    # ---------------------------------------------------------
    # COMMON FILE WRITING FOR BOTH 2D AND 3D
    # ---------------------------------------------------------
    gmsh.option.setNumber("Mesh.SaveGroupsOfElements", 1)
    gmsh.option.setNumber("Mesh.SaveAll", 0)

    if show_mesh:
        gmsh.fltk.run()

    gmsh.write(str(file_name_for_mesh))

    with open(str(file_name_for_mesh), 'r') as f:
        lines = f.readlines()

    lines = lines[2:]
    with open(str(file_name_for_mesh), 'w') as f:
        f.write('*PART, Name=RVE\n')
        for l in lines:
            f.write(l)
        f.write('*END PART\n')


#-------------------------------Write FEAP Files-----------------------------------#
def write_coh_coords(file_name_for_coords, rve_info):

    with open(file_name_for_coords, 'w') as f:
        for r in rve_info.keys():
            if 'COH-UD' in r:
                k = r.split('-')[-1]
                for a,b in zip(rve_info[k]['fiber_info'].keys(), rve_info[k]['fiber_info'].values()):
                    f.write(f'{a} {b[0][1]} {b[0][2]}\n')


def convert_to_feap(in_file, out_file, material_identifiers):
    with open(in_file, "r") as infile:
        lines = infile.readlines()[:-1]
    elements = dict()
    for m in material_identifiers:
        print(m)
        elements[m[1]] = []

    reading = 'none'
    change=False
    for l in lines:
        for m in material_identifiers:
            if l.strip() == '*ELSET,ELSET=' + m[0] or l.strip().startswith('*ELSET,ELSET=' + m[0] + '_'):
                reading = m[1]
                change=True
        if change:
            change = False
            continue
        if reading != 'none':
            elmts = l.split(',')
            elmts = elmts[:-1]
            elmts = [int(x) for x in elmts]
            elements[reading] = elements[reading] + elmts


    with open(out_file, "w") as outfile:
        reading_nodes = False
        reading_elements = False
        for line in lines:

            # Example condition — customize as needed
            if "*NODE" in line:
                outfile.write('COORdinates\n')
                reading_nodes = True
                continue
            elif '******* E L E M E N T S *************' in line:
                #outfile.write('\n')
                reading_nodes = False
                reading_elements = True
                skip1 = True
                continue

            elif '*ELSET' in line:
                break

            if reading_nodes == True:
                x = line.split(',')
                outfile.write(x[0] + ' 0 ' + str(round(float(x[1]),20)) + ' '+ str(round(float(x[2]),20)) + ' ' + str(round(float(x[3]),20))+ '\n')

            if reading_elements == True:
                if '*ELEMENT' in line:
                    outfile.write('\nELEMents\n')
                    continue
                else:
                    x = line.split(',')
                    for phase, material_id in material_identifiers:
                        if int(x[0]) in elements[material_id]:
                            break
                    else:
                        raise ValueError(f"Element {x[0]} has no validation material")
                    if len(x) not in (5, 9):
                        raise ValueError(f"Element {x[0]} must be a TET4 or HEX8")
                    outfile.write(' '.join([x[0], '0', material_id, *(node.strip() for node in x[1:])]) + '\n')



def write_feap_input(mesh_file,new_folder,imn_validation_folder,rve_size,strain,steps,test_mesh_size,IMN_material,stage,r,g_id, IMN):
    files = ['DNS', 'IMN']
    new_folder.mkdir(exist_ok=True)
    for f in files:
        for x in range(1,7):
            nn = f'I_val_{f}_stage_{stage}_' + str(x)
            input_file = new_folder / nn
            with open(input_file, "w") as infile:
                infile.write('FEAP * * 4-Element Patch Test\n8,1,1,3,3,8\n \n')
                infile.write(f'PARA\nx={rve_size[0]}\ny={rve_size[1]}\nz={rve_size[2]}\na={test_mesh_size[0]}\nb={test_mesh_size[1]}\nc={test_mesh_size[2]}\n\n')


                material_num = 1
                first = True
                for m in IMN_material.values():
                    if f=='DNS':
                        infile.write(f'Material,{material_num}'  + '\n')
                        infile.write('Solid\n')
                        if m[0] == 1:
                            infile.write(f'Elas isot {m[1]} {m[2]}\n\n')
                        elif m[0] == 2:
                            infile.write(f'ucon plss {m[1]} {m[2]} {m[3]} {m[4]} {m[5]} {m[6]}\n\n')
                            # infile.write(f'Elas isot {m[1]} {m[2]}\n')
                            # infile.write(f'Plas mises {m[3]} {m[4]} {m[5]}\n')
                            # infile.write(f'plas hard {m[6]}\n\n')
                        elif m[0] == 3:
                            infile.write(f'Elas neoh {m[1]} {m[2]} {m[3]}\n\n')
                        elif m[0] == 5:
                            infile.write(f'Elas isot {m[1]} {0.33}\n')
                        material_num += 1

                    else:
                        if first:
                            if 'IMN' in IMN:
                                infile.write(f'Mate,1\nSolid\nucon imn1 {int(str(imn_validation_folder)[-4:])} {len(list(IMN_material.values()))}\n')
                            else:
                                infile.write(f'Mate,1\nSoli\nucon dmn1 {int(str(imn_validation_folder)[-4:])} {len(list(IMN_material.values()))}\n')
                            # if m[0] == 3:
                            #     infile.write('FINITE\n')
                            first = False
                        if m[0] == 1:
                            infile.write(f'Elas isot {material_num} {m[1]} {m[2]}\n')
                        elif m[0] == 2:
                            infile.write(f'Elas isot {material_num} {m[1]} {m[2]}\n')
                            infile.write(f'Plas mises {material_num} {m[3]} {m[4]} {m[5]}\n')
                            infile.write(f'plas hard {material_num} {m[6]}\n')
                        elif m[0] == 3:
                            infile.write(f'Elas neoh {material_num} {m[1]} {m[2]} {m[3]}\n')
                        elif m[0] == 5:
                            infile.write(f'Elas cohe {material_num} {m[1]} {m[2]}\n')
                        material_num += 1

                infile.write('\n')

                if f == 'DNS':
                    with open(mesh_file, "r") as meshfile:
                        mesh_lines = meshfile.read()
                        infile.write(mesh_lines)
                        infile.write("\n")
                else:
                    infile.write('SNOD\n1 0 0 0\n2 x 0 0\n3 x y 0\n4 0 y 0\n5 0 0 z\n6 x 0 z\n7 x y z\n8 0 y z\n\n')
                    infile.write('Blen\nSoli,a,b,c\nBric,8\nMATE,1\n1 2 3 4 5 6 7 8\n\n')


                # if x == 1:
                #     infile.write(f'Eboun\n1 {rve_size[0]} 1 0 0\n1 0 1 0 0\n\nEdisp\n1 {rve_size[0]} {strain * rve_size[0]} 0 0\n\nEND\n\n')
                # elif x == 2:
                #     infile.write(f'Eboun\n2 {rve_size[1]} 0 1 0\n2 0 0 1 0\n\nEdisp\n2 {rve_size[1]} 0 {strain * rve_size[1]} 0\n\nEND\n\n')
                # elif x == 3:
                #     infile.write(f'Eboun\n3 {rve_size[2]} 0 0 1\n3 0 0 0 1\n\nEdisp\n3 {rve_size[2]} 0 0 {strain * rve_size[2]}\n\nEND\n\n')
                # elif x == 4:
                #     infile.write(f'Eboun\n1 {rve_size[0]} 0 1 1\n1 0 1 1 1\n\nEdisp\n1 {rve_size[0]} 0 {strain * rve_size[0]} 0\n\nEND\n\n')
                # elif x == 5:
                #     infile.write(f'Eboun\n2 {rve_size[1]} 1 0 1\n2 0 1 1 1\n\nEdisp\n2 {rve_size[1]} 0 0 {2* strain * rve_size[1]}\n\nEND\n\n')
                # elif x == 6:
                #     infile.write(f'Eboun\n1 {rve_size[0]} 0 1 1\n1 0 1 1 1\n\nEdisp\n1 {rve_size[0]} 0 0 {strain * rve_size[0]}\n\nEND\n\n') # Check


                # HILL BC
                if x == 1:
                    infile.write(f'Eboun\n1 {rve_size[0]} 1 0 0\n1 0 1 0 0\n2 {rve_size[1]} 0 1 0\n2 0 0 1 0\n3 {rve_size[2]} 0 0 1\n3 0 0 0 1\n\nPeriodic Hill\nMech\n{strain} 0 0\n0 0 0\n0 0 0\n\nEND\n\n')
                elif x == 2:
                    infile.write(f'Eboun\n1 {rve_size[0]} 1 0 0\n1 0 1 0 0\n2 {rve_size[1]} 0 1 0\n2 0 0 1 0\n3 {rve_size[2]} 0 0 1\n3 0 0 0 1\n\nPeriodic Hill\nMech\n0 0 0\n0 {strain} 0\n0 0 0\n\nEND\n\n')
                elif x == 3:
                    infile.write(f'Eboun\n1 {rve_size[0]} 1 0 0\n1 0 1 0 0\n2 {rve_size[1]} 0 1 0\n2 0 0 1 0\n3 {rve_size[2]} 0 0 1\n3 0 0 0 1\n\nPeriodic Hill\nMech\n0 0 0\n0 0 0\n0 0 {strain}\n\nEND\n\n')
                elif x == 4:
                    infile.write(f'Eboun\n1 {rve_size[0]} 1 1 0\n1 0 1 1 0\n2 {rve_size[1]} 1 1 0\n2 0 1 1 0\n\nPeriodic Hill\nMech\n0 {strain/2} 0\n{strain/2} 0 0\n0 0 0\n\nEND\n\n')
                elif x == 6:
                    infile.write(f'Eboun\n1 {rve_size[0]} 1 0 1\n1 0 1 0 1\n3 {rve_size[2]} 1 0 1\n3 0 1 0 1\n\nPeriodic Hill\nMech\n0 0 {strain/2}\n0 0 0\n{strain/2} 0 0\n\nEND\n\n')
                elif x == 5:
                    infile.write(f'Eboun\n2 {rve_size[1]} 0 1 1\n2 0 0 1 1\n3 {rve_size[2]} 0 1 1\n3 0 0 1 1\n\nPeriodic Hill\nMech\n0 0 0\n0 0 {strain/2}\n0 {strain/2} 0\n\nEND\n\n')  # Check



                infile.write(f'PARA\ntt=100\ndt=tt/{steps}\nns={steps}\n\n')

                # Cyclic
                infile.write('BATCH\n  prop,,1\nEND\n2 1\n')
                infile.write('0, 0\n')
                # infile.write('20, 0.5\n')
                # infile.write('40, 0.25\n')
                # infile.write('60, 0.75\n')
                # infile.write('80, 0.5\n')
                infile.write('100, 1\n')
                infile.write('\n')

                # Linear
                # for ss in range(0,steps+1):
                #     infile.write(f'{ss*100/steps}, {ss/steps}\n')
                # infile.write('\n\n')


                infile.write('BATCh\nCHEC,mesh\nDT,,dt\nTOL,,1.d-18 1.d-10\nstre, aver\nLOOP,timestep,ns\nTIME\nTANGent,,1\nSOLVe\nStre, AVER\nNEXT,timestep\nEND\n\nStop')





import numpy as np
from scipy.stats import qmc


def sample_orthotropic_stiffness(
    n, diagonal_ranges, coupling_ranges, *, log=False,
    min_eigenvalue=0.2, seed=None, max_attempts=1000,
):
    """Return n stiffness matrices in order [11, 22, 33, 12, 13, 23].

    diagonal_ranges: six (low, high) pairs for
        C11, C22, C33, G12, G13, G23.
    coupling_ranges: three (low, high) pairs for r12, r13, r23.
    Uses engineering shear strain.
    """
    bounds = np.asarray(diagonal_ranges, dtype=float)
    couplings = np.asarray(coupling_ranges, dtype=float)
    if n < 1 or max_attempts < 1 or not 0 < min_eigenvalue <= 1:
        raise ValueError("Invalid sample count, attempt count, or eigenvalue margin")
    if (bounds.shape != (6, 2) or not np.isfinite(bounds).all()
            or np.any(bounds <= 0) or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError("Specify six ordered, positive diagonal ranges")
    if (couplings.shape != (3, 2) or not np.isfinite(couplings).all()
            or np.any(np.abs(couplings) >= 1)
            or np.any(couplings[:, 0] > couplings[:, 1])):
        raise ValueError("Specify three ordered coupling ranges inside (-1, 1)")

    rng = np.random.default_rng(seed)
    u = qmc.LatinHypercube(d=6, seed=rng).random(n)
    limits = np.log(bounds) if log else bounds
    diagonal = limits[:, 0] + u * (limits[:, 1] - limits[:, 0])
    if log:
        diagonal = np.exp(diagonal)

    C = np.zeros((n, 6, 6))
    C[:, np.arange(6), np.arange(6)] = diagonal
    scales = np.sqrt(diagonal[:, :3])

    for k in range(n):
        for _ in range(max_attempts):
            r12, r13, r23 = rng.uniform(couplings[:, 0], couplings[:, 1])
            R = np.array([[1.0, r12, r13],
                          [r12, 1.0, r23],
                          [r13, r23, 1.0]])
            # if np.linalg.eigvalsh(R)[0] >= min_eigenvalue:
            #     C[k, :3, :3] = scales[k, :, None] * R * scales[k, None, :]
            #     break
            if np.linalg.eigvalsh(R)[0] < min_eigenvalue:
                continue

            C_normal = scales[k, :, None] * R * scales[k, None, :]
            S_normal = np.linalg.inv(C_normal)

            # Same directional ratios as in your original sampler.
            poisson = np.array([
                -S_normal[0, 1] / S_normal[0, 0],  # nu12
                -S_normal[1, 2] / S_normal[1, 1],  # nu23
                -S_normal[2, 0] / S_normal[2, 2],  # nu31
            ])
            if np.any((poisson < 0.01) | (poisson > 0.499)):
                continue

            C[k, :3, :3] = C_normal
            break

        else:
            raise ValueError("Coupling ranges are too restrictive for the eigenvalue margin")
    return C


# ---------------------------------------- Functions called by MAIN -------------------------------- #
def create_material_dict(rve_info, total_samples, training_dataset_folder,stage, mesh_per_config):


    training_dataset_folder.mkdir(exist_ok=True)
    # Create material data set
    # ranges = {
    #     "E11": RangeSpec(1000, 150000, "loguniform"),
    #     "E22": RangeSpec(1000, 150000, "loguniform"),
    #     "E33": RangeSpec(1000, 150000, "loguniform"),
    #
    #     "nu12": RangeSpec(0.01, 0.499),
    #     "nu23": RangeSpec(0.01, 0.499),
    #     "nu31": RangeSpec(0.01, 0.499),
    #
    #     "G12": RangeSpec(500, 125000, "loguniform"),
    #     "G23": RangeSpec(500, 125000, "loguniform"),
    #     "G31": RangeSpec(500, 125000, "loguniform"),  #ranges changed according to the latest update
    # }
    # material_dictionary = {}
    # material_samples = sample_many_orthotropic_materials(ranges, n_samples=total_samples * 13, seed=42)
    #
    # UD_stiffness_multiplier = 1
    # Matrix_E1 = []
    # UD_E1 = []
    #
    # Matrix_E2 = []
    # UD_E2 = []
    #
    # for i in range(0,len(material_samples),13):
    #     key=str(int(i / 13))
    #     material_dictionary[key] = {}
    #     material_dictionary[key]['MATRIX'] = material_samples[i][1]
    #     # Matrix_E1.append(extract_engineering_constants(material_samples[i][1])[0])
    #     # Matrix_E2.append(extract_engineering_constants(material_samples[i][1])[1])
    #
    #     Matrix_E1.append(material_samples[i][1][0,0])
    #     Matrix_E2.append(material_samples[i][1][0,0])
    #
    #     material_dictionary[key]['UD1'] = material_samples[i+1][1]*UD_stiffness_multiplier
    #     # UD_E1.append(extract_engineering_constants(material_samples[i+1][1]*UD_stiffness_multiplier)[0])
    #     # UD_E2.append(extract_engineering_constants(material_samples[i+1][1]*UD_stiffness_multiplier)[1])
    #     UD_E1.append(material_samples[i+1][1][0, 0])
    #     UD_E2.append(material_samples[i+1][1][0, 0])
    #
    #
    #     material_dictionary[key]['UD2'] = material_samples[i+2][1]
    #     material_dictionary[key]['UD3'] = material_samples[i + 3][1]
    #     material_dictionary[key]['PR1'] = material_samples[i+4][1]
    #     material_dictionary[key]['PR2'] = material_samples[i+5][1]
    #     material_dictionary[key]['PR3'] = material_samples[i + 6][1]
    #     material_dictionary[key]['SFR1'] = material_samples[i+7][1]
    #     material_dictionary[key]['SFR2'] = material_samples[i+8][1]
    #     material_dictionary[key]['SFR3'] = material_samples[i + 9][1]
    #     material_dictionary[key]['CE1']  = material_samples[i + 10][1]
    #     material_dictionary[key]['CE2']  = material_samples[i + 11][1]
    #     material_dictionary[key]['CE3']  = material_samples[i + 12][1]



    phase_names = (
        "MATRIX",
        "UD1", "UD2", "UD3",
        "PR1", "PR2", "PR3",
        "SFR1", "SFR2", "SFR3",
        "CE1", "CE2", "CE3",
    )

    # Abaqus order: C11, C22, C33, G12, G13, G23.
    # These are target STIFFNESS ranges. Adjust them for your materials.
    diagonal_ranges = [
        (1_000, 150_000),  # C11
        (1_000, 150_000),  # C22
        (1_000, 150_000),  # C33
        (500, 125_000),    # G12
        (500, 125_000),    # G13 (= G31)
        (500, 125_000),    # G23
    ]

    # Example bounds for normalized stiffness couplings r12, r13, r23.
    coupling_ranges = [(0.01, 0.45)] * 3

    # Stratify each phase separately so MATRIX and UD1 both cover their ranges.
    phase_samples = {
        phase: sample_orthotropic_stiffness(
            n=total_samples,
            diagonal_ranges=diagonal_ranges,
            coupling_ranges=coupling_ranges,
            log=False,
            min_eigenvalue=0.2,
            seed=42 + phase_index,
        )
        for phase_index, phase in enumerate(phase_names)
    }

    material_dictionary = {
        str(i): {phase: phase_samples[phase][i] for phase in phase_names}
        for i in range(total_samples)
    }

    # Feed the existing scatterplot with stiffness entries directly.
    Matrix_E1 = phase_samples["MATRIX"][:, 0, 0]
    UD_E1 = phase_samples["UD1"][:, 0, 0]


    # Plotting material distributions
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    fig, ax = plt.subplots(figsize=(3.5*2, 2.8*2), constrained_layout=True)

    ax.scatter(Matrix_E1, UD_E1, s=25, color="#4C72B0",
               edgecolors="black", linewidths=0.4)

    ax.set_xlabel(r"Matrix $C_{11}$")
    ax.set_ylabel(r"UD1 $C_{11}$")
    ax.tick_params(which="both", top=True, right=True)
    ax.grid(True, linewidth=0.4, alpha=0.25)
    ax.set_axisbelow(True)

    fig.savefig("scatter.svg")  # Vector format
    #fig.savefig("scatter.png", dpi=600, bbox_inches="tight")
    # plt.show()

    # # import matplotlib.pyplot as plt
    # #
    # # plt.scatter(Matrix_E1, UD_E1, label='E1')
    # # plt.show()


    new_name = training_dataset_folder / f'material_dictionary.npz'
    np.savez(new_name, **material_dictionary, allow_pickle=True)



# Use analytical equations to detect collisions/overlaps
def new_rsa(rve_info, fiber_collision_tolerance):
    if rve_info['MATRIX']['size'][2] !=0:
        rsa_attempts = 50
        rsa_attempts_per_fiber = 500000
        # Calculate the number of fibers required to achieve FVF
        rve_size = rve_info['MATRIX']['size']
        rve_volume = rve_size[0] * rve_size[1] * rve_size[2]

        # 3 types of inclusions implemented
        # UD: Unidirectional-fibers
        # SFR: Short-fibers reinforcement
        # PR: Particles reinforcement

        # COH: Cohesives (Not yet fully implemented)
        for r in rve_info.keys():
            if 'COH' in r:
                continue
            elif 'UD' in r:
                volume = (rve_info[r]['dia'][0] * rve_info[r]['dia'][2]) * np.pi * rve_size[0] / 4
            elif 'SFR' in r:
                volume = (rve_info[r]['dia'][0] * rve_info[r]['dia'][2]) * np.pi * rve_info[r]['len'][0] / 4
            elif 'PR' in r:
                volume = ((rve_info[r]['dia'][0] / 2) ** 3) * np.pi * 4 / 3
            else:
                continue

            rve_info[r]['volume'] = volume
            rve_info[r]['numbers'] = int(rve_volume * rve_info[r]['FVC'] / volume)
            print(f'For inclusion {r} required numbers are: ', rve_info[r]['numbers'])  # uncomment this later... changehere

            rve_info[r]['fiber_dia_a_list'] = np.random.normal(rve_info[r]['dia'][0], rve_info[r]['dia'][1],
                                                               rve_info[r]['numbers'])
            rve_info[r]['fiber_theta_list'] = np.random.normal(rve_info[r]['ori'][0], rve_info[r]['ori'][1],
                                                               rve_info[r]['numbers'])
            rve_info[r]['fiber_phi_list'] = np.random.normal(rve_info[r]['ori'][2], rve_info[r]['ori'][3],
                                                             rve_info[r]['numbers'])
            rve_info[r]['fiber_length_list'] = np.random.normal(rve_info[r]['len'][0], rve_info[r]['len'][1],
                                                                rve_info[r]['numbers'])
            rve_info[r]['fiber_dia_b_list'] = np.random.normal(rve_info[r]['dia'][2], rve_info[r]['dia'][3],
                                                               rve_info[r]['numbers'])
            rve_info[r]['beta_list'] = np.random.normal(rve_info[r]['dia'][4], rve_info[r]['dia'][5],
                                                        rve_info[r]['numbers'])

        # Total RSA Attempts
        RVE_achieved = False
        for r_a in range(1, rsa_attempts):

            if RVE_achieved is True:
                # print('RVE achieved')
                break

            # print('RSA Attempt #{}'.format(r_a))
            if r_a == rsa_attempts - 1:
                print('ERROR. CANT MAKE RVE')
                break

            all_fiber_info = []
            counter = 0
            existing_fibers = dict()
            registered_objects_list = []

            cohesives = False
            coh_thickness = 0

            for r in rve_info.keys():
                fiber_info = dict()
                if 'MATRIX' in r or 'COH' in r:
                    continue

                if any('COH-' + r in xx for xx in rve_info.keys()):
                    cohesives = True
                    coh_thickness = rve_info['COH-' + r]['thickness']

                for x in range(0, rve_info[r]['numbers']):
                    fiber_info[str(x)] = [[-1, -1, -1],
                                          [rve_info[r]['fiber_dia_a_list'][x], rve_info[r]['fiber_dia_b_list'][x],
                                           rve_info[r]['beta_list'][x]], rve_info[r]['fiber_length_list'][x],
                                          rve_info[r]['fiber_theta_list'][x],
                                          rve_info[r]['fiber_phi_list'][x], 'fiber shape', [], None, 'no_periodicity']
                # print('Attempt #', r_a)
                # Loop through each fiber
                fail = False
                for f in range(0, rve_info[r]['numbers']):
                    # print('Placing fiber #{}'.format(f))

                    if fail == True:
                        break
                    for r_a_p_f in range(1, rsa_attempts_per_fiber):

                        if r_a_p_f == rsa_attempts_per_fiber - 1:
                            fail = True
                            break
                        new_diameter_a = fiber_info[str(f)][1][0]
                        new_diameter_b = fiber_info[str(f)][1][1]
                        new_angle = fiber_info[str(f)][1][2]

                        if 'SFR' in r:
                            [x_max, y_max, z_max] = aabb(fiber_info[str(f)][3], fiber_info[str(f)][4], new_angle,
                                                         fiber_info[str(f)][2], 0.5 * new_diameter_a, 0.5 * new_diameter_b)
                            if new_diameter_a == new_diameter_b:
                                fiber_shape = 'cylinder'
                                fiber_info[str(f)][5] = fiber_shape
                                # new_direction_vector = np.array(
                                #     [np.sin(fiber_info[str(f)][4]) * np.cos(fiber_info[str(f)][3]), np.sin(fiber_info[str(f)][4]) *
                                #     np.sin(fiber_info[str(f)][3]), np.cos(fiber_info[str(f)][4])])   #question: this became [1,0,0] for our example
                                new_length = fiber_info[str(f)][2]
                                mapping_array_z = [-z_max / 3, rve_size[2] + z_max / 3]
                                mapping_array_y = [-y_max / 3, rve_size[1] + y_max / 3]
                                mapping_array_x = [-x_max / 3, rve_size[0] + x_max / 3]
                            else:
                                fiber_shape = 'ellcyl'
                                fiber_info[str(f)][5] = fiber_shape
                                # new_direction_vector = np.array(
                                #     [np.sin(fiber_info[str(f)][4]) * np.cos(fiber_info[str(f)][3]), np.sin(fiber_info[str(f)][4]) *
                                #     np.sin(fiber_info[str(f)][3]), np.cos(fiber_info[str(f)][4])])
                                new_length = fiber_info[str(f)][2]
                                mapping_array_z = [-z_max / 3, rve_size[2] + z_max / 3]
                                mapping_array_y = [-y_max / 3, rve_size[1] + y_max / 3]
                                mapping_array_x = [-x_max / 3, rve_size[0] + x_max / 3]


                        elif 'UD' in r:
                            if new_diameter_a == new_diameter_b:
                                fiber_shape = 'UCD'
                                fiber_info[str(f)][5] = fiber_shape
                                # new_direction_vector = np.array([1,0,0])
                                new_length = rve_size[0] * 2
                                mapping_array_x = [rve_size[0] / 2, rve_size[0] / 2]
                                mapping_array_y = [-new_diameter_b / 6, (rve_size[1] + new_diameter_b / 6)]
                                mapping_array_z = [-new_diameter_a / 6, (rve_size[2] + new_diameter_a / 6)]
                            else:
                                fiber_shape = 'UED'
                                fiber_info[str(f)][5] = fiber_shape
                                # new_direction_vector = np.array([1,0,0])
                                new_length = rve_size[0] * 2
                                z_max = np.sqrt(((0.5 * new_diameter_a * np.cos(new_angle)) ** 2) + (
                                            (0.5 * new_diameter_b * np.sin(new_angle)) ** 2))
                                y_max = np.sqrt(((0.5 * new_diameter_b * np.cos(new_angle)) ** 2) + (
                                            (0.5 * new_diameter_a * np.sin(new_angle)) ** 2))
                                mapping_array_x = [rve_size[0] / 2, rve_size[0] / 2]
                                mapping_array_y = [-y_max / 3, rve_size[1] + y_max / 3]
                                mapping_array_z = [-z_max / 3, rve_size[2] + z_max / 3]

                        elif 'PR' in r:
                            fiber_shape = 'sphere'
                            fiber_info[str(f)][5] = fiber_shape
                            # new_direction_vector = np.array([1,0,0]) # Not needed
                            new_length = rve_size[0] * 1.1  # Not needed
                            mapping_array_x = [-new_diameter_a / 6, rve_size[0] + new_diameter_a / 6]
                            mapping_array_y = [-new_diameter_b / 6, rve_size[1] + new_diameter_b / 6]
                            mapping_array_z = [-new_diameter_a / 6, rve_size[1] + new_diameter_a / 6]

                        # Generate random coordinates
                        mapping_array = [0, 1]
                        new_origin = [np.interp(rnd.random(), mapping_array, mapping_array_x),
                                      np.interp(rnd.random(), mapping_array, mapping_array_y),
                                      np.interp(rnd.random(), mapping_array, mapping_array_z)]

                        rot_matrix = coal_rotation_matrix(fiber_info[str(f)][3], fiber_info[str(f)][4], new_angle)
                        origin_point = np.array(new_origin)
                        transform = coal.Transform3s(rot_matrix, origin_point)
                        if fiber_shape == 'UCD':
                            fiber = coal.Cylinder((fiber_info[str(f)][1][0] + fiber_collision_tolerance / 2) * 1.0001 / 2,
                                                  2.5 * rve_size[0])

                        elif fiber_shape == 'cylinder':
                            fiber = coal.Cylinder((fiber_info[str(f)][1][0] + fiber_collision_tolerance / 2) * 1.0001 / 2,
                                                  (new_length + fiber_collision_tolerance / 2) * 1.0001)

                        elif fiber_shape == 'UED':
                            fiber = coal.Box((new_diameter_a + fiber_collision_tolerance / 2) * 1.0001,
                                             (new_diameter_b + fiber_collision_tolerance / 2) * 1.0001, 2.5 * rve_size[0])

                        elif fiber_shape == 'ellcyl':
                            fiber = coal.Box((new_diameter_a + fiber_collision_tolerance / 2) * 1.0001,
                                             (new_diameter_b + fiber_collision_tolerance / 2) * 1.0001,
                                             (new_length + fiber_collision_tolerance / 2) * 1.0001)

                        if fiber_shape == 'sphere':
                            new_coal_fiber = None
                        else:
                            new_coal_fiber = coal.CollisionObject(fiber, transform)

                        if check_collision_gmsh_new(new_origin, fiber_info[str(f)][3], fiber_info[str(f)][4], new_length,
                                                    new_diameter_a, fiber_collision_tolerance, fiber_shape, all_fiber_info,
                                                    fiber_info, rve_info, new_diameter_b, new_angle, new_coal_fiber,
                                                    existing_fibers, registered_objects_list) == True:
                            continue
                        else:
                            p = check_periodicity_new(new_origin, fiber_info[str(f)][3], fiber_info[str(f)][4], new_length,
                                                      new_diameter_a, rve_size, fiber_shape, new_diameter_b, new_angle)

                            if p == False:
                                continue
                            elif p == []:
                                pass
                            else:
                                checked_periodics = 0
                                periodic_clash = False
                                periodic_fibers = []
                                for pp in p:
                                    if fiber_shape == 'sphere':
                                        periodic_coal_fiber = None
                                    else:
                                        origin_point = np.array(pp[0:3])
                                        transform = coal.Transform3s(rot_matrix, origin_point)
                                        periodic_coal_fiber = coal.CollisionObject(fiber, transform)
                                    if check_collision_gmsh_new(pp[0:3], fiber_info[str(f)][3], fiber_info[str(f)][4],
                                                                new_length, new_diameter_a, fiber_collision_tolerance,
                                                                fiber_shape, all_fiber_info, fiber_info, rve_info,
                                                                new_diameter_b, new_angle, periodic_coal_fiber,
                                                                existing_fibers, registered_objects_list) == True:
                                        periodic_clash = True
                                        break
                                    else:
                                        if fiber_shape != 'sphere':
                                            periodic_fibers.append(periodic_coal_fiber)
                                        checked_periodics += 1

                                if periodic_clash == True:
                                    # clean_collision_check(checked_periodics)
                                    continue

                            if fiber_shape != 'sphere':
                                existing_fibers[id(new_coal_fiber)] = [counter, str(f)]

                                registered_objects_list.append(new_coal_fiber)
                                fiber_info[str(f)][7] = new_coal_fiber
                            fiber_info[str(f)][0] = new_origin
                            # print(fiber_shape)
                            # print(f'Fiber no.{f + 1} placed')  # uncomment this later... changethis
                            if p == []:

                                break
                            else:

                                fiber_info[str(f)][-1] = 'yes_periodicity'
                                for i in range(len(p)):
                                    fiber_info[str(f)][6].append(p[i])
                                    if fiber_shape != 'sphere':
                                        fiber_info[
                                            'p' + str(f) + ',' + str(p[i][3]) + ',' + str(p[i][4]) + ',' + str(p[i][5])] = [
                                            p[i][0:3],
                                            [fiber_info[str(f)][1][0], fiber_info[str(f)][1][1], fiber_info[str(f)][1][2]],
                                            fiber_info[str(f)][2], fiber_info[str(f)][3], fiber_info[str(f)][4],
                                            fiber_info[str(f)][5],
                                            [], periodic_fibers[i], 'periodic_counter_part_of' + str(f)]
                                        existing_fibers[id(periodic_fibers[i])] = [counter, 'p' + str(f) + ',' + str(
                                            p[i][3]) + ',' + str(p[i][4]) + ',' + str(p[i][5])]

                                        registered_objects_list.append(periodic_fibers[i])
                                    else:
                                        fiber_info[
                                            'p' + str(f) + ',' + str(p[i][3]) + ',' + str(p[i][4]) + ',' + str(p[i][5])] = [
                                            p[i][0:3],
                                            [fiber_info[str(f)][1][0], fiber_info[str(f)][1][1], fiber_info[str(f)][1][2]],
                                            fiber_info[str(f)][2], fiber_info[str(f)][3], fiber_info[str(f)][4],
                                            fiber_info[str(f)][5],
                                            [], None, 'periodic_counter_part_of' + str(f)]

                                break

                if fail:
                    break
                else:
                    counter += 1
                    all_fiber_info.append(fiber_info)
                    rve_info[r]['fiber_info'] = fiber_info
            if fail == False:
                RVE_achieved = True
        return


    else:
        rsa_attempts = 50
        rsa_attempts_per_fiber = 500000
        # Calculate the number of fibers required to achieve FVF
        rve_size = rve_info['MATRIX']['size']
        rve_volume = rve_size[0] * rve_size[1]

        # 3 types of inclusions implemented
        # UD: Unidirectional-fibers
        # SFR: Short-fibers reinforcement
        # PR: Particles reinforcement

        # COH: Cohesives (Not yet fully implemented)
        for r in rve_info.keys():
            if 'COH' in r:
                continue
            elif 'CE' in r:
                volume = (rve_info[r]['dia'][0] * rve_info[r]['dia'][2]) * np.pi / 4
            else:
                continue

            rve_info[r]['volume'] = volume
            rve_info[r]['numbers'] = int(rve_volume * rve_info[r]['FVC'] / volume)
            print(f'For inclusion {r} required numbers are: ', rve_info[r]['numbers'])  # uncomment this later... changehere

            rve_info[r]['fiber_dia_a_list'] = np.random.normal(rve_info[r]['dia'][0], rve_info[r]['dia'][1],
                                                               rve_info[r]['numbers'])
            rve_info[r]['fiber_dia_b_list'] = np.random.normal(rve_info[r]['dia'][2], rve_info[r]['dia'][3],
                                                               rve_info[r]['numbers'])
            rve_info[r]['beta_list'] = np.random.normal(rve_info[r]['dia'][4], rve_info[r]['dia'][5],
                                                        rve_info[r]['numbers'])

        # Total RSA Attempts
        RVE_achieved = False
        for r_a in range(1, rsa_attempts):

            if RVE_achieved is True:
                # print('RVE achieved')
                break

            # print('RSA Attempt #{}'.format(r_a))
            if r_a == rsa_attempts - 1:
                print('ERROR. CANT MAKE RVE')
                break

            all_fiber_info = []
            counter = 0
            existing_fibers = dict()
            registered_objects_list = []

            cohesives = False
            coh_thickness = 0

            for r in rve_info.keys():
                fiber_info = dict()
                if 'MATRIX' in r or 'COH' in r:
                    continue

                if any('COH-' + r in xx for xx in rve_info.keys()):
                    cohesives = True
                    coh_thickness = rve_info['COH-' + r]['thickness']

                for x in range(0, rve_info[r]['numbers']):
                    fiber_info[str(x)] = [[-1, -1],
                                          [rve_info[r]['fiber_dia_a_list'][x], rve_info[r]['fiber_dia_b_list'][x],
                                           rve_info[r]['beta_list'][x]], [], 'no_periodicity']
                # print('Attempt #', r_a)
                # Loop through each fiber
                fail = False
                for f in range(0, rve_info[r]['numbers']):
                    # print('Placing fiber #{}'.format(f))

                    if fail == True:
                        break
                    for r_a_p_f in range(1, rsa_attempts_per_fiber):

                        if r_a_p_f == rsa_attempts_per_fiber - 1:
                            fail = True
                            break
                        new_diameter_a = fiber_info[str(f)][1][0]
                        new_diameter_b = fiber_info[str(f)][1][1]
                        new_angle = fiber_info[str(f)][1][2]

                        mapping_array_x = [-new_diameter_a / 6, rve_size[0] + new_diameter_a / 6]
                        mapping_array_y = [-new_diameter_b / 6, rve_size[1] + new_diameter_b / 6]

                        # Generate random coordinates
                        mapping_array = [0, 1]
                        new_origin = [np.interp(rnd.random(), mapping_array, mapping_array_x),
                                      np.interp(rnd.random(), mapping_array, mapping_array_y)]

                        if check_collision_gmsh_new_2d(new_origin, new_diameter_a, new_diameter_b,
                                                    fiber_collision_tolerance, all_fiber_info,
                                                    fiber_info, rve_info,new_angle) == True:  #editedtillhere
                            continue
                        else:
                            p = check_periodicity_new_2d(new_origin, new_diameter_a, rve_size, new_diameter_b, new_angle)

                            if p == False:
                                continue
                            elif p == []:
                                pass
                            else:
                                checked_periodics = 0
                                periodic_clash = False
                                periodic_fibers = []
                                for pp in p:
                                    if check_collision_gmsh_new_2d(pp[0:2], new_diameter_a, new_diameter_b, fiber_collision_tolerance, all_fiber_info, fiber_info, rve_info, new_angle) == True:
                                        periodic_clash = True
                                        break
                                    else:
                                        checked_periodics += 1

                                if periodic_clash == True:
                                    # clean_collision_check(checked_periodics)
                                    continue

                            fiber_info[str(f)][0] = new_origin
                            # print(fiber_shape)
                            print(f'Fiber no.{f + 1} placed')  # uncomment this later... changethis
                            if p == []:

                                break
                            else:

                                fiber_info[str(f)][-1] = 'yes_periodicity'
                                for i in range(len(p)):
                                    fiber_info[str(f)][2].append(p[i])
                                    fiber_info[
                                        'p' + str(f) + ',' + str(p[i][2]) + ',' + str(p[i][3])] = [
                                        p[i][0:2],
                                        [fiber_info[str(f)][1][0], fiber_info[str(f)][1][1], fiber_info[str(f)][1][2]], [], 'periodic_counter_part_of' + str(f)]
                                break

                if fail:
                    break
                else:
                    counter += 1
                    all_fiber_info.append(fiber_info)
                    rve_info[r]['fiber_info'] = fiber_info
            if fail == False:
                RVE_achieved = True
        return


def cleanup(base_dir):
    import shutil
    prefix = "folder_"  # folders starting with this
    for name in os.listdir(base_dir):
        full_path = os.path.join(base_dir, name)
        if os.path.isdir(full_path) and name.startswith(prefix):
            shutil.rmtree(full_path)


def create_mesh(rve_info, mesh_size, fiber_collision_tolerance, mesh_folder, show_mesh,stage,r, graph_id):
    gmsh.finalize()
    gmsh.initialize()
    gmsh.model.add("collision_check")
    gmsh.model.add("periodicity_check")
    gmsh.model.add("narrowphase")
    gmsh.model.add("final")
    gmsh.option.setNumber('General.Verbosity', 0)

    file_name_for_mesh = mesh_folder / f'gmsh_stage_{stage}_rve_{r}_mesh_{graph_id}.inp'  # From gmsh in abaqus format
    file_name_for_coords = mesh_folder / f'gmsh_stage_{stage}_rve_{r}_mesh_{graph_id}.txt'

    # rsa(rve_info, fiber_collision_tolerance)
    new_rsa(rve_info, fiber_collision_tolerance)
    # print()
    # print(rve_info)
    # print()
    # print(mesh_size)
    # print()
    # print(file_name_for_mesh)
    # print()
    # print(show_mesh)
    # print()
    # print(file_name_for_coords)
    # print()
    create_periodic_mesh(rve_info, mesh_size, file_name_for_mesh,show_mesh,file_name_for_coords)



def create_abaqus_main_file(mesh_folder,stage,r, graph_id, is_2d):

    if is_2d:
        import subprocess
        os.chdir(mesh_folder)
        # log_folder = Path(mesh_folder) / 'logs'
        log_folder = Path('logs')
        log_folder.mkdir(exist_ok=True)
        log = log_folder / f"create_main_abaqus_file_stage_{stage}_rve_{r}_mesh_{graph_id}.log"
        # os.system(f'abaqus cae noGUI=temp_abaqus.py -- {stage} {r} {graph_id}')
        with open(log, "w") as f:
            subprocess.run(
                f"abaqus cae noGUI=temp_abaqus_2d.py -- {0} {stage} {r} {graph_id}",
                # f"abaqus cae script=temp_abaqus_2d.py -- {0} {stage} {r} {graph_id}",
                shell=True,
                stdout=f,
                stderr=f
            )

        # log = log_folder / f"create_abaqus_graph_file_stage_{stage}_rve_{r}_mesh_{graph_id}.log"
        # with open(log, "w") as f:
        #     subprocess.run(
        #         f"abaqus cae noGUI=temp_abaqus.py -- {1} {stage} {r} {graph_id}",
        #         shell=True,
        #         stdout=f,
        #         stderr=f
        #     )
        os.chdir('..')
        os.chdir('..')
        os.chdir('..')
    else:
        import subprocess
        os.chdir(mesh_folder)
        # log_folder = Path(mesh_folder) / 'logs'
        log_folder = Path('logs')
        log_folder.mkdir(exist_ok=True)
        log = log_folder / f"create_main_abaqus_file_stage_{stage}_rve_{r}_mesh_{graph_id}.log"
        # os.system(f'abaqus cae noGUI=temp_abaqus.py -- {stage} {r} {graph_id}')
        with open(log, "w") as f:
            subprocess.run(
                f"abaqus cae noGUI=temp_abaqus.py -- {0} {stage} {r} {graph_id}",
                # f"abaqus cae script=temp_abaqus.py -- {0} {stage} {r} {graph_id}",
                shell=True,
                stdout=f,
                stderr=f
            )

        # log = log_folder / f"create_abaqus_graph_file_stage_{stage}_rve_{r}_mesh_{graph_id}.log"
        # with open(log, "w") as f:
        #     subprocess.run(
        #         f"abaqus cae noGUI=temp_abaqus.py -- {1} {stage} {r} {graph_id}",
        #         shell=True,
        #         stdout=f,
        #         stderr=f
        #     )
        os.chdir('..')
        os.chdir('..')
        os.chdir('..')
    
# def create_abaqus_main_file(mesh_folder, stage, r, graph_id):
#     import subprocess
#     from pathlib import Path
#     import os
#     mesh_folder = Path(mesh_folder).resolve()
#     old_cwd = Path.cwd()
#
#     log_folder = mesh_folder / 'logs'
#     log_folder.mkdir(exist_ok=True)
#
#     log = log_folder / f"create_main_abaqus_file_stage_{stage}_rve_{r}_mesh_{graph_id}.log"
#
#     try:
#         with open(log, "w") as f:
#             result = subprocess.run(
#                 f"abaqus cae noGUI=temp_abaqus.py -- 0 {stage} {r} {graph_id}",
#                 cwd=str(mesh_folder),
#                 shell=True,
#                 stdout=f,
#                 stderr=f
#             )
#
#         if result.returncode != 0:
#             raise RuntimeError(f"Abaqus main-file generation failed. Check log: {log}")
#
#         job_inp = mesh_folder / f"Job_stage_{stage}_rve_{r}_mesh_{graph_id}.inp"
#
#         if not job_inp.exists():
#             raise RuntimeError(f"Expected Job inp was not created: {job_inp}")
#
#         txt = job_inp.read_text(errors="ignore")
#
#         if "*Step" not in txt and "*STEP" not in txt:
#             raise RuntimeError(f"Generated Job inp has no *Step block: {job_inp}")
#
#         if "*End Step" not in txt and "*END STEP" not in txt:
#             raise RuntimeError(f"Generated Job inp has no *End Step block: {job_inp}")
#
#     finally:
#         os.chdir(str(old_cwd))

# def create_mesh_graph(mesh_folder,stage, r, graph_id):
#
#     import subprocess
#     os.chdir(mesh_folder)
#     # log_folder = Path(mesh_folder) / 'logs'
#     log_folder = Path('logs')
#     log_folder.mkdir(exist_ok=True)
#     log = log_folder / f"create_mesh_graph_stage_{stage}_rve_{r}_mesh_{graph_id}.log"
#     # os.system(f'abaqus cae noGUI=newGNN_graph.py -- {stage} {r} {graph_id}')
#     with open(log, "w") as f:
#         subprocess.run(
#             f"abaqus cae noGUI=Extracting_graph_from_mesh.py -- {stage} {r} {graph_id}",
#             shell=True,
#             stdout=f,
#             stderr=f
#         )
#
#     os.chdir('..')
#     os.chdir('..')
#     os.chdir('..')

def create_mesh_graph(mesh_folder, stage, r, graph_id, mode):
    import subprocess
    from pathlib import Path
    import os

    mesh_folder = Path(mesh_folder).resolve()
    old_cwd = Path.cwd()

    log_folder = mesh_folder / 'logs'
    log_folder.mkdir(exist_ok=True)

    log = log_folder / f"create_mesh_graph_stage_{stage}_rve_{r}_mesh_{graph_id}.log"

    try:
        with open(log, "w") as f:
            # if mode == 'GNN_IMN':
            result = subprocess.run(
                f"abaqus cae noGUI=Extracting_graph_from_mesh.py -- {stage} {r} {graph_id}",
                # f"abaqus cae script=Extracting_graph_from_mesh.py -- {stage} {r} {graph_id}",
                cwd=str(mesh_folder),
                shell=True,
                stdout=f,
                stderr=f
            )

            # result = subprocess.run(
            #     f"abaqus cae noGUI=Extracting_graph_from_mesh_old.py -- {stage} {r} {graph_id}",
            #     cwd=str(mesh_folder),
            #     shell=True,
            #     stdout=f,
            #     stderr=f
            # )
            # elif mode == 'GNN_DMN':
            result_dmn = subprocess.run(
                f"abaqus cae noGUI=Extracting_graph_from_mesh_DMN.py -- {stage} {r} {graph_id}",
                # f"abaqus cae script=Extracting_graph_from_mesh_DMN.py -- {stage} {r} {graph_id}",
                cwd=str(mesh_folder),
                shell=True,
                stdout=f,
                stderr=f
            )

        if result.returncode != 0:
                                raise RuntimeError(f"Mesh graph generation failed. Check log: {log}")
        if result_dmn.returncode != 0:
            raise RuntimeError(f"Mesh graph generation failed. Check log: {log}")

    finally:
        os.chdir(str(old_cwd))



def create_abaqus_input_files(
    rve_info, sample_num, samples,
    training_dataset_folder, mesh_folder,
    stage, r, graph_id, key_map
):
    import numpy as np

    material_dictionary = {}
    x = np.load(training_dataset_folder / 'material_dictionary.npz', allow_pickle=True)
    for k in x.keys():
        material_dictionary[k] = x[k].item()

    template_path = mesh_folder / f'Job_stage_{stage}_rve_{r}_mesh_{graph_id}.inp'

    with open(template_path, 'r') as f:
        data = f.readlines()

    template_txt = ''.join(data)
    if '*Step' not in template_txt and '*STEP' not in template_txt:
        raise RuntimeError(f'Template has no *Step block: {template_path}')

    phase_names = set(rve_info.keys())

    def parse_material_name(line):
        # Handles: *Material, name=MATRIX
        parts = line.strip().split(',')
        for p in parts:
            if p.strip().lower().startswith('name='):
                return p.split('=', 1)[1].strip()
        return None

    def anisotropic_elastic_block(C):
        vals = [
            C[0,0],
            C[0,1], C[1,1],
            C[0,2], C[1,2], C[2,2],
            C[0,3], C[1,3], C[2,3], C[3,3],
            C[0,4], C[1,4], C[2,4], C[3,4], C[4,4],
            C[0,5], C[1,5], C[2,5], C[3,5], C[4,5], C[5,5],
        ]

        out = ['*Elastic, type=ANISOTROPIC\n']
        for a in range(0, len(vals), 8):
            out.append(', '.join('%.16g' % float(v) for v in vals[a:a+8]) + '\n')
        return out

    def orthotropic_elastic_block(C):
        vals = [
            C[0, 0],
            C[0, 1], C[1, 1],
            C[0, 2], C[1, 2], C[2, 2],
            C[5, 5], C[4, 4],
            C[3, 3],
        ]

        out = ['*Elastic, type=ORTHOTROPIC\n']
        out.append(', '.join('%.16g' % float(v) for v in vals[:8]) + '\n')
        out.append('%.16g\n' % float(vals[8]))
        return out

    def engineering_constants(C):
        vals = C
        out = ['*Elastic, type=ENGINEERING CONSTANTS\n']
        out.append(', '.join('%.16g' % float(v) for v in vals[:8]) + '\n')
        out.append('%.16g\n' % float(vals[8]))
        return out

    for i in range(sample_num, sample_num + samples):
        new_dir = training_dataset_folder / f'folder_{i}'
        new_dir.mkdir(exist_ok=True)

        new_name = new_dir / f'I_{i}_stage_{stage}_rve_{r}_mesh_{graph_id}.inp'

        key_map[str(i)] = {
            'ids': [stage, r, graph_id],
            'feilename': f'graph_stage_{stage}_rve_{r}_mesh_{graph_id}.npz',
            'phases': []
        }

        out_lines = []
        j = 0

        while j < len(data):
            line = data[j]
            stripped = line.strip()
            lower = stripped.lower()

            if lower.startswith('*material'):
                mat_name = parse_material_name(line)

                out_lines.append(line)
                j += 1

                # Collect everything inside this material block until next *Material
                material_subblock = []
                while j < len(data):
                    next_line = data[j]
                    next_lower = next_line.strip().lower()

                    if next_lower.startswith('*material'):
                        break

                    material_subblock.append(next_line)
                    j += 1

                if mat_name in phase_names:
                    if str(i) not in material_dictionary:
                        raise RuntimeError(f'Missing material dictionary entry for sample {i}')

                    if mat_name not in material_dictionary[str(i)]:
                        raise RuntimeError(f'Missing material {mat_name} for sample {i}')

                    key_map[str(i)]['phases'].append(mat_name)

                    C = material_dictionary[str(i)][mat_name]
                    EC = extract_engineering_constants(C)
                    # out_lines.extend(anisotropic_elastic_block(C))
                    # out_lines.extend(orthotropic_elastic_block(C))
                    out_lines.extend(engineering_constants(EC))

                    # Do not copy old elastic data
                    # But preserve non-elastic keywords inside material if any
                    k = 0
                    while k < len(material_subblock):
                        ml = material_subblock[k]
                        mlower = ml.strip().lower()

                        if mlower.startswith('*elastic'):
                            k += 1
                            while k < len(material_subblock):
                                if material_subblock[k].strip().startswith('*'):
                                    break
                                k += 1
                            continue

                        out_lines.append(ml)
                        k += 1

                else:
                    out_lines.extend(material_subblock)

                continue  #comebackhere

            out_lines.append(line)
            j += 1

        with open(new_name, 'w') as f:
            f.writelines(out_lines)

        txt = ''.join(out_lines)

        if '*Step' not in txt and '*STEP' not in txt:
            raise RuntimeError(f'Generated file has no *Step block: {new_name}')

        if '*End Step' not in txt and '*END STEP' not in txt:
            raise RuntimeError(f'Generated file has no *End Step block: {new_name}')

# def create_abaqus_input_files(rve_info, sample_num, samples, training_dataset_folder,mesh_folder, stage, r, graph_id, key_map):
#
#
#     # base_dir = Path(F_Training_data_generation + training_data_folder_id)
#     # base_dir.mkdir(exist_ok=True)
#     material_dictionary = {}
#     x = np.load(training_dataset_folder / f'material_dictionary.npz', allow_pickle=True)
#     for k in x.keys():
#         material_dictionary[k] = x[k].item()
#
#
#     with open(mesh_folder / f'Job_stage_{stage}_rve_{r}_mesh_{graph_id}.inp', 'r') as file:
#         data = file.readlines()
#
#     # Copy the generated input files to separate folders and write the material data
#     for i in range(sample_num, samples+sample_num):
#         new_dir = training_dataset_folder / f'folder_{i}'
#         new_dir.mkdir(exist_ok=True)
#         key_map[str(i)] = {}
#         new_name = new_dir / f'I_{i}_stage_{stage}_rve_{r}_mesh_{graph_id}.inp'
#
#         key_map[str(i)]['ids'] = [stage,r,graph_id]
#         key_map[str(i)]['feilename'] = f'graph_stage_{stage}_rve_{r}_mesh_{graph_id}.npz'
#         key_map[str(i)]['phases'] = []
#         with open(new_name, 'w') as file:
#             skip = 0
#             for l in data:
#                 if skip==0:
#                     if '*Material, name=' in l:
#                         k = l.split('=')[-1][:-1]
#                         for kk in rve_info.keys():
#                             skip = 3
#                             if k in kk:
#                                 key_map[str(i)]['phases'].append(k)
#                                 file.write(l)
#                                 file.write('*Elastic, type=ORTHOTROPIC\n')
#                                 file.write(
#                                     f'{float(material_dictionary[str(i)][k][0, 0])}, {float(material_dictionary[str(i)][k][0, 1])}, {float(material_dictionary[str(i)][k][1, 1])},'
#                                     f'{float(material_dictionary[str(i)][k][0, 2])}, {float(material_dictionary[str(i)][k][1, 2])}, {float(material_dictionary[str(i)][k][2, 2])},'
#                                     f'{float(material_dictionary[str(i)][k][3, 3])},{float(material_dictionary[str(i)][k][4, 4])},\n{float(material_dictionary[str(i)][k][5, 5])}\n')
#                                 break
#                                 # file.write(f'{float(material_dictionary[k + '_stiff_mat'][i][0,0])}, {float(material_dictionary[k + '_stiff_mat'][i][0,1])}, {float(material_dictionary[k + '_stiff_mat'][i][1,1])},'
#                                 #            f'{float(material_dictionary[k + '_stiff_mat'][i][0,2])}, {float(material_dictionary[k + '_stiff_mat'][i][1,2])}, {float(material_dictionary[k + '_stiff_mat'][i][2,2])},'
#                                 #            f'{float(material_dictionary[k + '_stiff_mat'][i][3,3])},{float(material_dictionary[k + '_stiff_mat'][i][4,4])},\n{float(material_dictionary[k + '_stiff_mat'][i][5,5])}\n')
#                                 # break
#
#                     else:
#                         file.write(l)
#                 else:
#                     skip-=1


# def create_abaqus_input_files(
#     rve_info, sample_num, samples,
#     training_dataset_folder, mesh_folder,
#     stage, r, graph_id, key_map
# ):
#     material_dictionary = {}
#     x = np.load(training_dataset_folder / 'material_dictionary.npz', allow_pickle=True)
#     for k in x.keys():
#         material_dictionary[k] = x[k].item()
#
#     template_path = mesh_folder / f'Job_stage_{stage}_rve_{r}_mesh_{graph_id}.inp'
#
#     with open(template_path, 'r') as file:
#         data = file.readlines()
#
#     for i in range(sample_num, samples + sample_num):
#         new_dir = training_dataset_folder / f'folder_{i}'
#         new_dir.mkdir(exist_ok=True)
#
#         new_name = new_dir / f'I_{i}_stage_{stage}_rve_{r}_mesh_{graph_id}.inp'
#
#         key_map[str(i)] = {
#             'ids': [stage, r, graph_id],
#             'feilename': f'graph_stage_{stage}_rve_{r}_mesh_{graph_id}.npz',
#             'phases': []
#         }
#
#         with open(new_name, 'w') as file:
#             j = 0
#
#             while j < len(data):
#                 line = data[j]
#                 line_clean = line.strip()
#                 line_lower = line_clean.lower()
#
#                 if line_lower.startswith('*material') and 'name=' in line_lower:
#                     mat_name = line.split('=')[-1].strip()
#
#                     should_replace = False
#                     for kk in rve_info.keys():
#                         if mat_name in kk:
#                             should_replace = True
#                             break
#
#                     if should_replace:
#                         key_map[str(i)]['phases'].append(mat_name)
#
#                         file.write(line)
#
#                         C = material_dictionary[str(i)][mat_name]
#
#                         # IMPORTANT:
#                         # If C is a 6x6 stiffness matrix, use ANISOTROPIC, not ORTHOTROPIC.
#                         file.write('*Elastic, type=ANISOTROPIC\n')
#
#                         vals = [
#                             C[0,0],
#                             C[0,1], C[1,1],
#                             C[0,2], C[1,2], C[2,2],
#                             C[0,3], C[1,3], C[2,3], C[3,3],
#                             C[0,4], C[1,4], C[2,4], C[3,4], C[4,4],
#                             C[0,5], C[1,5], C[2,5], C[3,5], C[4,5], C[5,5],
#                         ]
#
#                         for a in range(0, len(vals), 8):
#                             file.write(', '.join('%.16g' % float(v) for v in vals[a:a+8]) + '\n')
#
#                         # Skip old material data until next keyword
#                         j += 1
#                         while j < len(data):
#                             s = data[j].strip()
#                             if s.startswith('*'):
#                                 break
#                             j += 1
#
#                         # If old next line is *Elastic, skip that block too
#                         if j < len(data) and data[j].strip().lower().startswith('*elastic'):
#                             j += 1
#                             while j < len(data):
#                                 s = data[j].strip()
#                                 if s.startswith('*'):
#                                     break
#                                 j += 1
#
#                         continue
#
#                     else:
#                         # Preserve material untouched
#                         file.write(line)
#                         j += 1
#                         continue
#
#                 file.write(line)
#                 j += 1
#
#         # Safety check
#         with open(new_name, 'r') as check_file:
#             txt = check_file.read()
#
#         if '*Step' not in txt and '*STEP' not in txt:
#             raise RuntimeError(f'Generated file has no *Step block: {new_name}')
#
#         if '*End Step' not in txt and '*END STEP' not in txt:
#             raise RuntimeError(f'Generated file has no *End Step block: {new_name}')

def solve_abaqus_input_files(samples, training_dataset_folder):
    # base_dir = Path(F_Training_data_generation + training_data_folder_id)
    # base_dir.mkdir(exist_ok=True)
    print('')
    extensions_to_delete = [
        ".com", ".prt", ".msg", ".sta", ".sim", ".res"
    ]
    import subprocess
    root = training_dataset_folder
    running = -1
    for root_dir, _, files in os.walk(root):
        for file in files:
            # if file.startswith('I_') and file.endswith(f'_{graph_id}.inp') and f'stage_{stage}' in file:
            if file.startswith('I_'):
                job = os.path.splitext(file)[0]
                # ----------------------------------------------------
                # Skip if ODB already exists
                # ----------------------------------------------------
                odb_path = os.path.join(root_dir, job + ".odb")
                if os.path.exists(odb_path):
                    print(f"\nSkipping {job} (ODB already exists)")
                    continue
                # ----------------------------------------------------
                running += 1
                print(f"\rRunning job: {job}     |    Completed={int(100*running/(samples))} %...", end ="")


                log_path = os.path.join(root_dir, f"{job}_run.log")
                with open(log_path, "w") as log:
                # with open(os.path.join(root_dir, f"{job}_run.log"), "w") as log:
                    result = subprocess.run(
                        f'abaqus job={job} input="{file}" interactive',
                        cwd=root_dir,
                        shell=True,
                        stdout=log,
                        stderr=log,
                        check=True
                    )
                    # ---- Delete unwanted files AFTER job finishes ----

                # if result.returncode != 0:
                #     raise RuntimeError(
                #         f"\nAbaqus system-level failure in job {job}. "
                #         f"Return code: {result.returncode}. Log: {log_path}"
                #     )
                #
                # if abaqus_job_failed(root_dir, job):
                #     raise RuntimeError(
                #         f"\nAbaqus analysis failed in job {job}. "
                #         f"Check: {log_path}, {job}.dat, {job}.msg, {job}.sta"
                #     )

                for ext in extensions_to_delete:
                    path = os.path.join(root_dir, job + ext)
                    if os.path.exists(path):
                        os.remove(path)
                

    print('')




def solve_abaqus_main_files(samples, training_dataset_folder):
    # base_dir = Path(F_Training_data_generation + training_data_folder_id)
    # base_dir.mkdir(exist_ok=True)
    print('')
    extensions_to_delete = [
        ".com", ".prt", ".msg", ".sta", ".sim", ".res"
    ]
    import subprocess
    root = training_dataset_folder / 'Meshes'
    running = -1
    for root_dir, _, files in os.walk(root):
        for file in files:
            # if file.startswith('I_') and file.endswith(f'_{graph_id}.inp') and f'stage_{stage}' in file:
            if file.startswith('Job_'):
                job = os.path.splitext(file)[0]
                running += 1
                print(f"\rRunning Main job: {job}     |    Completed={int(100*running/(samples))} %...", end ="")

                log_path = os.path.join(root_dir, f"{job}_run.log")
                with open(log_path, "w") as log:
                # with open(os.path.join(root_dir, f"{job}_run.log"), "w") as log:
                    result = subprocess.run(
                        f'abaqus job={job} input="{file}" interactive',
                        cwd=root_dir,
                        shell=True,
                        stdout=log,
                        stderr=log,
                        check=True
                    )
                    # ---- Delete unwanted files AFTER job finishes ----

                if result.returncode != 0:
                    raise RuntimeError(
                        f"\nAbaqus system-level failure in job {job}. "
                        f"Return code: {result.returncode}. Log: {log_path}"
                    )

                if abaqus_job_failed(root_dir, job):
                    raise RuntimeError(
                        f"\nAbaqus analysis failed in job {job}. "
                        f"Check: {log_path}, {job}.dat, {job}.msg, {job}.sta"
                    )

                for ext in extensions_to_delete:
                    path = os.path.join(root_dir, job + ext)
                    if os.path.exists(path):
                        os.remove(path)
                for ext in extensions_to_delete:
                    path = os.path.join(root_dir, job + ext)
                    if os.path.exists(path):
                        os.remove(path)

    print('')

def abaqus_job_failed(root_dir, job):
    files_to_check = [
        job + ".dat",
        # job + ".msg",
        # job + ".sta",
        # job + ".log",
    ]

    fatal_patterns = [
        "THE PROGRAM HAS DISCOVERED",
        "FATAL ERROR",
        "***ERROR",
        "EXECUTION IS TERMINATED",
        # "Abaqus Error",
        "Analysis Input File Processor exited with an error",
    ]

    success_patterns = [
        "ANALYSIS COMPLETE"
        "THE ANALYSIS HAS COMPLETED SUCCESSFULLY",
        "Abaqus JOB %s COMPLETED" % job,
    ]

    combined = ""

    for fname in files_to_check:
        path = os.path.join(root_dir, fname)
        if os.path.exists(path):
            with open(path, "r", errors="ignore") as f:
                combined += "\n" + f.read()

    upper = combined.upper()
    for pat in fatal_patterns:
        if pat.upper() in upper:
            return True

    # Optional stricter check:
    # if no success message is found, treat as failed
    # if not any(pat.upper() in upper for pat in success_patterns):
    #     return True

    return False


def create_FEAP_validation_files(rve_info, strain, mesh_folder, new_folder,imn_validation_folder, steps, test_mesh_size, IMN_material,stage, r,g_id, IMN):


    file_name_for_mesh = mesh_folder / f'gmsh_stage_{stage}_rve_{r}_mesh_{g_id}.inp'  # From gmsh in abaqus format
    file_name_for_FEAP_mesh = mesh_folder / f'val_IMN_stage_{stage}_rve_{r}_mesh_{g_id}'  # From abaqus to FEAP format
    material_identifiers = [name.rsplit(maxsplit=1) for name in IMN_material]
    convert_to_feap(file_name_for_mesh, file_name_for_FEAP_mesh,material_identifiers)

    write_feap_input(file_name_for_FEAP_mesh,new_folder,imn_validation_folder,rve_info['MATRIX']['size'],strain,steps,test_mesh_size,IMN_material,stage, r,g_id, IMN)
















