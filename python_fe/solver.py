"""Sparse displacement FEM and integration-point homogenization."""
import itertools
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, bsr_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.spatial import cKDTree
import warnings

if __package__:
    from .materials import Solid, Network, ConvergenceError
else:
    from materials import Solid, Network, ConvergenceError

SIGNS = np.array(list(itertools.product((-1.,1.),repeat=3)))[[0,4,6,2,1,5,7,3]]
GAUSS = SIGNS / np.sqrt(3.)


def brick_grad(point):
    v = 1 + SIGNS*point
    return SIGNS*np.column_stack((v[:,1]*v[:,2],v[:,0]*v[:,2],v[:,0]*v[:,1]))/8


def integration_points(xyz, elements):
    for material, conn in elements:
        x = xyz[conn]
        gradients = [np.vstack((-np.ones(3),np.eye(3)))] if len(conn)==4 else map(brick_grad,GAUSS)
        for dN in gradients:
            J = x.T@dN
            det = np.linalg.det(J)
            if abs(det) <= 1e-14*np.prod(np.linalg.norm(J,axis=0)) or (len(conn)==8 and det<=0):
                raise ValueError(f"Degenerate or inverted element at nodes {conn}")
            g = dN@np.linalg.inv(J)
            B = np.zeros((6,3*len(conn)))
            for k in range(3):
                B[k,k::3] = g[:,k]
            for k,(i,j) in enumerate(((0,1),(0,2),(1,2)),3):
                B[k,i::3],B[k,j::3] = g[:,j],g[:,i]
            yield material,np.ravel(3*np.array(conn)[:,None]+np.arange(3)),B,abs(det)/(6 if len(conn)==4 else 1)


def constraints(model,tolerance):
    xyz = model.xyz
    n = len(xyz)
    mn, mx = xyz.min(axis=0),xyz.max(axis=0)
    lengths = mx-mn
    tol = tolerance*lengths.max()
    master = np.arange(n)
    if model.gradient is not None:
        if np.any(lengths<=2*tol):
            raise ValueError("Periodic cell must have three positive dimensions")
        high = abs(xyz-mx)<=tol
        primary = np.flatnonzero(~high.any(axis=1))
        tree = cKDTree(xyz[primary])
        for node in np.flatnonzero(high.any(axis=1)):
            target = xyz[node]-high[node]*lengths
            matches = tree.query_ball_point(target,tol)
            if len(matches)!=1:
                raise ValueError(f"No unique periodic partner for node at {xyz[node]}")
            master[node] = primary[matches[0]]
    keys = 3*master[:,None]+np.arange(3)
    prescribed = {}
    targets, force = [],np.zeros((n,3))

    def set_target(key,v):
        if key in prescribed and not np.isclose(prescribed[key],v,rtol=0,atol=1e-12):
            raise ValueError("Conflicting displacement conditions on a periodic class")
        prescribed[key] = v

    for kind,axis,coord,vec in model.faces:
        used = np.flatnonzero(abs(xyz[:,axis]-coord)<=tol)
        if not len(used):
            raise ValueError(f"No nodes on selected face {axis+1}={coord}")
        for node in used:
            for j,v in enumerate(vec):
                if kind=="ebou" and v:
                    set_target(keys[node,j],0.)
                elif kind=="edis":
                    targets.append((node,j,v))
    for kind,label,vec in model.nodal:
        node = model.labels[label]
        for j,v in enumerate(vec):
            if kind=="boun" and v:
                set_target(keys[node,j],0.)
            elif kind=="disp":
                targets.append((node,j,v))
            elif kind=="forc":
                force[node,j] += v
    # FEAP stores DISP separately from BOUN. Apply prescribed values where a
    # flag already exists; without any flags these cards prescribe all slots.
    flags = set(prescribed)
    nonzero = {}
    for node,j,v in targets:
        key = keys[node,j]
        if v:
            if key in nonzero and not np.isclose(nonzero[key],v,rtol=0,atol=1e-12):
                raise ValueError("Conflicting displacement conditions on a periodic class")
            nonzero[key] = v
        elif not flags:
            prescribed[key] = 0.
    prescribed.update(nonzero)
    if model.gradient is not None:
        # A gauge for any translation still left free after the face constraints.
        anchor = np.argmin(np.linalg.norm(xyz-mn,axis=1))
        for j in range(3):
            if not any(k%3==j for k in prescribed):
                set_target(keys[anchor,j],0.)
    roots = sorted(set(keys.ravel())-set(prescribed))
    indices = {k:i for i,k in enumerate(roots)}
    free = np.array([indices.get(k,-1) for k in keys.ravel()])
    offset = np.array([prescribed.get(k,0.) for k in keys.ravel()])
    reduced_force = np.zeros(len(roots))
    active = free>=0
    np.add.at(reduced_force,free[active],force.ravel()[active])
    return free,offset,reduced_force


class FEM:
    def __init__(self,model,network_paths,order="abaqus",tolerance=1e-7):
        self.model = model
        free,offset,self.force = constraints(model,tolerance)
        self.nfree = len(self.force)
        gids, weights, shifts = [],[],[]
        rows,cols,data = [],[],[]
        macro = np.zeros(6)
        if model.gradient is not None:
            H = model.gradient
            macro = np.r_[np.diag(H),H[0,1]+H[1,0],H[0,2]+H[2,0],H[1,2]+H[2,1]]
        for k,(mid,dofs,B,w) in enumerate(integration_points(model.xyz,model.elements)):
            indices = free[dofs]
            mask = indices>=0
            rows.extend(np.repeat(6*k+np.arange(6),np.sum(mask)))
            cols.extend(np.tile(indices[mask],6))
            data.extend(B[:,mask].ravel())
            gids.append(mid)
            weights.append(w)
            shifts.append(B@offset[dofs]+macro)
        self.w = np.array(weights)
        self.base = np.array(shifts)
        self.B = coo_matrix((data,(rows,cols)),shape=(6*len(weights),self.nfree)).tocsr()
        self.groups = []
        gids = np.array(gids)
        for mid in sorted(set(gids)):
            spec = model.materials[mid]
            ids = np.flatnonzero(gids==mid)
            if spec["kind"]=="solid":
                material = Solid(spec["phases"][1])
            else:
                given = network_paths.get(spec["kind"])
                if given is None:
                    deck = network_paths["deck"]
                    root = Path(f"Validation{spec['export_id']:04d}")
                    cwd = Path.cwd()
                    guesses = [deck.parent, deck.parent/root, cwd/root,
                               cwd/"IMN_validation"/root, deck.parent.parent]
                    marker = "D_0.bin" if spec["kind"]=="imn" else "dmn_w_bottom.bin"
                    given = next((p for p in guesses if (p/marker).is_file()),None)
                    if given is None:
                        raise ValueError(f"Missing network {spec['export_id']}: pass --{spec['kind']}-dir")
                material = Network(spec,given,order)
            self.groups.append((ids,material))

    def evaluate(self,q,h,load):
        strain = (self.B@q).reshape(-1,6) + load*self.base
        s = np.empty_like(strain)
        c = np.empty((len(strain),6,6))
        trial = []
        for (ids,law),old in zip(self.groups,h):
            s[ids],c[ids],new = law.update(strain[ids],old)
            trial.append(new)
        r = self.B.T@(self.w[:,None]*s).ravel()-load*self.force
        return s,c,trial,r

    def step(self,q,h,load,rtol,atol,maxiter):
        # A homogeneous network under periodic affine deformation has q=0.
        # Try it explicitly to avoid repeating the same local solve at each point.
        if len(self.groups)==1 and isinstance(self.groups[0][1],Network) and self.model.gradient is not None:
            q = np.zeros_like(q)
        s,c,trial,r = self.evaluate(q,h,load)
        norm = np.max(abs(r),initial=0.)
        scale = max(norm,np.max(abs(load*self.force),initial=0.))
        tol = atol+rtol*scale
        for _ in range(maxiter):
            if norm<=tol:
                return q,trial,self.w@s/self.w.sum()
            blocks = bsr_matrix((c*self.w[:,None,None],np.arange(len(c)),np.arange(len(c)+1)),
                                shape=(6*len(c),6*len(c)))
            K = (self.B.T @ blocks @ self.B).tocsc()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error",MatrixRankWarning)
                    dq = spsolve(K,-r)
            except MatrixRankWarning as error:
                raise ConvergenceError("Singular stiffness. Check supports and connectivity.") from error
            if not np.all(np.isfinite(dq)):
                raise ConvergenceError("Nonfinite equilibrium correction")
            for cut in range(13):
                candidate = q + dq*2.**(-cut)
                try:
                    sn,cn,tn,rn = self.evaluate(candidate,h,load)
                except ConvergenceError:
                    continue
                new = np.max(abs(rn),initial=0.)
                if new<norm or new<=tol:
                    q,s,c,trial,r,norm = candidate,sn,cn,tn,rn,new
                    break
            else:
                raise ConvergenceError(f"Global line search failed, residual {norm:.6g}")
        if norm <= tol:
            return q,trial,self.w@s/self.w.sum()
        raise ConvergenceError(f"Global equilibrium failed, residual {norm:.6g}")

    def solve(self,rtol=1e-8,atol=1e-9,maxiter=35,maxcuts=8):
        q = np.zeros(self.nfree)
        hist = [law.initial(len(ids)) for ids,law in self.groups]
        t,x = self.model.curve.T

        def advance(start,end,q,h,remaining):
            try:
                return self.step(q,h,np.interp(end,t,x),rtol,atol,maxiter)
            except ConvergenceError as error:
                if not remaining:
                    raise ConvergenceError(f"At time {end:.9g}: {error}") from error
                mid = (start+end)/2
                qm,hm,_ = advance(start,mid,q,h,remaining-1)
                return advance(mid,end,qm,hm,remaining-1)

        # Honor load-path vertices between reported increments during unloading.
        q,hist,s = self.step(q,hist,np.interp(0,t,x),rtol,atol,maxiter)
        if self.model.initial:
            yield 0.,s[[0,1,2,3,5,4]]
        prev = 0.
        for end in self.model.times[1:]:
            nodes = t[(t>prev)&(t<end)]
            for target in (*nodes,end):
                q,hist,s = advance(prev,target,q,hist,maxcuts)
                prev = target
            yield end,s[[0,1,2,3,5,4]]
