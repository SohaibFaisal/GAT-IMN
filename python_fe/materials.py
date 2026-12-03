"""Small-strain isotropic materials and network equilibrium."""
from pathlib import Path
import numpy as np
from scipy.linalg import solve
if __package__:
    from .network_basis import load_network
else:
    from network_basis import load_network

# Internal engineering order: 11,22,33,12,13,23. Plastic strain is Mandel.
S = np.array([1.,1.,1.,2**-.5,2**-.5,2**-.5])
I = np.eye(6)
DEV = I.copy()
DEV[:3,:3] -= 1/3


class ConvergenceError(RuntimeError):
    pass


class Solid:
    def __init__(self, specification):
        self.law, E, nu, self.y0, self.yinf, self.beta, self.h = specification
        if E <= 0 or not -1 < nu < .5:
            raise ValueError(f"Invalid elastic constants E={E}, nu={nu}")
        if (self.law != 'elastic' and self.y0 <= 0
                or self.law == 'linear' and self.h < 0
                or self.law == 'voce' and (self.yinf < self.y0 or self.beta < 0)):
            raise ValueError("Invalid isotropic hardening constants")
        self.g = E/(2*(1+nu))
        self.vol = np.zeros((6,6))
        self.vol[:3,:3] = E/(3*(1-2*nu))
        self.Ce = self.vol + 2*self.g*DEV

    def initial(self, n):
        return np.zeros((n,7))

    def hardening(self, p):
        if self.law == "linear":
            return self.y0 + self.h*p, np.full_like(p,self.h)
        exp = np.exp(-self.beta*p)
        return self.yinf-(self.yinf-self.y0)*exp, self.beta*(self.yinf-self.y0)*exp

    def update(self, e, old):
        s = (e*S - old[:,:6]) @ self.Ce.T
        c = np.broadcast_to(self.Ce,(len(e),6,6)).copy()
        trial = old.copy()
        if self.law != "elastic":
            dev = s @ DEV
            q = np.sqrt(1.5*np.sum(dev**2,axis=1))
            p = old[:,6]
            active = q > self.hardening(p)[0] + 1e-12*np.maximum(1,q)
            q, p = q[active], p[active]
            if len(q):
                dg = np.zeros_like(q)
                for _ in range(50):
                    Y,H = self.hardening(p+dg)
                    r = q-3*self.g*dg-Y
                    if np.all(abs(r)<=1e-12*np.maximum(1,q)):
                        break
                    dg += r/(3*self.g+H)
                else:
                    raise ConvergenceError("J2 return map did not converge")
                n = 1.5*dev[active]/q[:,None]
                s[active] -= (2*self.g*dg)[:,None]*n
                trial[active,:6] += dg[:,None]*n
                trial[active,6] += dg
                t = 4*self.g**2*(dg/q-1/(3*self.g+H))
                c[active] = (self.vol + (2*self.g*(1-3*self.g*dg/q))[:,None,None]*DEV
                             + t[:,None,None]*n[:,:,None]*n[:,None,:])
        return s*S, c*S[:,None]*S[None,:], trial


class Network:
    def __init__(self, spec, directory, order):
        phases = [spec["phases"][i] for i in sorted(spec["phases"])]
        files = Path(directory)
        meta = files / "dmn_meta_0.npz"
        # FEAP phase cards are numbered. Match leaf slots by card order.
        names = list(range(len(phases)))
        if spec["kind"] == "dmn" and meta.is_file():
            with np.load(meta, allow_pickle=False) as data:
                names = list(data["phases"])
            if len(names) != len(phases):
                raise ValueError("DMN metadata phase count differs from the deck")
        self.w,self.D,self.phase = load_network(spec["kind"].upper(),files,names,order)
        if set(self.phase) != set(range(len(phases))):
            raise ValueError("A deck phase has no positive-weight network node")
        self.groups = [(np.flatnonzero(self.phase==i), Solid(p)) for i,p in enumerate(phases)]
        self.nmodes = self.D.shape[-1]
        self.width = len(self.w)*7 + self.nmodes
        self.G = self.D.reshape(len(self.w)*6,self.nmodes)

    def initial(self,n):
        return np.zeros((n,self.width))

    def point(self,e,old):
        h = old[:7*len(self.w)].reshape(-1,7)
        a = old[7*len(self.w):].copy()

        def evaluate(z):
            strains = e + np.einsum("nik,k->ni",self.D,z)
            s = np.empty((len(h),6))
            c = np.empty((len(h),6,6))
            t = np.empty_like(h)
            for ids, law in self.groups:
                s[ids],c[ids],t[ids] = law.update(strains[ids],h[ids])
            r = self.G.T @ (self.w[:,None]*s).ravel()
            return s,c,t,r

        s,c,t,r = evaluate(a)
        for _ in range(50):
            norm = np.max(abs(r),initial=0)
            if norm <= 1e-10*max(1.,np.max(abs(s)),np.max(abs(c))*np.max(abs(e))):
                break
            cD = (self.w[:,None,None]*(c@self.D)).reshape(self.G.shape)
            try:
                da = solve(self.G.T@cD,-r,assume_a="sym")
            except np.linalg.LinAlgError as error:
                raise ConvergenceError("Singular network tangent") from error
            for cut in range(14):
                candidate = a + da*2.**(-cut)
                sn,cn,tn,rn = evaluate(candidate)
                if np.max(abs(rn)) < norm:
                    a,s,c,t,r = candidate,sn,cn,tn,rn
                    break
            else:
                raise ConvergenceError("Network line search failed")
        else:
            raise ConvergenceError("Network equilibrium did not converge")
        C = np.einsum("n,nij->ij",self.w,c)
        if self.nmodes:
            cD = (self.w[:,None,None]*(c@self.D)).reshape(self.G.shape)
            M = cD.reshape(len(self.w),6,-1).sum(axis=0)
            try:
                C -= M@solve(self.G.T@cD,M.T,assume_a="sym")
            except np.linalg.LinAlgError as error:
                raise ConvergenceError("Singular condensed network tangent") from error
        return self.w@s, .5*(C+C.T), np.r_[t.ravel(),a]

    def update(self,e,old):
        if np.all(e==e[0]) and np.all(old==old[0]):
            return tuple(np.broadcast_to(x,(len(e),*x.shape)) for x in self.point(e[0],old[0]))
        return tuple(np.stack(x) for x in zip(*(self.point(ei,hi) for ei,hi in zip(e,old))))
