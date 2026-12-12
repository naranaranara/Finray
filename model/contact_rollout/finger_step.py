"""Batched free and loaded 10 ms finger steps."""
import json
import numpy as np
import torch
from pgr.physics.corotated import _qr_frame
from pgr.physics.contact_balance import DeformableStep, SphereStep
from pgr.physics.sofa_free_motion import FreeMotionSystem


class BatchStep:
    def __init__(self,side,batch,device,folder):
        self.device=device
        self.batch=batch
        src=np.load(folder/'source_metadata/reference.npz')
        cfg=json.loads((folder/'source_metadata/common_config.json').read_bytes())
        mat=cfg['effective_sofa_model']
        x=torch.tensor(src[side+'_X_m'])
        t=torch.tensor(src[side+'_tetrahedra'],dtype=torch.long)
        fixed=torch.zeros_like(x,dtype=torch.bool)
        fixed[src[side+'_constrained_indices'].astype(int)]=True
        zeros=torch.zeros_like(x)
        z=zeros[0]
        # Reference is used only to precondition PCG. Every operator/force below uses its own current state.
        d=DeformableStep(x,t,x,zeros,fixed,zeros,cfg['material_density_kg_m3'],mat['young_pa'],mat['poisson'],zeros)
        sys0=FreeMotionSystem(d,SphereStep(z,torch.eye(3,dtype=z.dtype),z,z,.001,.015,z,z),z,.01)
        self.fixed=fixed[:,0].to(device)
        self.x=x.to(device)
        self.t=t.to(device)
        self.mass=sys0.nodal_mass.to(device)
        self.free=torch.tensor(sys0.free,device=device)
        self.count=len(x)
        self.q=self.x.expand(batch,-1,-1).clone()
        self.v=torch.zeros_like(self.q)
        self.eye=torch.eye(3,device=device,dtype=x.dtype)
        self.mask=self.x.new_tensor([[0,0,0],[1,0,0],[1,1,0],[1,1,1]])
        rest=self.x[self.t]
        Q=_qr_frame(rest)
        self.rest=((rest-rest[:,:1])@Q.transpose(-1,-2))*self.mask
        inv=torch.linalg.inv(self.rest[:,1:].transpose(-1,-2))
        self.grad=torch.cat((-inv.sum(1,keepdim=True),inv),1)
        vol=torch.linalg.det((rest[:,1:]-rest[:,:1]).transpose(-1,-2))/6
        self.vol=vol[:,None,None]
        E,nu=mat['young_pa'],mat['poisson']
        self.mu=E/(2*(1+nu))
        self.lam=E*nu/((1+nu)*(1-2*nu))
        self.preconditioner(sys0.Aff)
        self.sparse_plan(t.numpy())

    def sparse_plan(self,t):
        N=self.count
        keys=t[:,:,None]*N+t[:,None,:]
        edges,slots=np.unique(keys.ravel(),return_inverse=True)
        rows,cols=np.divmod(edges,N)
        self.slots=torch.tensor(slots.reshape(-1,16),device=self.device)
        self.nedges=len(edges)
        k=((3*rows[:,None,None]+np.arange(3)[None,:,None])*(3*N)
           +3*cols[:,None,None]+np.arange(3)[None,None,:]).ravel()
        order=np.argsort(k)
        rr,cc=np.divmod(k[order],3*N)
        self.csr_order=torch.tensor(order,device=self.device)
        self.col=torch.tensor((cc.astype('i4')[None,:]+np.arange(self.batch,dtype='i4')[:,None]*(3*N)).ravel(),device=self.device)
        ptr=np.r_[0,np.cumsum(np.tile(np.bincount(rr,minlength=3*N),self.batch))].astype('i4')
        self.ptr=torch.tensor(ptr,device=self.device)

    def sparse_K(self,grad):
        V=self.vol.reshape(-1,1,1,1,1)
        values=grad.new_zeros(self.batch,self.nedges,9)
        for start in range(0,len(self.t),2048):
            stop=min(start+2048,len(self.t))
            g=grad[:,start:stop]
            outer=g[:,:,:,None,:,None]*g[:,:,None,:,None,:]
            dot=(g@g.transpose(-1,-2))[...,None,None]
            block=V[start:stop]*(self.lam*outer+self.mu*(outer.transpose(-1,-2)+dot*self.eye))
            values.index_add_(1,self.slots[start:stop].reshape(-1),block.reshape(self.batch,-1,9))
        dim=self.batch*3*self.count
        vals=values.reshape(self.batch,-1).index_select(1,self.csr_order).reshape(-1)
        return torch.sparse_csr_tensor(self.ptr,self.col,vals,size=(dim,dim),device=self.device)

    def preconditioner(self,A):
        # Exact inverse of a block-tridiagonal reference matrix by odd/even elimination.
        # RCM localizes fill; reduced systems and right-hand-side operators are reused.
        from scipy.sparse.csgraph import reverse_cuthill_mckee
        from scipy import sparse
        node=A[::3,::3].tocsr()
        perm=reverse_cuthill_mckee(node,symmetric_mode=True).astype(int)
        order=(perm[:,None]*3+np.arange(3)).ravel()
        m=A[order][:,order].tocsr()
        ii,jj=m.nonzero()
        width=int(np.max(abs(ii-jj)))+1
        self.order=self.free[torch.tensor(order,device=self.device)]
        self.width=width
        n=(len(order)+width-1)//width
        self.padded=n*width
        diag=[]; upper=[]
        for i in range(n):
            sl=slice(i*width,(i+1)*width)
            v=m[sl,sl].toarray()
            b=np.eye(width); b[:len(v),:len(v)]=v
            diag.append(b)
            off=m[sl,slice((i+1)*width,(i+2)*width)].toarray()
            b=np.zeros((width,width)); b[:off.shape[0],:off.shape[1]]=off
            upper.append(b)
        D=torch.tensor(np.stack(diag),device=self.device)
        U=torch.tensor(np.stack(upper),device=self.device)
        self.levels=[]
        while len(D)>1:
            n=len(D)
            odd=D[1::2]
            inv=torch.cholesky_inverse(torch.linalg.cholesky(odd))
            left=U[:n-1:2]
            right=U[1::2]
            l=left@inv
            r=right.transpose(1,2)@inv
            dn=D[::2].clone()
            dn[:len(l)]-=l@left.transpose(1,2)
            dn[1:]-=(r@right)[:len(dn)-1]
            un=torch.zeros_like(dn)
            un[:len(l)]=-l@right
            self.levels.append((inv.float(),l.float(),r.float(),n))
            D=(dn+dn.transpose(1,2))*.5
            U=un
        self.root=torch.cholesky_inverse(torch.linalg.cholesky(D)).float()

    def precond(self,b):
        src=b.reshape(self.batch,-1)[:,self.order].T
        rhs=torch.nn.functional.pad(src.float(),(0,0,0,self.padded-len(self.order))).reshape(-1,self.width,self.batch)
        history=[]
        for inv,l,r,n in self.levels:
            odd=rhs[1::2]
            even=rhs[::2].clone()
            history.append(inv@odd)
            even[:len(l)]-=l@odd
            even[1:]-=(r@odd)[:len(even)-1]
            rhs=even
        sol=self.root@rhs
        for (_,l,r,n),z in zip(reversed(self.levels),reversed(history)):
            odd=z-l.transpose(1,2)@sol[:len(l)]
            nr=len(sol)-1
            odd[:nr]-=r[:nr].transpose(1,2)@sol[1:]
            joined=sol.new_empty(n,self.width,self.batch)
            joined[::2]=sol
            joined[1::2]=odd
            sol=joined
        ret=torch.zeros_like(b).reshape(self.batch,-1)
        ret[:,self.order]=sol.reshape(self.padded,self.batch)[:len(self.order)].T.double()
        return ret.reshape_as(b)

    def internal(self):
        v=self.q[:,self.t]
        R=_qr_frame(v.reshape(-1,4,3)).reshape(self.batch,-1,3,3)
        local=((v-v[:,:,:1])@R.transpose(-1,-2))*self.mask
        grad=self.grad@R
        u=(local-self.rest)@R
        return grad,-self.elastic(u,grad)

    def elastic(self,u,grad):
        # Batched element scatter. Equivalent to the frozen QR K of the CPU reference.
        jac=u.transpose(-1,-2)@grad
        s=self.mu*(jac+jac.transpose(-1,-2))
        trace=jac.diagonal(dim1=-2,dim2=-1).sum(-1)
        s=s+self.lam*trace[...,None,None]*self.eye
        nodal=self.vol*(grad@s)
        out=torch.zeros_like(self.q)
        out.index_add_(1,self.t.reshape(-1),nodal.reshape(self.batch,-1,3))
        return out

    def linearize(self):
        grad,internal=self.internal()
        return self.sparse_K(grad),internal

    def advance(self,f,gravity,command,clamp_v,*,operator=None):
        K,internal=self.linearize() if operator is None else operator
        def stiffness(x):
            return (K@x.reshape(-1,1)).reshape_as(x)
        # Solve directly for free velocities. Previous prescribed velocities enter the off-diagonal block.
        vc=torch.zeros_like(self.v)
        vc[:,self.fixed]=self.v[:,self.fixed]
        b=self.mass[None,:,None]*self.v+.01*(internal+f+self.mass[None,:,None]*gravity[:,None])
        b-=.0001*stiffness(vc)
        b[:,self.fixed]=0
        def apply(v):
            a=self.mass[None,:,None]*v+.0001*stiffness(v)
            a[:,self.fixed]=0
            return a
        v=self.v.clone()
        v[:,self.fixed]=0
        residual=b-apply(v)
        rhsmax=b.abs().flatten(1).amax(1)
        tol=2e-14+1e-10*rhsmax
        z=self.precond(residual)
        p=z.clone()
        rz=(residual*z).sum((1,2))
        for iteration in range(140):
            active=residual.abs().flatten(1).amax(1)>tol
            if not active.any():
                break
            ap=apply(p)
            alpha=torch.where(active,rz/(p*ap).sum((1,2)),0.)[:,None,None]
            v+=alpha*p
            residual-=alpha*ap
            z=self.precond(residual)
            next_rz=(residual*z).sum((1,2))
            beta=torch.where(active,next_rz/rz,0.)[:,None,None]
            p=z+beta*p
            rz=next_rz
        else:
            raise RuntimeError(('unconverged',residual.abs().max().item()))
        defect=(apply(v)-b).abs().flatten(1).amax(1)
        if not torch.all(defect<=1.1*tol):
            raise RuntimeError(('failed residual',defect.max().item()))
        self.q+=.01*v
        self.v=v
        self.q[:,self.fixed]=self.x[self.fixed]+command[:,None,:]
        self.v[:,self.fixed]=clamp_v[:,None,:]
        return iteration
