"""Reference stiffness factorization and normal compliance used during grasp setup."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def factor_reference_finger(reference, side, young, poisson):
    # At the undeformed reference the frozen QR stiffness is the standard
    # isotropic small-strain tetrahedral stiffness, with clamped DOFs removed.
    x = reference[side + "_X_m"].astype(np.float64)
    tet = reference[side + "_tetrahedra"]
    vertices = x[tet]
    edges = vertices[:, 1:] - vertices[:, :1]
    grad = np.linalg.inv(edges).transpose(0, 2, 1)
    grad = np.concatenate((-grad.sum(1, keepdims=True), grad), axis=1)
    volume = np.abs(np.linalg.det(edges)) / 6.
    mu = young / (2*(1+poisson))
    lam = young*poisson / ((1+poisson)*(1-2*poisson))
    block = (lam*np.einsum("eia,ejb->eiajb", grad, grad)
             + mu*np.einsum("eib,eja->eiajb", grad, grad)
             + mu*np.einsum("eij,ab->eiajb", grad @ grad.transpose(0,2,1), np.eye(3)))
    idx = (3*tet[:,:,None]+np.arange(3)).reshape(-1,12)
    rows, cols = np.broadcast_arrays(idx[:,:,None], idx[:,None,:])
    k = coo_matrix(((volume[:,None,None]*block.reshape(-1,12,12)).ravel(),
                    (rows.ravel(),cols.ravel())),shape=(x.size,x.size)).tocsc()
    free = np.ones(x.shape, bool)
    free[reference[side + "_constrained_indices"]] = False
    tri = reference[side + "_surface_triangles"]
    return x, tri, np.unique(tri), free, splu(k[free.ravel()][:,free.ravel()])


def normal_compliance(x, surf, free, lu, reference_point, normal):
    """Return a patch's normal displacement per unit load in reference coordinates."""
    distances = np.linalg.norm(x[surf] - reference_point.cpu().numpy(), axis=1)
    weights = np.where(distances <= .006, np.exp(-.5 * (distances / .002) ** 2), 0.)
    weights /= weights.sum()
    load = np.zeros_like(x)
    load[surf] = weights[:, None] * normal.cpu().numpy()
    free_load = load[free]
    return float(free_load @ lu.solve(free_load))
