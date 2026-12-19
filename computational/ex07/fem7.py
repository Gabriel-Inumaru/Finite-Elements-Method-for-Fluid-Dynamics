"""Elementos finitos P1 em triângulos "do zero" (Exercício 7).

O Firedrake é usado apenas para gerar a malha e extrair coordenadas e conectividade
(`mesh_arrays`). Quadratura, funções de base, matrizes locais, montagem esparsa,
condições de contorno e cálculo de erros são implementados aqui com NumPy/SciPy.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ----------------------------------------------------------------------------
# Quadratura no triângulo de referência K^ = {(xi, eta): xi, eta >= 0, xi + eta <= 1}
# (pesos normalizados para somar 1; multiplicar pela área do elemento)
# ----------------------------------------------------------------------------
def _sym3(a, b, w):
    return [((b, b), w), ((a, b), w), ((b, a), w)]


def quadrature(degree):
    """Regras de Strang–Fix / Dunavant exatas até o grau pedido (1, 2 ou 5)."""
    if degree <= 1:
        pts = [((1 / 3, 1 / 3), 1.0)]
    elif degree == 2:
        pts = [((1 / 6, 1 / 6), 1 / 3), ((2 / 3, 1 / 6), 1 / 3), ((1 / 6, 2 / 3), 1 / 3)]
    else:  # grau 5, 7 pontos (Dunavant)
        pts = [((1 / 3, 1 / 3), 0.225)]
        pts += _sym3(0.059715871789770, 0.470142064105115, 0.132394152788506)
        pts += _sym3(0.797426985353087, 0.101286507323456, 0.125939180544827)
    X = np.array([p for p, _ in pts])
    W = np.array([w for _, w in pts])
    return X, W


# Funções de base P1 no elemento de referência e seus gradientes (constantes)
def phi_ref(X):
    xi, eta = X[:, 0], X[:, 1]
    return np.stack([1 - xi - eta, xi, eta], axis=1)          # (nq, 3)


DPHI_REF = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])    # (3, 2)


# ----------------------------------------------------------------------------
# Malha: somente coordenadas e conectividade vêm do Firedrake
# ----------------------------------------------------------------------------
def mesh_arrays(N):
    import firedrake as fd
    m = fd.UnitSquareMesh(N, N)
    coords = m.coordinates.dat.data_ro.copy()
    cells = m.coordinates.function_space().cell_node_map().values.copy()
    return coords, cells


class P1Mesh:
    def __init__(self, coords, cells):
        self.x = coords
        self.cells = cells
        self.nv, self.ne = len(coords), len(cells)
        v0, v1, v2 = (coords[cells[:, i]] for i in range(3))
        # mapa afim F(xi) = v0 + B xi,  B = [v1-v0, v2-v0]
        self.B = np.stack([v1 - v0, v2 - v0], axis=2)          # (ne, 2, 2)
        self.detB = np.linalg.det(self.B)
        self.area = 0.5 * np.abs(self.detB)
        BinvT = np.linalg.inv(self.B).transpose(0, 2, 1)
        self.dphi = np.einsum("eij,kj->eki", BinvT, DPHI_REF)  # (ne, 3, 2) gradientes físicos
        self.v0 = v0
        # tamanho h = maior aresta de cada triângulo
        e = [np.linalg.norm(a - b, axis=1) for a, b in ((v0, v1), (v1, v2), (v2, v0))]
        self.h = np.max(np.stack(e, 1), 1)

    def qpoints(self, degree):
        X, W = quadrature(degree)
        xq = self.v0[:, None, :] + np.einsum("eij,qj->eqi", self.B, X)   # (ne, nq, 2)
        wq = W[None, :] * self.area[:, None]                              # (ne, nq)
        return X, xq, wq

    def boundary_nodes(self, side, tol=1e-12):
        x, y = self.x[:, 0], self.x[:, 1]
        sel = {"left": np.isclose(x, 0, atol=tol), "right": np.isclose(x, 1, atol=tol),
               "bottom": np.isclose(y, 0, atol=tol), "top": np.isclose(y, 1, atol=tol)}[side]
        return np.where(sel)[0]


# ----------------------------------------------------------------------------
# Montagem
# ----------------------------------------------------------------------------
def local_matrices(M, mu=None, sigma=None, f=None, qdeg=5):
    """Matrizes locais (ne,3,3) de rigidez com mu(x), de massa com sigma(x), e vetor local (ne,3) de f.

    mu, sigma, f: funções vetorizadas de (x, y) -> valores, ou None."""
    X, xq, wq = M.qpoints(qdeg)
    phi = phi_ref(X)                                             # (nq, 3)
    out = {}
    if mu is not None:
        muq = mu(xq[..., 0], xq[..., 1])                         # (ne, nq)
        G = np.einsum("eia,eja->eij", M.dphi, M.dphi)            # grad phi_i . grad phi_j
        out["K"] = G * (muq * wq).sum(1)[:, None, None]
    if sigma is not None:
        sq = sigma(xq[..., 0], xq[..., 1])
        out["M"] = np.einsum("eq,qi,qj->eij", sq * wq, phi, phi)
    if f is not None:
        fq = f(xq[..., 0], xq[..., 1])
        out["F"] = np.einsum("eq,qi->ei", fq * wq, phi)
    return out


def assemble_matrix(Ae, dofmap, ndof):
    """Soma das matrizes locais (ne,n,n) numa matriz esparsa CSR global."""
    ne, n, _ = Ae.shape
    rows = np.repeat(dofmap, n, axis=1).ravel()
    cols = np.tile(dofmap, (1, n)).ravel()
    return sp.coo_matrix((Ae.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()


def assemble_vector(Fe, dofmap, ndof):
    return np.bincount(dofmap.ravel(), weights=Fe.ravel(), minlength=ndof)


def apply_dirichlet(A, b, nodes, values):
    """Impõe u[nodes] = values por eliminação (levantamento) mantendo a simetria."""
    u = np.zeros(A.shape[0])
    u[nodes] = values
    b = b - A @ u
    free = np.ones(A.shape[0], bool)
    free[nodes] = False
    return free, u, b


def solve_linear(A, b, free=None, u0=None):
    if free is None:
        return spla.spsolve(A.tocsc(), b)
    u = u0.copy()
    Aff = A[free][:, free]
    u[free] = spla.spsolve(Aff.tocsc(), b[free])
    return u


# ----------------------------------------------------------------------------
# Projeções
# ----------------------------------------------------------------------------
def project_L2_CG(M, u, qdeg=5):
    loc = local_matrices(M, sigma=lambda x, y: np.ones_like(x), f=u, qdeg=qdeg)
    A = assemble_matrix(loc["M"], M.cells, M.nv)
    b = assemble_vector(loc["F"], M.cells, M.nv)
    return solve_linear(A, b)


def project_L2_DG(M, u, qdeg=5):
    """P1 descontínuo: cada elemento tem seus 3 GL (dofmap = 3e, 3e+1, 3e+2)."""
    loc = local_matrices(M, sigma=lambda x, y: np.ones_like(x), f=u, qdeg=qdeg)
    dofmap = np.arange(3 * M.ne).reshape(M.ne, 3)
    A = assemble_matrix(loc["M"], dofmap, 3 * M.ne)            # bloco-diagonal
    b = assemble_vector(loc["F"], dofmap, 3 * M.ne)
    return solve_linear(A, b).reshape(M.ne, 3)


def project_H1_CG(M, u, gradu, qdeg=5):
    one = lambda x, y: np.ones_like(x)
    loc = local_matrices(M, mu=one, sigma=one, f=u, qdeg=qdeg)
    A = assemble_matrix(loc["K"] + loc["M"], M.cells, M.nv)
    # lado direito: (u, v) + (grad u, grad v)
    X, xq, wq = M.qpoints(qdeg)
    gx, gy = gradu(xq[..., 0], xq[..., 1])
    Fg = np.einsum("eq,eqa->ea", wq, np.stack([gx, gy], -1))            # int_K grad u (ne, 2)
    Fg = np.einsum("ea,eia->ei", Fg, M.dphi)
    b = assemble_vector(loc["F"] + Fg, M.cells, M.nv)
    return solve_linear(A, b)


# ----------------------------------------------------------------------------
# Erros (quadratura de grau 5)
# ----------------------------------------------------------------------------
def errors(M, uh, u, gradu=None, dg=False, qdeg=5):
    """||u-uh||_L2 e |u-uh|_H1 (seminorma), uh nodal (CG: (nv,), DG: (ne,3))."""
    X, xq, wq = M.qpoints(qdeg)
    phi = phi_ref(X)
    U = uh if dg else uh[M.cells]                                # (ne, 3)
    uhq = U @ phi.T                                               # (ne, nq)
    eL2 = np.sqrt(np.sum(wq * (u(xq[..., 0], xq[..., 1]) - uhq) ** 2))
    eH1 = None
    if gradu is not None:
        guh = np.einsum("ei,eia->ea", U, M.dphi)                  # gradiente constante por elemento
        gx, gy = gradu(xq[..., 0], xq[..., 1])
        eH1 = np.sqrt(np.sum(wq * ((gx - guh[:, None, 0]) ** 2 + (gy - guh[:, None, 1]) ** 2)))
    return eL2, eH1


# ----------------------------------------------------------------------------
# Problema de difusão-reação  -div(mu grad u) + sigma u = f
# ----------------------------------------------------------------------------
def solve_diffusion_reaction(M, mu, sigma, f, dirichlet=None, qdeg=5):
    """dirichlet: lista de (lado, g(x, y)); lados não listados recebem Neumann homogêneo."""
    loc = local_matrices(M, mu=mu, sigma=sigma, f=f, qdeg=qdeg)
    A = assemble_matrix(loc["K"] + loc["M"], M.cells, M.nv)
    b = assemble_vector(loc["F"], M.cells, M.nv)
    if not dirichlet:
        return solve_linear(A, b)
    vals = {}
    for side, g in dirichlet:
        for n in M.boundary_nodes(side):
            vals[n] = g(M.x[n, 0], M.x[n, 1])
    nodes = np.array(sorted(vals))
    free, u0, b = apply_dirichlet(A, b, nodes, np.array([vals[n] for n in nodes]))
    return solve_linear(A, b, free, u0)
