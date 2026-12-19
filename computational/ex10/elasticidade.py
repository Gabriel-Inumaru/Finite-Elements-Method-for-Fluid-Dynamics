"""Exercício 10, itens 1-3: elasticidade (Navier) quase incompressível. Também calcula a malha deformada e a inf-sup discreta.

Os dados do problema (carga, marcadores) são os de `solve_stokes.py`.

Malha: fd.UnitSquareMesh / RectangleMesh, marcadores 1 = esquerda, 2 = direita, 3 = baixo, 4 = cima.
"""
import numpy as np
import firedrake as fd
from solve_stokes import ProblemData, tags

LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
BOTTOM, TOP = tags['Bottom'], tags['Top']


def eps(u):
    return fd.sym(fd.grad(u))


def solve_elasticity(mesh, lam, degree=1, mu=1.0):
    V = fd.VectorFunctionSpace(mesh, "CG", degree)
    u, v = fd.TrialFunction(V), fd.TestFunction(V)
    a = (2 * fd.Constant(mu) * fd.inner(eps(u), eps(v)) + fd.Constant(lam) * fd.div(u) * fd.div(v)) * fd.dx
    L = fd.dot(ProblemData(mesh)[1], v) * fd.ds(TOP, degree=8)
    uh = fd.Function(V, name="u")
    fd.solve(a == L, uh, bcs=fd.DirichletBC(V, fd.Constant((0.0, 0.0)), BOTTOM), solver_parameters=LU)
    p = fd.Function(fd.FunctionSpace(mesh, "DG", 0), name="p_lambda")
    p.project(-fd.Constant(lam) * fd.div(uh))
    return uh, p


def deformed(uh):
    """Nova malha com os vértices movidos por u (a original não é alterada)."""
    mesh = uh.function_space().mesh()
    Vc = fd.VectorFunctionSpace(mesh, "CG", 1)
    return fd.Mesh(fd.Function(Vc).interpolate(fd.SpatialCoordinate(mesh) + uh))


def area(mesh):
    return fd.assemble(fd.Constant(1.0) * fd.dx(domain=mesh))


def infsup_singular_values(N, k):
    """Valores singulares generalizados de B (q, div v) nos espaços P_k-P_1 com v = 0 embaixo.

    beta_i = sqrt(autovalores de  B A^-1 B^T q = beta^2 M q), com A = (grad u, grad v) e M = massa da pressão.
    O menor deles é a constante inf-sup discreta; um valor nulo é um modo espúrio de pressão."""
    from scipy.linalg import eigh
    mesh = fd.UnitSquareMesh(N, N)
    V = fd.VectorFunctionSpace(mesh, "CG", k); Q = fd.FunctionSpace(mesh, "CG", 1)
    u, v = fd.TrialFunction(V), fd.TestFunction(V)
    p, q = fd.TrialFunction(Q), fd.TestFunction(Q)
    dense = lambda F: (lambda M: M[:, :])(fd.assemble(F, mat_type="aij").petscmat.convert("dense").getDenseArray().copy())
    A = dense(fd.inner(fd.grad(u), fd.grad(v)) * fd.dx)
    B = dense(q * fd.div(u) * fd.dx)
    M = dense(p * q * fd.dx)
    nodes = fd.DirichletBC(V, 0, BOTTOM).nodes
    free = np.setdiff1d(np.arange(A.shape[0]), np.concatenate([2 * nodes, 2 * nodes + 1]))
    S = B[:, free] @ np.linalg.solve(A[np.ix_(free, free)], B[:, free].T)
    return np.sqrt(np.abs(eigh(0.5 * (S + S.T), M, eigvals_only=True)))
