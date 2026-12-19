"""Solvers do Exercício 10: elasticidade (Navier) quase incompressível e Stokes misto.

Malha: fd.UnitSquareMesh / RectangleMesh, marcadores 1 = esquerda, 2 = direita, 3 = baixo, 4 = cima.
"""
import numpy as np
import firedrake as fd

LU = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
BOTTOM, TOP = 3, 4


def eps(u):
    return fd.sym(fd.grad(u))


def traction(mesh):
    x = fd.SpatialCoordinate(mesh)
    return fd.as_vector([fd.Constant(0.0), -fd.exp(-20.0 * (x[0] - 0.5) ** 2)])


def solve_elasticity(mesh, lam, degree=1, mu=1.0):
    V = fd.VectorFunctionSpace(mesh, "CG", degree)
    u, v = fd.TrialFunction(V), fd.TestFunction(V)
    a = (2 * fd.Constant(mu) * fd.inner(eps(u), eps(v)) + fd.Constant(lam) * fd.div(u) * fd.div(v)) * fd.dx
    L = fd.dot(traction(mesh), v) * fd.ds(TOP, degree=8)
    uh = fd.Function(V, name="u")
    fd.solve(a == L, uh, bcs=fd.DirichletBC(V, fd.Constant((0.0, 0.0)), BOTTOM), solver_parameters=LU)
    p = fd.Function(fd.FunctionSpace(mesh, "DG", 0), name="p_lambda")
    p.project(-fd.Constant(lam) * fd.div(uh))
    return uh, p


def solve_stokes(mesh, k=2, stab=False, sign=+1, mu=1.0):
    """Par P_k-P_1. stab=True soma  sum_K tau_K (R(u,p), P(v,q))_K, com
    R = -div(2 mu eps(u)) + grad p - f,  P = sign*div(2 mu eps(v)) + grad q,  tau_K = h_K^2/(4 k mu).

    Como a equação da continuidade entra com +q div u, o termo estabilizador também entra com sinal +."""
    V = fd.VectorFunctionSpace(mesh, "CG", k)
    Q = fd.FunctionSpace(mesh, "CG", 1)
    W = V * Q
    u, p = fd.TrialFunctions(W)
    v, q = fd.TestFunctions(W)
    mu = fd.Constant(mu)
    f = fd.Constant((0.0, 0.0))
    a = (2 * mu * fd.inner(eps(u), eps(v)) - p * fd.div(v) + q * fd.div(u)) * fd.dx
    L = fd.dot(f, v) * fd.dx + fd.dot(traction(mesh), v) * fd.ds(TOP, degree=8)
    if stab:
        tau = fd.CellDiameter(mesh) ** 2 / (4 * k * mu)
        R = -fd.div(2 * mu * eps(u)) + fd.grad(p)
        P = sign * fd.div(2 * mu * eps(v)) + fd.grad(q)
        a += tau * fd.inner(R, P) * fd.dx
        L += tau * fd.inner(f, P) * fd.dx
    w = fd.Function(W)
    fd.solve(a == L, w, bcs=fd.DirichletBC(W.sub(0), fd.Constant((0.0, 0.0)), BOTTOM), solver_parameters=LU)
    uh, ph = w.subfunctions
    uh.rename("velocity"); ph.rename("pressure")
    return uh, ph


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
