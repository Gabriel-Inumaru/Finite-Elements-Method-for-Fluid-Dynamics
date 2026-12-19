"""Exercício 10: código do professor (`codigos-professor/solve_stokes.py`) completado.

Mudanças: as lacunas da forma F foram preenchidas; os dados viraram a função `ProblemData(msh)`, para usar outras malhas;
o grau k da velocidade é argumento (pares P_k-P_1); o termo estabilizador do item 5 é opcional.
"""
import firedrake as fd
from firedrake.output import VTKFile 
import numpy as np

# Finite element mesh
Nx, Ny = 32, 32
Lx, Ly = 1.0, 1.0
mymesh = fd.RectangleMesh(Nx, Ny, Lx, Ly, quadrilateral=False)
tags = {'Bottom': 3, 'Top': 4, 'Left': 1, 'Right': 2}

def viscosity(u):
    return fd.Constant(1.0)

def ProblemData(msh):
    x = fd.SpatialCoordinate(msh)
    body_force = fd.as_vector([fd.Constant(0.0), fd.Constant(0.0)])
    surface_force = fd.as_vector([fd.Constant(0.0), -fd.exp(-20.0*(x[0]-0.5*Lx)**2)])
    noslip = fd.as_vector([fd.Constant(0.0), fd.Constant(0.0)])
    mybcs = {'Bottom': noslip}
    return body_force, surface_force, mybcs

def epsilon(u):
    return fd.sym(fd.grad(u))

def SolveStokes(msh, bf, sf, bcs, k=2, stab=False, sign=1, save=None):
    """Par P_k-P_1. stab=True soma sum_K tau_K (R(u,p), P(v,q))_K, com R = -div(2 mu eps(u)) + grad p - f,
    P = sign*div(2 mu eps(v)) + grad q e tau_K = h_K^2/(4 k mu). Devolve (u, p)."""

    Pk = fd.VectorElement('Lagrange', 'triangle', k)
    P1 = fd.FiniteElement('Lagrange', 'triangle', 1)
    TH = fd.MixedElement([Pk,P1]) # Taylor-Hood se k = 2
    Vh = fd.FunctionSpace(msh, TH)

    bclst = []
    for key in bcs:
        bclst.append(fd.DirichletBC(Vh.sub(0), bcs[key], tags[key]))
    
    sol = fd.Function(Vh)
    v, q = fd.TestFunctions(Vh)
    u, p = fd.split(sol)
    
    mu = viscosity(u)
    
    F  = 2*mu*fd.inner(epsilon(u), epsilon(v))*fd.dx - p*fd.div(v)*fd.dx + q*fd.div(u)*fd.dx
    F -= fd.dot(bf, v)*fd.dx
    F -= fd.dot(sf, v)*fd.ds(tags['Top'], degree=8)
    if stab:
        tau = fd.CellDiameter(msh)**2/(4*k*mu)
        R = -fd.div(2*mu*epsilon(u)) + fd.grad(p) - bf
        P = sign*fd.div(2*mu*epsilon(v)) + fd.grad(q)
        F += tau*fd.inner(R, P)*fd.dx
    Jac = fd.derivative(F, sol)
    # o problema é linear: "ksponly" faz uma única solução do sistema
    opts={"snes_type": "ksponly", "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
    fd.solve(F == 0, sol, bcs=bclst, J=Jac, solver_parameters=opts)

    uh, ph = sol.subfunctions
    uh.rename("Velocity")
    ph.rename("Pressure")
    if save:
        VTKFile(f"{save}_u.pvd").write(uh)
        VTKFile(f"{save}_p.pvd").write(ph)

    return uh, ph

if __name__ == "__main__":
    SolveStokes(mymesh, *ProblemData(mymesh), save="paraview/stokes_P2P1")
