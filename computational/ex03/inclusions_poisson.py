"""Exercício 3: código do professor (`codigos-professor/inclusions_poisson.py`) completado.

Mudanças: `GenerateMesh` recebe o tamanho de elemento `lc`; o resto do script virou a função `SolvePoisson`,
com mu_A, mu_B, f, u_l e u_r como argumentos; as lacunas (Qright, Tinc) foram preenchidas.
"""
import firedrake as fd
from firedrake.output import VTKFile 
from firedrake import interpolate 

import os
import gmsh
import numpy as np

# User defined data
bottom_wall = 0
right_wall  = 1
top_wall    = 2
left_wall   = 3

inclusion_marker = 3
background_marker = 2

ninclusions = 3
Lx = 2.0
Ly = 2.0
R1 = 0.25
R2 = 0.15
R3 = 0.25
centers = [(0.5, 1.0), (1.0, 1.5), (1.5, 1.0)]
radii = [R1, R2, R3]

#--------------------------------------------------------------------
#--- Preprocess: Mesh generation, boundary and region identification

def GenerateMesh(lc=0.025):

    # malhas já geradas são reaproveitadas
    fname = f"malhas/inclusoes_lc{lc:g}.msh"
    if os.path.exists(fname):
        return fd.Mesh(fname)
    os.makedirs("malhas", exist_ok=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    mass1 = np.pi*R1**2
    mass2 = np.pi*R2**2
    mass3 = np.pi*R3**2
    mass_inc = mass1 + mass2 + mass3

    proc = 0
    if proc == 0:
        # We create one rectangle and the circular inclusion
        background = gmsh.model.occ.addRectangle(0, 0, 0, Lx, Ly)
        inclusion1 = gmsh.model.occ.addDisk(0.5, 1.0, 0, R1, R1)
        inclusion2 = gmsh.model.occ.addDisk(1.0, 1.5, 0, R2, R2)
        inclusion3 = gmsh.model.occ.addDisk(1.5, 1.0, 0, R3, R3)
        gmsh.model.occ.synchronize()
        all_inclusions = [(2, inclusion1)]
        all_inclusions.extend([(2, inclusion2)])
        all_inclusions.extend([(2, inclusion3)])
        whole_domain = gmsh.model.occ.fragment([(2, background)], all_inclusions)
        gmsh.model.occ.synchronize()

        background_surfaces = []
        other_surfaces = []
        for domain in whole_domain[0]:
            com = gmsh.model.occ.getCenterOfMass(domain[0], domain[1])
            mass = gmsh.model.occ.getMass(domain[0], domain[1])
            #print(mass, com)
            # Identify the square by its mass
            if np.isclose(mass, (Lx*Ly - mass_inc)):
                gmsh.model.addPhysicalGroup(domain[0], [domain[1]], tag=background_marker)
                background_surfaces.append(domain)
            # Identify the inner circle by its center of mass
            elif np.isclose(np.linalg.norm(com), np.sqrt((0.5)**2 + (1.0)**2)):
                gmsh.model.addPhysicalGroup(domain[0], [domain[1]], tag=inclusion_marker)
                other_surfaces.append(domain)
            elif np.isclose(np.linalg.norm(com), np.sqrt((1.0)**2 + (1.5)**2)) and com[1] > 1.0:
                gmsh.model.addPhysicalGroup(domain[0], [domain[1]], tag=inclusion_marker+1)
                other_surfaces.append(domain)
            elif np.isclose(np.linalg.norm(com), np.sqrt((1.5)**2 + (1.0)**2)):
                gmsh.model.addPhysicalGroup(domain[0], [domain[1]], tag=inclusion_marker+2)
                other_surfaces.append(domain)
    
        # Tag the left and right boundaries
        left = []
        right = []
        for line in gmsh.model.getEntities(dim=1):
            com = gmsh.model.occ.getCenterOfMass(line[0], line[1])
            if np.isclose(com[0], 0.0):
                #print('L', line)
                left.append(line[1])
            if np.isclose(com[0], Lx):
                #print('R', line)
                right.append(line[1])
        gmsh.model.addPhysicalGroup(1, left, left_wall)
        gmsh.model.addPhysicalGroup(1, right, right_wall)

    if(False):
        gmsh.model.mesh.field.add("Distance", 1)
        edges = gmsh.model.getBoundary(other_surfaces, oriented=False)
        gmsh.model.mesh.field.setNumbers(1, "EdgesList", [e[1] for e in edges])
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "IField", 1)
        r = 0.04
        gmsh.model.mesh.field.setNumber(2, "LcMin", r / 2)
        gmsh.model.mesh.field.setNumber(2, "LcMax", 2 * r)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 1 * r)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 2 * r)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        # Generate mesh
        gmsh.option.setNumber("Mesh.Algorithm", 2)
        gmsh.model.mesh.generate(2) 
    else:
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)
        gmsh.model.mesh.generate(2)
        
    gmsh.write(fname)
    gmsh.finalize()

    mesh = fd.Mesh(fname)

    return mesh
#--------------------------------------------------------------------

def SolvePoisson(mesh, muA=1.0, muB=1.0, f=0.0, uleft=100.0, uright=1.0, degree=1):

    Qh = fd.FunctionSpace(mesh, "DG", degree=0)

    '''
    The following lines define a piecewise constant function, being muA on the background and muB on the inclusions
    It is a projection of a piecewise constant function onto the space of elementwise constant functions.
    This is done for plotting purposes and also to use later on in the variational formulation of Poisson's problem
    Projections will be discussed later on in the course
    '''
    mu = fd.TrialFunction(Qh)
    vp = fd.TestFunction(Qh)
    ap = mu*vp*fd.dx
    Lp = fd.Constant(muA)*vp*fd.dx(background_marker)
    for k in range(ninclusions): # Add the contribuition of each inclusion
        Lp += fd.Constant(muB)*vp*fd.dx(inclusion_marker+k)

    muh = fd.Function(Qh, name='mu')
    opts={"ksp_type": "preonly", "pc_type": "lu"}
    fd.solve(ap==Lp, muh, bcs=[], solver_parameters=opts)

    # Poisson problem

    Vh = fd.FunctionSpace(mesh, "CG", degree=degree)

    # Boundary conditions - Set Dirichlet values
    bcs = [fd.DirichletBC(Vh, fd.Constant(uleft), left_wall), 
           fd.DirichletBC(Vh, fd.Constant(uright), right_wall)]

    # Variational formulation
    u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)

    a = fd.inner(muh*fd.grad(u), fd.grad(v)) * fd.dx
    x = fd.SpatialCoordinate(mesh)
    source = fd.assemble(interpolate(fd.Constant(f), Qh)) # We interpolate the constant function onto the space of elementwise constants
    L = source * v * fd.dx

    # Solve the problem
    uh = fd.Function(Vh, name='uh')
    opts={"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
    fd.solve(a==L, uh, bcs=bcs, solver_parameters=opts)

    # Balanço de energia. n é a normal externa: Qleft e Qright são int mu grad(u).n ds em cada parede
    n = fd.FacetNormal(mesh)
    Qleft  = fd.assemble((fd.inner(muh*fd.grad(uh),n) * fd.ds(left_wall)))
    Qright = fd.assemble((fd.inner(muh*fd.grad(uh),n) * fd.ds(right_wall)))
    gen = fd.assemble(source * fd.dx)

    # Os mesmos fluxos de forma consistente (variacional): int_G mu du/dn w ds = a(uh, w) - (f, w),
    # com w = 1 nos nós da parede G e 0 nos demais
    def Qconsistent(wall):
        w = fd.Function(Vh)
        fd.DirichletBC(Vh, 1.0, wall).apply(w)
        return fd.assemble(fd.inner(muh*fd.grad(uh), fd.grad(w)) * fd.dx - source * w * fd.dx)

    # Temperatura média nas inclusões
    one = fd.assemble(interpolate(fd.Constant(1.0), Qh))
    Tincav = []
    for k in range(ninclusions):
        area = fd.assemble((one * fd.dx(inclusion_marker+k)))
        Tinc = fd.assemble(uh * fd.dx(inclusion_marker+k))
        Tincav.append(Tinc/area)

    # Phi = calor que SAI pela parede = int -mu grad(u).n ds = -Q
    return dict(u=uh, mu=muh, S=gen, Tmean=np.array(Tincav),
                Phi_left=-Qleft, Phi_right=-Qright,
                Phi_left_c=-Qconsistent(left_wall), Phi_right_c=-Qconsistent(right_wall),
                hmax=mesh.cell_sizes.dat.data_ro.max(), ncells=mesh.num_cells())
