"""Malha e solver do problema de Poisson com inclusões circulares (Exercício 3).

Construído a partir do script base `inclusions_poisson.py` (mesma geometria e mesmos marcadores):
    Omega = [0,2]x[0,2], 3 inclusões circulares
      w1: centro (0.5, 1.0), raio 0.25
      w2: centro (1.0, 1.5), raio 0.15
      w3: centro (1.5, 1.0), raio 0.25
    marcadores de contorno: esquerda = 3, direita = 1 (paredes de cima/baixo sem marcador = adiabáticas)
    marcadores de região:   fundo = 2, inclusões = 3, 4, 5
"""
import os
import gmsh
import numpy as np
import firedrake as fd

right_wall, left_wall = 1, 3
inclusion_marker, background_marker = 3, 2
ninclusions = 3
Lx, Ly = 2.0, 2.0
centers = [(0.5, 1.0), (1.0, 1.5), (1.5, 1.0)]
radii = [0.25, 0.15, 0.25]


def generate_mesh(lc, fname=None):
    """Gera a malha com tamanho de elemento lc e devolve uma fd.Mesh."""
    fname = fname or f"malhas/inclusoes_lc{lc:g}.msh"
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    if not os.path.exists(fname):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("inclusoes")
        bg = gmsh.model.occ.addRectangle(0, 0, 0, Lx, Ly)
        disks = [(2, gmsh.model.occ.addDisk(cx, cy, 0, r, r)) for (cx, cy), r in zip(centers, radii)]
        out, _ = gmsh.model.occ.fragment([(2, bg)], disks)
        gmsh.model.occ.synchronize()
        for dim, tag in out:
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
            k = [i for i, (c, r) in enumerate(zip(centers, radii)) if np.hypot(cx - c[0], cy - c[1]) < 1e-6]
            if k:
                gmsh.model.addPhysicalGroup(2, [tag], tag=inclusion_marker + k[0])
            else:
                gmsh.model.addPhysicalGroup(2, [tag], tag=background_marker)
        left, right = [], []
        for dim, tag in gmsh.model.getEntities(1):
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
            if np.isclose(cx, 0.0):
                left.append(tag)
            elif np.isclose(cx, Lx):
                right.append(tag)
        gmsh.model.addPhysicalGroup(1, left, left_wall)
        gmsh.model.addPhysicalGroup(1, right, right_wall)
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)
        gmsh.option.setNumber("Mesh.MeshSizeMax", lc)
        gmsh.model.mesh.generate(2)
        gmsh.write(fname)
        gmsh.finalize()
    mesh = fd.Mesh(fname)
    # conferência dos marcadores
    assert np.isclose(fd.assemble(fd.Constant(1.0) * fd.ds(left_wall, domain=mesh)), Ly)
    assert np.isclose(fd.assemble(fd.Constant(1.0) * fd.ds(right_wall, domain=mesh)), Ly)
    return mesh


def solve(mesh, muA=1.0, muB=1.0, f=0.0, uleft=100.0, uright=1.0, degree=1):
    """Resolve -div(mu grad u) = f com u = uleft/uright nas paredes laterais.

    Devolve um dicionário com u_h, mu_h e grandezas pós-processadas.
    """
    Qh = fd.FunctionSpace(mesh, "DG", 0)
    # mu constante por partes: projeção L2 em DG0 (exata, pois as regiões coincidem com células)
    mu_t, vp = fd.TrialFunction(Qh), fd.TestFunction(Qh)
    Lp = fd.Constant(muA) * vp * fd.dx(background_marker)
    for k in range(ninclusions):
        Lp += fd.Constant(muB) * vp * fd.dx(inclusion_marker + k)
    muh = fd.Function(Qh, name="mu")
    fd.solve(mu_t * vp * fd.dx == Lp, muh)

    Vh = fd.FunctionSpace(mesh, "CG", degree)
    bcs = [fd.DirichletBC(Vh, fd.Constant(uleft), left_wall),
           fd.DirichletBC(Vh, fd.Constant(uright), right_wall)]
    u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)
    source = fd.Constant(f)
    a = fd.inner(muh * fd.grad(u), fd.grad(v)) * fd.dx
    L = source * v * fd.dx
    uh = fd.Function(Vh, name="u")
    fd.solve(a == L, uh, bcs=bcs, solver_parameters={"ksp_type": "preonly", "pc_type": "lu",
                                                      "pc_factor_mat_solver_type": "mumps"})

    # --- fluxos: q = -mu grad u ; Phi_G = int_G q.n ds = calor que SAI por G
    n = fd.FacetNormal(mesh)
    # (a) direto, com o gradiente de u_h no elemento vizinho à parede
    Phi_left_dir = fd.assemble(-fd.inner(muh * fd.grad(uh), n) * fd.ds(left_wall))
    Phi_right_dir = fd.assemble(-fd.inner(muh * fd.grad(uh), n) * fd.ds(right_wall))

    # (b) consistente (variacional): int_G mu du/dn w ds = a(u_h, w) - (f, w),
    #     com w = 1 nos nós de G e 0 nos demais nós
    def phi_cons(tag):
        w = fd.Function(Vh)
        fd.DirichletBC(Vh, 1.0, tag).apply(w)
        return -fd.assemble(fd.inner(muh * fd.grad(uh), fd.grad(w)) * fd.dx - source * w * fd.dx)

    Phi_left_c, Phi_right_c = phi_cons(left_wall), phi_cons(right_wall)
    S = fd.assemble(source * fd.dx(domain=mesh))

    # temperatura média em cada inclusão
    Tmean = []
    for k in range(ninclusions):
        area = fd.assemble(fd.Constant(1.0) * fd.dx(inclusion_marker + k, domain=mesh))
        Tmean.append(fd.assemble(uh * fd.dx(inclusion_marker + k)) / area)

    return dict(u=uh, mu=muh, Phi_left=Phi_left_dir, Phi_right=Phi_right_dir,
                Phi_left_c=Phi_left_c, Phi_right_c=Phi_right_c, S=S, Tmean=np.array(Tmean),
                hmax=mesh.cell_sizes.dat.data_ro.max(), ncells=mesh.num_cells())
