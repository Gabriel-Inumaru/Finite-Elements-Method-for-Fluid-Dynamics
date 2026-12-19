"""Malha e solver do Exercício 4 (retângulo com três furos, Dirichlet + Robin).

Mesma geometria e mesmo campo de refinamento do script base `variants_poisson.py`.
Marcadores: baixo = 10, direita = 1, cima = 2, esquerda = 3, furos = 4, 5, 6.
(O esqueleto usa 0 para a parede de baixo; trocamos para 10 porque o marcador 0
 é ambíguo em alguns leitores de malha. Os comprimentos são conferidos abaixo.)
"""
import os
import gmsh
import numpy as np
import firedrake as fd

bottom_wall, right_wall, top_wall, left_wall = 10, 1, 2, 3
hole_walls = (4, 5, 6)
Lx, Ly = 2.0, 2.0
centers = [(0.5, 1.0), (1.0, 1.5), (1.5, 1.0)]
radii = [0.25, 0.15, 0.25]


def generate_mesh(r=0.01, fname=None):
    """r: tamanho mínimo junto aos furos (o máximo, longe deles, é 4r), como no esqueleto."""
    fname = fname or f"malhas/furos_r{r:g}.msh"
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    if not os.path.exists(fname):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        rect = gmsh.model.occ.addRectangle(0, 0, 0, Lx, Ly)
        holes = [(2, gmsh.model.occ.addDisk(cx, cy, 0, rr, rr)) for (cx, cy), rr in zip(centers, radii)]
        out, _ = gmsh.model.occ.cut([(2, rect)], holes)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [t for _, t in out], tag=2)
        groups = {k: [] for k in ("L", "R", "B", "T", 0, 1, 2)}
        for dim, tag in gmsh.model.getEntities(1):
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
            if np.isclose(cx, 0.0): groups["L"].append(tag)
            elif np.isclose(cx, Lx): groups["R"].append(tag)
            elif np.isclose(cy, 0.0): groups["B"].append(tag)
            elif np.isclose(cy, Ly): groups["T"].append(tag)
            else:
                k = int(np.argmin([np.hypot(cx - c[0], cy - c[1]) for c in centers]))
                groups[k].append(tag)
        for key, t in (("L", left_wall), ("R", right_wall), ("B", bottom_wall), ("T", top_wall)):
            gmsh.model.addPhysicalGroup(1, groups[key], t)
        for k in range(3):
            gmsh.model.addPhysicalGroup(1, groups[k], hole_walls[k])
        hole_curves = groups[0] + groups[1] + groups[2]
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "EdgesList", hole_curves)
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "IField", 1)
        gmsh.model.mesh.field.setNumber(2, "LcMin", r)
        gmsh.model.mesh.field.setNumber(2, "LcMax", 4 * r)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 2 * r)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 4 * r)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        gmsh.write(fname)
        gmsh.finalize()
    mesh = fd.Mesh(fname)
    one = fd.Constant(1.0)
    for t, L in ((left_wall, Ly), (right_wall, Ly), (bottom_wall, Lx), (top_wall, Lx)):
        assert np.isclose(fd.assemble(one * fd.ds(t, domain=mesh)), L), t
    for t, rr in zip(hole_walls, radii):
        assert abs(fd.assemble(one * fd.ds(t, domain=mesh)) - 2 * np.pi * rr) < 1e-3, t
    return mesh


def solve(mesh, mu=1.0, gamma=0.0, f=0.0, uleft=100.0, uright=1.0, ui=(0.0, 0.0, 0.0),
          ht=0.0, hb=0.0, uh=None):
    """Resolve o problema (4.23). gamma, ht, hb, ui podem ser números ou expressões UFL de x.

    ui pode ser uma lista de 3 valores/expressões ou uma função g(x, i) (i = 1, 2, 3)."""
    Vh = fd.FunctionSpace(mesh, "CG", 1)
    x = fd.SpatialCoordinate(mesh)
    as_ufl = lambda c: c(x) if callable(c) else fd.Constant(c)
    mu, gamma, f, ht, hb = map(as_ufl, (mu, gamma, f, ht, hb))
    bcs = [fd.DirichletBC(Vh, fd.Constant(uleft), left_wall),
           fd.DirichletBC(Vh, fd.Constant(uright), right_wall)]
    for i, tag in enumerate(hole_walls, start=1):
        g = ui[i - 1] if not callable(ui) else ui(x, i)
        bcs.append(fd.DirichletBC(Vh, g if not isinstance(g, (int, float)) else fd.Constant(g), tag))
    u, v = fd.TrialFunction(Vh), fd.TestFunction(Vh)
    ds_rb = fd.ds(top_wall) + fd.ds(bottom_wall)
    a = fd.inner(mu * fd.grad(u), fd.grad(v)) * fd.dx + gamma * u * v * ds_rb
    L = f * v * fd.dx + ht * v * fd.ds(top_wall) + hb * v * fd.ds(bottom_wall)
    if uh is None:
        uh = fd.Function(Vh, name="Temperature")
    fd.solve(a == L, uh, bcs=bcs, solver_parameters={"ksp_type": "preonly", "pc_type": "lu",
                                                      "pc_factor_mat_solver_type": "mumps"})
    return uh
