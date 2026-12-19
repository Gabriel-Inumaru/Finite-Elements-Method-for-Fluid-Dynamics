"""Malhas (2D e 3D) e solver de elasticidade linear do Exercício 9.

O perfil 2D é o de `create_body_2d.py`: 0 <= y <= 2.4, largura 0.4 nas extremidades e
um arco de raio 1.2 que forma o pescoço. A malha 3D é a revolução do perfil em torno de x = 0.
"""
import os
import gmsh
import numpy as np
import firedrake as fd

Hb = Db = 0.4
H = 6 * Hb
R = 3 * Hb
TT = np.sqrt(R ** 2 - (2 * Hb) ** 2)
XC = Db + TT                      # centro do arco: (XC, H/2)
NECK = XC - R                     # largura (2D) ou raio (3D) do pescoço
BOTTOM, TOP, FREE = 200, 300, 101
E, NU = 10.0, 0.3
MU = E / (2 * (1 + NU))
LAM = E * NU / ((1 + NU) * (1 - 2 * NU))


def width(y):
    """Largura x(y) do perfil (raio, no caso 3D)."""
    y = np.asarray(y, float)
    arc = XC - np.sqrt(np.maximum(R ** 2 - (y - H / 2) ** 2, 0))
    return np.where(np.abs(y - H / 2) <= 2 * Hb, arc, Db)


def make_mesh(dim, lc, lc_neck, fname=None):
    """lc: tamanho longe do pescoço; lc_neck: tamanho no pescoço (variação linear em |y - H/2|)."""
    fname = fname or f"malhas/corpo{dim}d_{lc:g}_{lc_neck:g}.msh"
    os.makedirs("malhas", exist_ok=True)
    if not os.path.exists(fname):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        P = [occ.addPoint(*p, 0) for p in ((0, 0), (Db, 0), (Db, Hb), (NECK, H / 2), (Db, 5 * Hb), (Db, H), (0, H))]
        c = occ.addPoint(XC, H / 2, 0)
        curves = [occ.addLine(P[0], P[1]), occ.addLine(P[1], P[2]), occ.addCircleArc(P[2], c, P[3]),
                  occ.addCircleArc(P[3], c, P[4]), occ.addLine(P[4], P[5]), occ.addLine(P[5], P[6]),
                  occ.addLine(P[6], P[0])]
        s = occ.addPlaneSurface([occ.addCurveLoop(curves)])
        if dim == 3:
            occ.revolve([(2, s)], 0, 0, 0, 0, 1, 0, 2 * np.pi)
            occ.remove([(2, s)])
        occ.remove([(0, c)])
        occ.synchronize()
        bulk = gmsh.model.getEntities(dim)
        bnd = gmsh.model.getBoundary(bulk, oriented=False)
        groups = {BOTTOM: [], TOP: [], FREE: []}
        for d, t in bnd:
            b = gmsh.model.getBoundingBox(d, t)
            key = BOTTOM if b[4] < 1e-4 else TOP if b[1] > H - 1e-4 else FREE
            groups[key].append(t)
        for k, ts in groups.items():
            gmsh.model.addPhysicalGroup(dim - 1, ts, k)
        gmsh.model.addPhysicalGroup(dim, [t for _, t in bulk], 1)
        fld = gmsh.model.mesh.field
        f = fld.add("MathEval")
        fld.setString(f, "F", f"{lc_neck}+({lc}-{lc_neck})*Abs(y-{H/2})/{H/2}")
        fld.setAsBackgroundMesh(f)
        for o in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
            gmsh.option.setNumber("Mesh." + o, 0)
        gmsh.model.mesh.generate(dim)
        gmsh.write(fname)
        gmsh.finalize()
    return fd.Mesh(fname)


def eps(u):
    return fd.sym(fd.grad(u))


def sigma(u):
    d = len(u)
    return 2 * MU * eps(u) + LAM * fd.div(u) * fd.Identity(d)


def von_mises(u):
    """sigma_V com o desviador 3x3. Em 2D usa deformação plana: sigma_33 = lambda div u."""
    s = sigma(u)
    if len(u) == 2:
        s = fd.as_matrix([[s[0, 0], s[0, 1], 0], [s[1, 0], s[1, 1], 0], [0, 0, LAM * fd.div(u)]])
    dev = s - fd.tr(s) / 3 * fd.Identity(3)
    return fd.sqrt(1.5 * fd.inner(dev, dev))


def solve(mesh, utop=0.1, lateral_free=False, degree=1):
    d = mesh.geometric_dimension
    d = d() if callable(d) else d
    V = fd.VectorFunctionSpace(mesh, "CG", degree)
    u, v = fd.TrialFunction(V), fd.TestFunction(V)
    a = fd.inner(sigma(u), eps(v)) * fd.dx
    L = fd.inner(fd.Constant([0.0] * d), v) * fd.dx
    bcs = [fd.DirichletBC(V, fd.Constant([0.0] * d), BOTTOM)]
    if lateral_free:
        bcs.append(fd.DirichletBC(V.sub(1), fd.Constant(utop), TOP))
    else:
        bcs.append(fd.DirichletBC(V, fd.Constant([0.0, utop, 0.0][:d]), TOP))
    uh = fd.Function(V, name="u")
    fd.solve(a == L, uh, bcs=bcs, solver_parameters={"ksp_type": "preonly", "pc_type": "lu",
                                                      "pc_factor_mat_solver_type": "mumps"})
    # sigma_V em DG0: projeção L2 = média em cada célula
    Q = fd.FunctionSpace(mesh, "DG", 0)
    sv = fd.Function(Q, name="von_Mises")
    sv.project(von_mises(uh))

    # reação vertical (consistente): a(u_h, w), com w = e_y nos nós da face e 0 nos demais
    def reaction(tag):
        w = fd.Function(V)
        fd.DirichletBC(V.sub(1), 1.0, tag).apply(w)
        return fd.assemble(fd.inner(sigma(uh), eps(w)) * fd.dx)
    return dict(u=uh, sv=sv, Ftop=reaction(TOP), Fbot=reaction(BOTTOM), ndof=V.dim(), ncells=mesh.num_cells(),
                energy=fd.assemble(fd.inner(sigma(uh), eps(uh)) * fd.dx))
