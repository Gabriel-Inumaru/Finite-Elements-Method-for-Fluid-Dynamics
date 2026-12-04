# Teste: carrega a malha do fio no Firedrake e confere as tags
from firedrake import *
import math, sys
arq = sys.argv[1] if len(sys.argv) > 1 else "fio_helicoidal.msh"
mesh = Mesh(arq)
print("celulas:", mesh.num_cells(), "vertices:", mesh.num_vertices())
print("tags de fronteira:", sorted(mesh.exterior_facets.unique_markers))
um = Constant(1.0)
r = 0.0005; L = 20 * 0.01 * math.sqrt(101)
area_sec = math.pi * r**2
for tag, nome, ref in [(1, "secao inicial", area_sec), (2, "secao final", area_sec),
                       (3, "lateral", 2 * math.pi * r * L)]:
    a = assemble(um * ds(tag))
    print(f"ds({tag}) {nome}: {a:.6e}  (exato {ref:.6e}, razao {a/ref:.4f})")
v = assemble(um * dx(4)); print(f"dx(4) volume: {v:.6e}  (exato {area_sec*L:.6e}, razao {v/(area_sec*L):.4f})")
print("ds total == soma das tags:", abs(assemble(um*ds) - sum(assemble(um*ds(t)) for t in (1,2,3))) < 1e-14)
# Poisson simples: u=1 na secao inicial, u=0 na final, Neumann nulo na lateral
V = FunctionSpace(mesh, "CG", 1)
u, w = TrialFunction(V), TestFunction(V)
bcs = [DirichletBC(V, 1.0, 1), DirichletBC(V, 0.0, 2)]
uh = Function(V)
solve(inner(grad(u), grad(w)) * dx == Constant(0.0) * w * dx, uh, bcs=bcs,
      solver_parameters={"ksp_type": "cg", "pc_type": "gamg"})
print("Poisson ok: min/max u =", uh.dat.data_ro.min(), uh.dat.data_ro.max())
