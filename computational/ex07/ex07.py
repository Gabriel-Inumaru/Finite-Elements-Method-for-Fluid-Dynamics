# %% [markdown]
# # Exercício Computacional 7 — Elementos finitos sem a montagem do Firedrake
#
# Todo o método está implementado em `fem7.py`, com NumPy e SciPy:
#
# * quadratura de Dunavant de grau 5 (7 pontos) no triângulo de referência;
# * funções de base P1 e seus gradientes, levados ao elemento físico pelo mapa afim $F_K(\hat{\mathbf x})=\mathbf v_0+B_K\hat{\mathbf x}$
#   ($\nabla\varphi_i=B_K^{-\top}\hat\nabla\hat\varphi_i$, $|K|=|\det B_K|/2$);
# * matrizes locais de massa e de rigidez com coeficientes variáveis, e vetor local da fonte;
# * montagem global em formato esparso (COO → CSR) a partir do mapa local→global;
# * condição de Dirichlet por levantamento: $u=u_0+w$, com $u_0$ igual a $g$ nos nós de $\Gamma_D$ e o sistema resolvido
#   só nos nós livres;
# * cálculo de erros por quadratura.
#
# O Firedrake só é usado em `mesh_arrays()`, para gerar a malha `UnitSquareMesh` e extrair as coordenadas dos
# vértices e a conectividade dos triângulos, como o enunciado permite. No fim há uma célula de **verificação**,
# separada da solução, que compara os resultados com o Firedrake.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from fem7 import (P1Mesh, mesh_arrays, project_L2_CG, project_L2_DG, project_H1_CG, errors,
                  solve_diffusion_reaction)

os.makedirs("figuras", exist_ok=True)

# função a projetar (não se anula no contorno, para tornar o caso H1 menos trivial)
u = lambda x, y: np.cos(np.pi * x) * np.exp(y)
gradu = lambda x, y: (-np.pi * np.sin(np.pi * x) * np.exp(y), np.cos(np.pi * x) * np.exp(y))

# %% [markdown]
# ## 1–3. Projeções $L^2$ (P1 contínuo e P1 descontínuo) e $H^1$ (P1 contínuo)
#
# Função: $u(x,y)=\cos(\pi x)\,e^{y}$ em $[0,1]^2$.
#
# * $P_{L^2}$ em CG1: $M\mathbf U=\mathbf b$, $M_{ij}=\int\varphi_i\varphi_j$, $b_i=\int u\varphi_i$.
# * $P_{L^2}$ em DG1: cada elemento tem seus próprios 3 graus de liberdade, a matriz de massa é bloco-diagonal
#   (blocos $3\times3$), e o problema se desacopla elemento a elemento.
# * $P_{H^1}$ em CG1: $(K+M)\mathbf U=\mathbf b$, com $b_i=\int(u\varphi_i+\nabla u\cdot\nabla\varphi_i)$.
#
# **Por que a projeção $H^1$ só no espaço contínuo?** A projeção em $V=H^1(\Omega)$ exige $V_h\subset H^1(\Omega)$.
# Uma função P1 descontínua tem saltos nas arestas, e sua derivada distribucional tem uma parte concentrada nas
# arestas (deltas de Dirac), que não está em $L^2$. Logo $\mathrm{DG}_1\not\subset H^1(\Omega)$, e $(u_h,v_h)_{H^1}$ nem está
# definido. Se usássemos o gradiente "quebrado" (elemento a elemento), o problema se desacoplaria em projeções
# $H^1(K)$ independentes. O resultado não controlaria os saltos e não seria uma projeção ortogonal em $H^1(\Omega)$:
# seria um método não conforme, que precisaria de termos de penalização nas arestas, como os métodos DG.

# %%
Ns = [4, 8, 16, 32, 64, 128]
tab = {k: [] for k in ("L2-CG", "L2-DG", "H1-CG")}
hs = []
for N in Ns:
    M = P1Mesh(*mesh_arrays(N))
    hs.append(M.h.max())
    a = project_L2_CG(M, u); b = project_L2_DG(M, u); c = project_H1_CG(M, u, gradu)
    tab["L2-CG"].append(errors(M, a, u, gradu))
    tab["L2-DG"].append(errors(M, b, u, gradu, dg=True))
    tab["H1-CG"].append(errors(M, c, u, gradu))
hs = np.array(hs)
print(f"{'N':>4s} {'h':>7s} | {'L2-CG: eL2':>11s} {'|e|H1':>9s} | {'L2-DG: eL2':>11s} {'|e|H1*':>9s} | {'H1-CG: eL2':>11s} {'||e||H1':>9s}")
for i, N in enumerate(Ns):
    r = [tab[k][i] for k in ("L2-CG", "L2-DG", "H1-CG")]
    nH1 = np.hypot(*r[2])
    print(f"{N:4d} {hs[i]:7.4f} | {r[0][0]:11.3e} {r[0][1]:9.3e} | {r[1][0]:11.3e} {r[1][1]:9.3e} | {r[2][0]:11.3e} {nH1:9.3e}")
print("(* seminorma H1 quebrada, elemento a elemento, para o DG)")

fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.loglog(hs, [t[0] for t in tab["L2-CG"]], "o-", label=r"$P_{L^2}$, CG1: $\|e\|_{L^2}$")
ax.loglog(hs, [t[0] for t in tab["L2-DG"]], "s-", label=r"$P_{L^2}$, DG1: $\|e\|_{L^2}$")
ax.loglog(hs, [np.hypot(*t) for t in tab["H1-CG"]], "^-", label=r"$P_{H^1}$, CG1: $\|e\|_{H^1}$")
ax.loglog(hs, [t[0] for t in tab["H1-CG"]], "v--", label=r"$P_{H^1}$, CG1: $\|e\|_{L^2}$")
ax.loglog(hs, 0.5 * hs ** 2, "k:", lw=.8, label="$h^2$"); ax.loglog(hs, 2 * hs, "k--", lw=.8, label="$h$")
ax.set_xlabel("h (maior aresta)"); ax.set_ylabel("erro"); ax.grid(which="both", alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figuras/ex07_erros_projecoes.png", dpi=130); plt.show()
for k in tab:
    e = np.array([t[0] if k != "H1-CG" else np.hypot(*t) for t in tab[k]])
    print(f"inclinação {k}: {np.polyfit(np.log(hs), np.log(e), 1)[0]:.2f}")

# %%
N = 8
M = P1Mesh(*mesh_arrays(N))
tri = mtri.Triangulation(M.x[:, 0], M.x[:, 1], M.cells)
xd = M.x[M.cells].reshape(-1, 2)                                 # nós duplicados para o DG
tri_dg = mtri.Triangulation(xd[:, 0], xd[:, 1], np.arange(3 * M.ne).reshape(M.ne, 3))
a = project_L2_CG(M, u); b = project_L2_DG(M, u); c = project_H1_CG(M, u, gradu)
xx, yy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
lev = np.linspace(-2.8, 2.8, 15)
cs = axs[0].contourf(xx, yy, u(xx, yy), levels=lev, cmap="RdBu_r"); axs[0].set_title("$u$ exata")
axs[1].tricontourf(tri, a, levels=lev, cmap="RdBu_r"); axs[1].set_title(r"$P_{L^2}u$, CG1")
axs[2].tripcolor(tri_dg, b.ravel(), shading="gouraud", cmap="RdBu_r", vmin=-2.8, vmax=2.8)
axs[2].set_title(r"$P_{L^2}u$, DG1 (saltos visíveis)")
axs[3].tricontourf(tri, c, levels=lev, cmap="RdBu_r"); axs[3].set_title(r"$P_{H^1}u$, CG1")
for ax in axs[1:]:
    ax.triplot(tri, "k-", lw=0.2)
for ax in axs:
    ax.set_aspect("equal")
fig.colorbar(cs, ax=axs, shrink=0.85)
fig.savefig("figuras/ex07_contornos.png", dpi=110); plt.show()

# %% [markdown]
# **Discussão.**
#
# * As três projeções têm erro $L^2$ de ordem $h^2$, e a $P_{H^1}$ tem erro $H^1$ de ordem $h$, como prevê a teoria de
#   interpolação para P1. Na seminorma $H^1$, as duas projeções $L^2$ também têm ordem $h$.
# * O DG1 tem o **menor** erro $L^2$. Ele é a melhor aproximação em $L^2$ num espaço maior ($3n_e$ graus de liberdade,
#   contra $n_v$ do CG1). A contrapartida são os saltos entre elementos, visíveis no terceiro painel.
# * A projeção $H^1$ tem erro $L^2$ um pouco maior do que a $L^2$ contínua, porque ela equilibra valor e
#   derivada. Em compensação, ela é a melhor aproximação de $u$ em $\|\cdot\|_{H^1}$ dentro de CG1.

# %% [markdown]
# ## 4. Problema $-\nabla\cdot(\mu\nabla u)+\sigma u=f$
#
# Formulação: achar $u\in V_g=\{v\in H^1:v|_{\Gamma_D}=g\}$ tal que
# $\int_\Omega\mu\nabla u\cdot\nabla v+\sigma uv\,dx=\int_\Omega fv\,dx$ para todo $v\in V_0$. A condição
# $-\mu\nabla u\cdot\check{\mathbf n}=0$ em $\Gamma_N$ é natural e não aparece no código.
#
# * **Caso 1:** $\mu=\sigma=f=1$ e $\Gamma_D=\emptyset$, ou seja, Neumann puro. A solução exata é $u\equiv1$, e o sistema é
#   não singular graças ao termo de reação. Como $1\in V_h$ e o problema discreto tem solução única, $u_h\equiv1$
#   exatamente.
# * **Caso 2:** $\mu=\sigma=f=1$ e $u=0$ em todo o contorno.
# * **Caso 3:** $\mu=1+x^2+y^2$, $\sigma=xy$, $f=x+y$, Dirichlet em $\Gamma_{\text{left}}$ ($g=y(1-y)$) e em
#   $\Gamma_{\text{bottom}}$ ($g=x(1-x)$), e Neumann homogêneo em $\Gamma_{\text{right}}\cup\Gamma_{\text{top}}$.

# %%
one = lambda x, y: np.ones_like(x)
cases = {
    1: dict(mu=one, sigma=one, f=one, dirichlet=None),
    2: dict(mu=one, sigma=one, f=one, dirichlet=[(s, lambda x, y: 0.0) for s in ("left", "right", "bottom", "top")]),
    3: dict(mu=lambda x, y: 1 + x ** 2 + y ** 2, sigma=lambda x, y: x * y, f=lambda x, y: x + y,
            dirichlet=[("left", lambda x, y: y * (1 - y)), ("bottom", lambda x, y: x * (1 - x))]),
}
M = P1Mesh(*mesh_arrays(64))
tri = mtri.Triangulation(M.x[:, 0], M.x[:, 1], M.cells)
sol = {}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, (k, d) in zip(axs, cases.items()):
    sol[k] = solve_diffusion_reaction(M, **d)
    # no caso 1 a solução é constante: escala fixa, para não mostrar só o arredondamento
    lev = np.linspace(0, 2, 21) if k == 1 else 20
    c = ax.tricontourf(tri, sol[k], levels=lev, cmap="viridis"); fig.colorbar(c, ax=ax)
    if k != 1:
        ax.tricontour(tri, sol[k], levels=10, colors="k", linewidths=0.4)
    ax.set_aspect("equal"); ax.set_title(f"Caso {k}: min {sol[k].min():.4f}, max {sol[k].max():.4f}")
fig.tight_layout(); fig.savefig("figuras/ex07_casos.png", dpi=120); plt.show()
print("Caso 1: max |u_h - 1| =", np.abs(sol[1] - 1).max())

# %% [markdown]
# **Convergência dos casos 2 e 3** (sem solução exata, usamos a diferença entre malhas consecutivas no nó comum
# $(0{,}5;0{,}5)$ e a norma $L^2$ de $u_h$):

# %%
print(f"{'N':>4s} {'caso 2: u(.5,.5)':>17s} {'caso 3: u(.5,.5)':>17s} {'caso 3: u(1,1)':>15s}")
prev = None
for N in (8, 16, 32, 64, 128, 256):
    Mn = P1Mesh(*mesh_arrays(N))
    ic = np.argmin(np.linalg.norm(Mn.x - [0.5, 0.5], axis=1))
    i11 = np.argmin(np.linalg.norm(Mn.x - [1.0, 1.0], axis=1))
    s2 = solve_diffusion_reaction(Mn, **cases[2]); s3 = solve_diffusion_reaction(Mn, **cases[3])
    print(f"{N:4d} {s2[ic]:17.8f} {s3[ic]:17.8f} {s3[i11]:15.8f}")

# %% [markdown]
# **Discussão.**
#
# * **Caso 1:** $u_h\equiv1$ a menos do arredondamento ($\sim10^{-13}$), como previsto. É um teste de consistência da montagem: com $u=1$, a
#   rigidez multiplicada por $\mathbf 1$ dá zero (as linhas de $K$ somam zero), e a massa multiplicada por $\mathbf 1$ dá
#   exatamente o vetor de carga.
# * **Caso 2:** um "domo" simétrico, com máximo no centro. Como $\sigma=1$ e o domínio é pequeno, o máximo
#   ($\approx0{,}07$) fica bem abaixo de $f/\sigma=1$: a difusão para as paredes a 0 domina a reação.
# * **Caso 3:** os valores de Dirichlet (parábolas, com máximo $0{,}25$) aparecem nas paredes da esquerda e de baixo.
#   A fonte $x+y$ aquece o canto $(1,1)$, onde as paredes são isoladas, e as isolinhas chegam perpendiculares a
#   $\Gamma_{\text{right}}$ e $\Gamma_{\text{top}}$, como manda a condição natural. Os valores nodais convergem com
#   diferenças que caem cerca de 4 vezes por refinamento, ou seja, $O(h^2)$.

# %% [markdown]
# ## Verificação independente com o Firedrake (não faz parte da solução)
#
# Para conferir a implementação, resolvemos os mesmos problemas com a montagem automática do Firedrake, na mesma
# malha (o mesmo mapa de nós) e com quadratura de grau 5, e comparamos os vetores nodais.

# %%
import firedrake as fd
N = 32
Mv = P1Mesh(*mesh_arrays(N))
m = fd.UnitSquareMesh(N, N)
V = fd.FunctionSpace(m, "CG", 1)
assert np.array_equal(V.cell_node_map().values, Mv.cells)
x = fd.SpatialCoordinate(m)
ufl_u = fd.cos(np.pi * x[0]) * fd.exp(x[1])
w, v = fd.TrialFunction(V), fd.TestFunction(V)
dq = fd.dx(degree=5)
lu = {"ksp_type": "preonly", "pc_type": "lu"}

pL2 = fd.Function(V); fd.solve(w * v * dq == ufl_u * v * dq, pL2, solver_parameters=lu)
pH1 = fd.Function(V)
fd.solve((w * v + fd.inner(fd.grad(w), fd.grad(v))) * dq == (ufl_u * v + fd.inner(fd.grad(ufl_u), fd.grad(v))) * dq,
         pH1, solver_parameters=lu)
# O DG padrão do Firedrake tem nós de Gauss-Legendre, interiores ao elemento. variant="equispaced" põe os nós nos
# vértices, como na nossa base, e os valores nodais ficam comparáveis.
VD = fd.FunctionSpace(m, fd.FiniteElement("DG", m.ufl_cell(), 1, variant="equispaced"))
wd, vd = fd.TrialFunction(VD), fd.TestFunction(VD)
pDG = fd.Function(VD); fd.solve(wd * vd * dq == ufl_u * vd * dq, pDG, solver_parameters=lu)
xdg = [fd.Function(VD).interpolate(x[i]).dat.data_ro for i in (0, 1)]
cmap = VD.cell_node_map().values
assert all(np.allclose(xdg[i][cmap], Mv.x[Mv.cells][:, :, i]) for i in (0, 1))      # mesmos nós, na mesma ordem
fd_dg = pDG.dat.data_ro[cmap]

a3 = (1 + x[0] ** 2 + x[1] ** 2) * fd.inner(fd.grad(w), fd.grad(v)) * fd.dx + x[0] * x[1] * w * v * fd.dx
L3 = (x[0] + x[1]) * v * fd.dx
s3 = fd.Function(V)
fd.solve(a3 == L3, s3, bcs=[fd.DirichletBC(V, x[1] * (1 - x[1]), 1), fd.DirichletBC(V, x[0] * (1 - x[0]), 3)],
         solver_parameters=lu)
s2 = fd.Function(V)
fd.solve(fd.inner(fd.grad(w), fd.grad(v)) * fd.dx + w * v * fd.dx == v * fd.dx, s2,
         bcs=fd.DirichletBC(V, 0.0, "on_boundary"), solver_parameters=lu)
print("max |diferença| entre nossa implementação e o Firedrake:")
print(f"  P_L2 (CG1): {np.abs(project_L2_CG(Mv, u) - pL2.dat.data_ro).max():.2e}")
print(f"  P_L2 (DG1): {np.abs(project_L2_DG(Mv, u) - fd_dg).max():.2e}")
print(f"  P_H1 (CG1): {np.abs(project_H1_CG(Mv, u, gradu) - pH1.dat.data_ro).max():.2e}")
print(f"  caso 2    : {np.abs(solve_diffusion_reaction(Mv, **cases[2]) - s2.dat.data_ro).max():.2e}")
print(f"  caso 3    : {np.abs(solve_diffusion_reaction(Mv, **cases[3]) - s3.dat.data_ro).max():.2e}")

# %% [markdown]
# As diferenças ficam no nível do arredondamento (da ordem de $10^{-13}$ ou menos). A montagem própria reproduz exatamente a do
# Firedrake: mesma regra de quadratura de grau 5 nas projeções e integração exata dos coeficientes polinomiais nos
# casos 2 e 3.
