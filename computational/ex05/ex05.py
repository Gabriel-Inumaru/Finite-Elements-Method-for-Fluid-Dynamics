# %% [markdown]
# # Exercício Computacional 5 — Projeções ortogonais em $L^2$ e $H^1$
#
# Dado $u$, a projeção ortogonal $P_hu=u_h\in V_h$ na métrica de $V$ é definida por
#
# $$a(u_h,v_h)=(u_h,v_h)_V=(u,v_h)_V=\ell(v_h)\qquad\forall v_h\in V_h,$$
#
# com $(v,w)_{L^2}=\int_\Omega vw\,dx$ ou $(v,w)_{H^1}=\int_\Omega(vw+\nabla v\cdot\nabla w)\,dx$. Não há condição de contorno:
# o produto interno já é coercivo em todo o $V$. Pela ortogonalidade de Galerkin, $u-u_h\perp V_h$, e $u_h$ é o
# elemento de $V_h$ **mais próximo** de $u$ na norma de $V$.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os
import numpy as np
import matplotlib.pyplot as plt
import firedrake as fd
from firedrake.output import VTKFile
from firedrake.pyplot import tripcolor

os.makedirs("figuras", exist_ok=True)
os.makedirs("paraview", exist_ok=True)


# %% [markdown]
# ## 1. Solver da projeção

# %%
def project(u_expr, V, product="L2"):
    """Projeção ortogonal de u_expr (expressão UFL) em V com o produto interno de L2 ou H1."""
    w, v = fd.TrialFunction(V), fd.TestFunction(V)
    if product == "L2":
        a = w * v * fd.dx
        L = u_expr * v * fd.dx
    elif product == "H1":
        a = (w * v + fd.inner(fd.grad(w), fd.grad(v))) * fd.dx
        L = (u_expr * v + fd.inner(fd.grad(u_expr), fd.grad(v))) * fd.dx
    else:
        raise ValueError(product)
    uh = fd.Function(V, name=f"P_{product} u")
    fd.solve(a == L, uh, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
    return uh


def errors(u_expr, uh, qdeg=10):
    e = u_expr - uh
    eL2 = np.sqrt(fd.assemble(e * e * fd.dx(degree=qdeg)))
    eH1 = np.sqrt(eL2 ** 2 + fd.assemble(fd.inner(fd.grad(e), fd.grad(e)) * fd.dx(degree=qdeg)))
    return eL2, eH1


# %% [markdown]
# ## 2. Caso 1D: $\Omega=[0,1]$, $u=\sin(2\pi x)$
#
# ### Como ler `uh.dat.data`
#
# O vetor guarda um coeficiente por grau de liberdade. Para Lagrange (CG e DG), cada coeficiente é o valor de
# $u_h$ num nó:
#
# * **DG$k$:** cada elemento tem seus próprios $k+1$ nós, sem compartilhar com os vizinhos. São
#   $n_{\text{el}}(k+1)$ componentes. No Firedrake, por padrão, os nós de DG$k$ são os pontos de Gauss–Legendre, **interiores** ao
#   elemento: em DG1 com 2 elementos, por exemplo, $x\approx0{,}106;\ 0{,}394;\ 0{,}606;\ 0{,}894$. Os valores nas interfaces, um de
#   cada lado, só aparecem ao avaliar os polinômios. Para DG0, há um valor por elemento, no centro.
# * **CG$k$:** os nós dos vértices são compartilhados. São $n_{\text{el}}k+1$ componentes, e a continuidade é imposta
#   pelo próprio espaço.
#
# A ordem dos componentes no vetor não é necessariamente a ordem espacial. Por isso, usamos `cell_node_map()`
# (os índices dos nós de cada célula) e a posição de cada nó, obtida interpolando $x$ no mesmo espaço. Em cada
# elemento, `numpy.polyfit` de grau $k$ com os $k+1$ pares (posição, valor) reconstrói o polinômio exatamente,
# porque é uma interpolação.

# %%
def reconstruct(uh, npts=30):
    """Devolve listas (xs, ys) com o polinômio de cada elemento, a partir de uh.dat.data."""
    V = uh.function_space()
    k = V.ufl_element().degree()
    mesh = V.mesh()
    xnodes = fd.Function(V).interpolate(fd.SpatialCoordinate(mesh)[0]).dat.data_ro
    vals = uh.dat.data_ro
    cells = V.cell_node_map().values
    vcoords = mesh.coordinates.dat.data_ro
    vcells = mesh.coordinates.function_space().cell_node_map().values
    out = []
    for c, vc in zip(cells, vcells):
        a, b = sorted(vcoords[vc])
        xx = np.linspace(a, b, npts)
        if k == 0:
            yy = np.full_like(xx, vals[c[0]])
        else:
            coef = np.polyfit(xnodes[c], vals[c], k)
            yy = np.polyval(coef, xx)
        out.append((xx, yy))
    return out


nels_list = [1, 2, 4, 8, 12, 16, 32]
uex = lambda x: fd.sin(2 * np.pi * x[0])
xf = np.linspace(0, 1, 500)

cases = [("L2", "DG", 0), ("L2", "DG", 1), ("L2", "DG", 2), ("H1", "CG", 1), ("H1", "CG", 2), ("H1", "CG", 3)]
err = {}
for prod, fam, k in cases:
    fig, axs = plt.subplots(1, 7, figsize=(21, 2.8), sharey=True)
    for ax, nels in zip(axs, nels_list):
        mesh = fd.IntervalMesh(nels, 1.0)
        V = fd.FunctionSpace(mesh, fam, k)
        x = fd.SpatialCoordinate(mesh)
        uh = project(uex(x), V, prod)
        err[prod, fam, k, nels] = errors(uex(x), uh)
        ax.plot(xf, np.sin(2 * np.pi * xf), "k:", lw=1)
        for xx, yy in reconstruct(uh):
            ax.plot(xx, yy, "C0", lw=1.6)
        ax.set_title(f"{nels} el.  ({len(uh.dat.data_ro)} GL)", fontsize=9)
        ax.set_ylim(-1.3, 1.3)
    axs[0].set_ylabel(f"$P_{{{prod}}}u$, {fam}{k}")
    fig.tight_layout(); fig.savefig(f"figuras/ex05_1d_{prod}_{fam}{k}.png", dpi=110); plt.show()

# %% [markdown]
# Número de componentes de `uh.dat.data`, que confere com a contagem acima:

# %%
print(f"{'espaço':>6s} " + " ".join(f"{n:>5d}" for n in nels_list) + "   fórmula")
for fam, k in (("DG", 0), ("DG", 1), ("DG", 2), ("CG", 1), ("CG", 2), ("CG", 3)):
    dims = [fd.FunctionSpace(fd.IntervalMesh(n, 1.0), fam, k).dim() for n in nels_list]
    print(f"{fam}{k:<4d} " + " ".join(f"{d:5d}" for d in dims) + ("   nels*(k+1)" if fam == "DG" else "   nels*k+1"))

# %% [markdown]
# ### Erros e taxas

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
print(f"{'caso':>12s} " + " ".join(f"{n:>9d}" for n in nels_list) + "   taxa(16->32)")
for (prod, fam, k), mk in zip(cases, "os^ovD"):
    eL2 = np.array([err[prod, fam, k, n][0] for n in nels_list])
    eH1 = np.array([err[prod, fam, k, n][1] for n in nels_list])
    h = 1.0 / np.array(nels_list)
    ax = axs[0] if prod == "L2" else axs[1]
    e = eL2 if prod == "L2" else eH1
    ax.loglog(h, e, mk + "-", label=f"{fam}{k}")
    rate = np.log(e[-2] / e[-1]) / np.log(2.0)
    print(f"{prod+' '+fam+str(k):>12s} " + " ".join(f"{x:9.2e}" for x in e) + f"   {rate:5.2f}")
axs[0].set_title(r"$\|u-P_{L^2}u\|_{L^2}$ (DG)"); axs[1].set_title(r"$\|u-P_{H^1}u\|_{H^1}$ (CG)")
for ax in axs:
    ax.set_xlabel("h"); ax.grid(which="both", alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig("figuras/ex05_1d_erros.png", dpi=130); plt.show()

# %% [markdown]
# **Discussão (1D).**
#
# * **Projeção $L^2$ em DG$k$.** Como não há continuidade, a projeção se desacopla: em cada elemento,
#   $u_h|_K$ é a projeção $L^2(K)$ de $u$ em $\mathbb P_k(K)$. Em DG0, isso é a **média** de $u$ no elemento
#   (Figura 5.3). Com 1 elemento ela vale 0, e com 2 elementos vale $\pm2/\pi$. Os saltos entre elementos
#   diminuem com o refinamento. O erro em $L^2$ cai como $O(h^{k+1})$: as taxas medidas ficam perto de 1, 2 e 3.
# * **Projeção $H^1$ em CG$k$.** A matriz é a de massa mais a de rigidez, e o resultado é contínuo. Com 1 elemento
#   e $k=1$, a projeção é uma reta. Por simetria ($u$ é ímpar em torno de $x=1/2$), ela também é ímpar em torno de
#   $1/2$, mas não interpola $u$ nas pontas. O erro em $H^1$ cai como $O(h^k)$: taxas $\approx$ 1, 2 e 3. É uma ordem a
#   menos que em $L^2$, porque a norma $H^1$ mede a derivada.
# * **Malhas muito grossas.** Com poucos elementos, o espaço não "vê" a onda: a projeção em DG0 com 1 elemento e a projeção em
#   CG1 com 1 ou 2 elementos são nulas ou quase nulas, e o erro é praticamente a norma de $u$. As taxas
#   assintóticas só aparecem quando há alguns elementos por comprimento de onda.

# %% [markdown]
# ## 3. Caso 2D: $\Omega=[0,1]^2$, $u=\sin(\pi x_1)\sin(\pi x_2)$
#
# Projeção $L^2$ em DG0 (médias por elemento) e projeção $H^1$ em CG1. Os arquivos `.pvd` estão em `paraview/`.

# %%
fig, axs = plt.subplots(2, 3, figsize=(14, 8.4))
print(f"{'N':>4s} {'||u-P_L2 u||_L2 (DG0)':>24s} {'||u-P_H1 u||_H1 (CG1)':>24s} {'||u-P_H1 u||_L2 (CG1)':>24s}")
for j, N in enumerate((4, 8, 32)):
    mesh = fd.UnitSquareMesh(N, N)
    x = fd.SpatialCoordinate(mesh)
    u2 = fd.sin(np.pi * x[0]) * fd.sin(np.pi * x[1])
    uL2 = project(u2, fd.FunctionSpace(mesh, "DG", 0), "L2")
    uH1 = project(u2, fd.FunctionSpace(mesh, "CG", 1), "H1")
    VTKFile(f"paraview/proj2d_L2_DG0_N{N}.pvd").write(uL2)
    VTKFile(f"paraview/proj2d_H1_CG1_N{N}.pvd").write(uH1)
    eA = errors(u2, uL2)[0]; eB = errors(u2, uH1)
    print(f"{N:4d} {eA:24.3e} {eB[1]:24.3e} {eB[0]:24.3e}")
    for i, (uh, t) in enumerate(((uL2, "$P_{L^2}u$ em DG0"), (uH1, "$P_{H^1}u$ em CG1"))):
        ax = axs[i, j]
        c = tripcolor(uh, axes=ax, cmap="viridis", vmin=0, vmax=1, shading="flat" if i == 0 else "gouraud")
        ax.set_aspect("equal"); ax.set_title(f"{t}, {N}x{N}"); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(c, ax=axs, shrink=0.8)
fig.savefig("figuras/ex05_2d.png", dpi=110); plt.show()

# %% [markdown]
# **Discussão (2D).** A projeção em DG0 é uma função "em degraus", com o valor médio de $u$ em cada triângulo, e
# erro $O(h)$ em $L^2$. A projeção $H^1$ em CG1 é contínua e afim por triângulo. Seu erro é $O(h)$ em $H^1$ e
# $O(h^2)$ em $L^2$. Em $L^2$ ela é muito melhor do que a DG0, mesmo não sendo a melhor aproximação nessa norma.
#
# A projeção $H^1$ também não força $u_h=0$ no contorno, já que não há condição de contorno. Como
# $(u-u_h,v_h)_{H^1}=0$ para todo $v_h$, incluindo os que não se anulam no contorno, $u_h$ fica ligeiramente diferente
# de zero nas bordas nas malhas grossas. O efeito some com o refinamento. Essa é a diferença entre a projeção $H^1$
# e a solução de Galerkin de um problema de Dirichlet.
