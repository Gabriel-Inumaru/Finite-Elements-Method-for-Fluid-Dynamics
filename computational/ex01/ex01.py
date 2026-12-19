# %% [markdown]
# # Exercício Computacional 1 — Escoamento desenvolvido num duto quadrado
#
# Problema (cap. 1 das notas): dado $\Omega=[0,1]^2$, encontrar $u$ (velocidade axial) tal que
#
# $$-\nabla\cdot(\mu\nabla u) = f \ \text{em } \Omega,\qquad u = 0 \ \text{em } \partial\Omega,$$
#
# com $f=1$ (gradiente de pressão adimensional). A formulação discreta é: achar $u_h\in V_h\subset H^1_0(\Omega)$ tal que
# $\int_\Omega \mu\nabla u_h\cdot\nabla v_h\,dx=\int_\Omega f v_h\,dx$ para todo $v_h\in V_h$.
#
# O item 5 (malha não retangular com Gmsh) é **opcional** e não foi feito.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
import matplotlib.pyplot as plt
import firedrake as fd
from firedrake.output import VTKFile
from firedrake.pyplot import tripcolor

import os
os.makedirs("figuras", exist_ok=True)
os.makedirs("paraview", exist_ok=True)

# %% [markdown]
# ## 1. Inspeção do código (`basic_poisson.py`)
#
# O script base (cópia em `basic_poisson.py`) foi rodado sem alterações de lógica. Respostas às perguntas do item:
#
# * **Malha.** `fd.RectangleMesh(32, 32, 1, 1)` divide $\Omega$ em $32\times 32$ quadrados e cada quadrado em 2 triângulos.
#   As entidades geométricas são vértices (dimensão 0), arestas (dimensão 1) e células (dimensão 2), além das
#   relações de incidência entre elas (quais vértices formam cada célula etc.). As arestas do contorno recebem
#   marcadores 1–4 (esquerda, direita, baixo, cima), usados em `DirichletBC` e em `ds(tag)`.
# * **Função discreta.** Uma `fd.Function` é um vetor de coeficientes $U_i$ (os graus de liberdade) junto com a base
#   $\{\varphi_i\}$: $u_h(x)=\sum_i U_i\varphi_i(x)$. Para P1, há um grau de liberdade por vértice e $U_i=u_h(x_i)$.
# * **Espaço.** `fd.FunctionSpace(msh, "CG", 1)` é o espaço das funções contínuas e afins em cada triângulo,
#   $V_h=\{v\in C^0(\bar\Omega): v|_K\in\mathbb P_1(K)\}$, de dimensão igual ao número de vértices.
#
# A célula abaixo confirma esses números para a malha $32\times32$.

# %%
msh = fd.RectangleMesh(32, 32, 1.0, 1.0)
V = fd.FunctionSpace(msh, "CG", 1)
print("vértices :", msh.num_vertices())
print("arestas  :", msh.num_edges())
print("células  :", msh.num_cells())
print("dim V_h  :", V.dim(), " (= número de vértices = 33^2 =", 33**2, ")")
print("marcadores de contorno:", sorted(msh.exterior_facets.unique_markers))


# %% [markdown]
# ## 2–4. Solver com viscosidade variável
#
# A função abaixo monta e resolve o problema para um $\mu$ dado, e calcula
#
# * o campo de tensão cisalhante $\boldsymbol\tau=\mu\nabla u_h$ e sua norma $\|\boldsymbol\tau\|_2$ interpolada em DG0;
# * a tensão total na parede $W_{ss}=\int_{\partial\Omega}\boldsymbol\tau\cdot\mathbf n\,ds$.
#
# **Verificação.** Integrando a EDP em $\Omega$ e usando o teorema da divergência,
# $W_{ss}=\int_{\partial\Omega}\mu\nabla u\cdot\mathbf n\,ds=\int_\Omega\nabla\cdot(\mu\nabla u)\,dx=-\int_\Omega f\,dx=-1$,
# **para qualquer** $\mu$. Isso serve de teste: o valor discreto deve tender a $-1$ com o refinamento.

# %%
def mu_const(x):
    return fd.Constant(1.0)


def mu_var(x):
    # Eq. (1.36): pico gaussiano no centro do domínio
    return 0.01 + fd.exp(-100.0 * ((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2))


def solve_duct(N, mu_fun, quad=False, degree=1):
    msh = fd.RectangleMesh(N, N, 1.0, 1.0, quadrilateral=quad)
    V = fd.FunctionSpace(msh, "CG", degree)
    u, v = fd.TrialFunction(V), fd.TestFunction(V)
    x = fd.SpatialCoordinate(msh)
    mu = mu_fun(x)
    f = fd.Constant(1.0)
    a = fd.inner(mu * fd.grad(u), fd.grad(v)) * fd.dx
    L = f * v * fd.dx
    bc = fd.DirichletBC(V, 0.0, "on_boundary")
    ud = fd.Function(V, name="u")
    fd.solve(a == L, ud, bcs=bc, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})

    tau = mu * fd.grad(ud)
    Vstress = fd.FunctionSpace(msh, "DG", 0)
    tau_mag = fd.Function(Vstress, name="|tau|").interpolate(fd.sqrt(fd.dot(tau, tau)))
    n = fd.FacetNormal(msh)
    Wss = fd.assemble(fd.inner(tau, n) * fd.ds)
    return dict(msh=msh, u=ud, tau=tau_mag, Wss=Wss, mu=mu,
                umax=ud.dat.data_ro.max(), ndof=V.dim())


# %% [markdown]
# ### Item 2: $\mu$ constante × $\mu(\mathbf x)$ (malha $64\times 64$, triângulos)

# %%
r_c = solve_duct(64, mu_const)
r_v = solve_duct(64, mu_var)
print(f"mu = 1     : max u = {r_c['umax']:.6f}   W_ss = {r_c['Wss']:.6f}")
print(f"mu = mu(x) : max u = {r_v['umax']:.6f}   W_ss = {r_v['Wss']:.6f}")

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
Q0 = fd.FunctionSpace(r_v["msh"], "CG", 1)
muf = fd.Function(Q0).interpolate(r_v["mu"])
for ax, fun, tit in zip(axs, [muf, r_c["u"], r_v["u"]],
                        [r"$\mu(\mathbf{x})$", r"$u_h$, $\mu=1$", r"$u_h$, $\mu(\mathbf{x})$"]):
    c = tripcolor(fun, axes=ax, cmap="viridis")
    fig.colorbar(c, ax=ax)
    ax.set_title(tit); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig("figuras/ex01_mu_solucoes.png", dpi=130)
plt.show()

VTKFile("paraview/u_mu_var.pvd").write(r_v["u"])

# %% [markdown]
# Com $\mu=1$ o perfil é o clássico do duto quadrado ($u_{\max}\approx0{,}0737$). Com $\mu(\mathbf x)$ o fluido é muito
# pouco viscoso ($\mu\approx0{,}01$) em quase todo o domínio, e a velocidade fica cerca de 84 vezes maior
# ($u_{\max}\approx 6{,}2$). O perfil também fica mais achatado no centro (aspecto de "plug"): perto das paredes,
# onde $\mu$ é pequeno, $u$ sobe rápido, e no centro, onde $\mu\approx 1$, o gradiente fica pequeno.

# %% [markdown]
# ### Item 3: refinamento e forma dos elementos
#
# Resolvemos com $N\times N$, $N=16,32,64,128$, com triângulos e com quadriláteros (Q1). Como não temos solução
# exata, acompanhamos $u_{\max}$ e $W_{ss}$ (cujo valor exato é $-1$).

# %%
rows = []
for quad in (False, True):
    for N in (16, 32, 64, 128):
        r = solve_duct(N, mu_var, quad=quad)
        rows.append((("quad" if quad else "tri"), N, r["ndof"], r["umax"], r["Wss"]))
print(f"{'célula':6s} {'N':>4s} {'GL':>7s} {'max u_h':>12s} {'W_ss':>12s} {'|W_ss+1|':>10s}")
for c, N, nd, um, w in rows:
    print(f"{c:6s} {N:4d} {nd:7d} {um:12.6f} {w:12.6f} {abs(w+1):10.2e}")

# %%
fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
for i, quad in enumerate((False, True)):
    for j, N in enumerate((16, 32, 64, 128)):
        r = solve_duct(N, mu_var, quad=quad)
        ax = axs[i, j]
        tripcolor(r["u"], axes=ax, cmap="viridis", vmin=0, vmax=6.3)
        ax.set_title(f"{'quadriláteros' if quad else 'triângulos'} {N}x{N}")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig("figuras/ex01_refinamento.png", dpi=110)
plt.show()

# corte em y = 0.5 para ver o pico de mu
xs = np.linspace(0, 1, 401)
fig, ax = plt.subplots(figsize=(7, 4))
for quad, ls in ((False, "-"), (True, "--")):
    for N in (16, 32, 128):
        r = solve_duct(N, mu_var, quad=quad)
        ax.plot(xs, [r["u"].at((xx, 0.5)) for xx in xs], ls, label=f"{'quad' if quad else 'tri'} {N}")
ax.set_xlabel("x (y = 0,5)"); ax.set_ylabel("$u_h$"); ax.legend(ncol=2); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figuras/ex01_corte.png", dpi=130)
plt.show()

# %% [markdown]
# **Discussão.** O pico de $\mu$ tem largura $\sim 0{,}1$ ($e^{-100r^2}$ cai a $e^{-1}$ em $r=0{,}1$). Em $16\times16$
# ($h=0{,}0625$) ele é resolvido por apenas 2–3 elementos, e a solução ainda muda visivelmente. A partir de
# $64\times64$ as curvas praticamente coincidem: $u_{\max}$ estabiliza na 3ª–4ª casa. Triângulos e quadriláteros
# convergem para o mesmo valor. Com o mesmo $N$ os quadriláteros (Q1) têm o mesmo número de graus de liberdade, mas a
# solução é um pouco diferente nas malhas grossas, porque Q1 contém o termo bilinear $xy$ e o triângulo não.
# O valor de $W_{ss}$ se aproxima de $-1$ nos dois casos, com erro $|W_{ss}+1|\approx 2h$ (cai à metade a cada
# refinamento). O motivo é que o fluxo $\mu\nabla u_h\cdot\mathbf n$ usa um gradiente constante por elemento (P1).
# Na tabela, o erro de $W_{ss}$ é o mesmo para $\mu=1$ e para $\mu(\mathbf x)$ na mesma malha
# ($-0{,}968994$ em $64\times64$ nos dois casos). Ele depende só da faixa de elementos junto à parede, e não de $\mu$:
# numericamente, $W_{ss,h}+1\approx\int_\Omega f\,\varphi_B\,dx$, em que $\varphi_B$ é a soma das funções de base dos nós de contorno.
# Um fluxo calculado de forma variacional (consistente), $\int_{\partial\Omega}\mu\partial_n u\,v\,ds = a(u_h,v)-\int f v$ com $v=1$,
# daria exatamente $-1$.

# %% [markdown]
# ### Item 4: tensão cisalhante e tensão total na parede

# %%
r = solve_duct(128, mu_var)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
c = tripcolor(r["u"], axes=axs[0], cmap="viridis"); fig.colorbar(c, ax=axs[0]); axs[0].set_title("$u_h$")
c = tripcolor(r["tau"], axes=axs[1], cmap="inferno"); fig.colorbar(c, ax=axs[1])
axs[1].set_title(r"$\|\boldsymbol{\tau}\|_2$ (DG0)")
for ax in axs: ax.set_aspect("equal")
fig.tight_layout(); fig.savefig("figuras/ex01_tensao.png", dpi=130)
plt.show()
VTKFile("paraview/tau_mu_var.pvd").write(r["tau"])
print(f"W_ss (128x128, mu(x)) = {r['Wss']:.6f}   (exato: -1)")

# %% [markdown]
# **Discussão.** A tensão cisalhante é máxima no meio de cada parede, onde o gradiente de velocidade é maior, e
# nula nos cantos, onde $u$ é zero nas duas paredes que se encontram. No centro, $\nabla u = 0$ por simetria, e então
# $\boldsymbol\tau=0$. Apesar de $u$ ser 84 vezes maior do que no caso $\mu=1$, $\|\boldsymbol\tau\|$ tem a mesma ordem
# (máximo $\approx0{,}33$). Isso acontece porque $\nabla\cdot\boldsymbol\tau=-f$ fixa o balanço de forças:
# é a tensão, e não a velocidade, que o gradiente de pressão determina.
#
# $W_{ss}$ é negativo porque $u$ diminui em direção à parede ($\nabla u\cdot\mathbf n<0$). Seu valor é
# $-\int_\Omega f\,dx=-1$: a força total do gradiente de pressão é equilibrada pelo atrito nas paredes,
# qualquer que seja $\mu$. Isso confirma a implementação.

# %% [markdown]
# Arquivos para o ParaView: `paraview/u_mu_var.pvd` e `paraview/tau_mu_var.pvd`.
