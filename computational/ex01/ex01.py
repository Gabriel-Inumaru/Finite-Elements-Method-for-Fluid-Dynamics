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
# A função `solver_poisson` é a do notebook do professor (`codigos-professor/02_basic_poisson_norm.ipynb`), sem alterações.
# Ela generaliza o `basic_poisson.py`: # monta e resolve o problema para um $\mu$ dado, e calcula
#
# * o campo de tensão cisalhante $\boldsymbol\tau=\mu\nabla u_h$ e sua norma $\|\boldsymbol\tau\|_2$ projetada em DG0;
# * a tensão total na parede $W_{ss}=\int_{\partial\Omega}\boldsymbol\tau\cdot\mathbf n\,ds$.
#
# **Verificação.** Integrando a EDP em $\Omega$ e usando o teorema da divergência,
# $W_{ss}=\int_{\partial\Omega}\mu\nabla u\cdot\mathbf n\,ds=\int_\Omega\nabla\cdot(\mu\nabla u)\,dx=-\int_\Omega f\,dx=-1$,
# **para qualquer** $\mu$. Isso serve de teste: o valor discreto deve tender a $-1$ com o refinamento.

# %%
def solver_poisson(mesh, domain_geo,mu_expression, flag_gmsh = False):

  # Extract the spatial domain coordinates
  x  = fd.SpatialCoordinate(mesh)

  # Finite element space
  CG1 = fd.FunctionSpace(mesh, "CG", degree = 1)  # Continuous pieciwise linear functions
  DG0 = fd.FunctionSpace(mesh, "DG", degree = 0)  # Discontinuous pieciwise constant functions

  # Test and Trial functions
  u = fd.TrialFunction(CG1)
  v = fd.TestFunction(CG1)

  # Boundary conditions
  u_boundary = fd.Constant(0.0)
  bc = fd.DirichletBC(CG1, u_boundary, "on_boundary")

  # Source term
  f = fd.Constant(1.0)

  # Permeability
  if mu_expression == 'constant':
    mu_exp = fd.Constant(1.0)
    mu = fd.Function(CG1)
    mu.interpolate(mu_exp)

  elif mu_expression == 'gaussian':
    mu = fd.Function(CG1)
    A = fd.Constant(0.01)
    B = fd.Constant(100)

    if domain_geo == 'square':
      mu_exp = A + fd.exp(-B*((x[0]-0.5)**2 + (x[1]-0.5)**2))
      mu.interpolate(mu_exp)

    elif domain_geo == 'disk':
      mu_exp = A + fd.exp(-B*((x[0])**2 + (x[1])**2))
      mu.interpolate(mu_exp)

    else:
      raise ValueError("domain_geo not recognized")

  else:
    raise ValueError("mu_expression not recognized")

  # Bilinear form (lhs) and linear form (rhs)
  a  = fd.inner(mu_exp * fd.grad(u), fd.grad(v)) * fd.dx
  L  = fd.inner(f, v) * fd.dx

  # Solve the problem
  uh = fd.Function(CG1)
  opts={"ksp_type": "preonly", "pc_type": "lu"}
  fd.solve(a==L, uh, bcs=[bc], solver_parameters=opts)

  # Compute the shear stress
  tau = mu_exp*fd.grad(uh)
  tau_norm2 = fd.project(fd.sqrt(fd.inner(tau,tau)), DG0)

  # Compute the wall shear stress
  n = fd.FacetNormal(mesh)
  Wss = (fd.inner(tau,n) * fd.ds if flag_gmsh == False else fd.inner(tau,n) * fd.ds(0))
  # print(f'Wall shear stress: {fd.assemble(Wss)}')

  # Computing some norms
  # Using firedrake functions
  uh_L2 = fd.norm(uh, 'L2')
  uh_H1 = fd.norm(uh, 'H1')

  # Programming manually
  L2_norm = np.sqrt(fd.assemble(fd.inner(uh,uh)*fd.dx))
  # H1_norm = np.sqrt(fd.assemble((fd.inner(uh,uh) + fd.inner(fd.grad(uh),fd.grad(uh)))*fd.dx))
  H1_norm = np.sqrt(fd.assemble((fd.inner(uh,uh) + uh.dx(0)**2 + uh.dx(1)**2)*fd.dx))

  return uh, mu, tau_norm2 , Wss, uh_L2, uh_H1, L2_norm, H1_norm


def solve_duct(N, mu_expression, quad=False):
    """Resolve com a solver_poisson numa malha N x N e reúne o que é usado abaixo."""
    mesh = fd.RectangleMesh(N, N, 1, 1, quadrilateral=quad)
    uh, mu, tau_norm2, Wss, *normas = solver_poisson(mesh, 'square', mu_expression)
    return dict(u=uh, mu=mu, tau=tau_norm2, Wss=fd.assemble(Wss),
                umax=uh.dat.data_ro.max(), ndof=uh.function_space().dim())


# %% [markdown]
# ### Item 2: $\mu$ constante × $\mu(\mathbf x)$ (malha $64\times 64$, triângulos)

# %%
r_c = solve_duct(64, 'constant')
r_v = solve_duct(64, 'gaussian')
print(f"mu = 1     : max u = {r_c['umax']:.6f}   W_ss = {r_c['Wss']:.6f}")
print(f"mu = mu(x) : max u = {r_v['umax']:.6f}   W_ss = {r_v['Wss']:.6f}")

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, fun, tit in zip(axs, [r_v["mu"], r_c["u"], r_v["u"]],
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
        r = solve_duct(N, 'gaussian', quad=quad)
        rows.append((("quad" if quad else "tri"), N, r["ndof"], r["umax"], r["Wss"]))
print(f"{'célula':6s} {'N':>4s} {'GL':>7s} {'max u_h':>12s} {'W_ss':>12s} {'|W_ss+1|':>10s}")
for c, N, nd, um, w in rows:
    print(f"{c:6s} {N:4d} {nd:7d} {um:12.6f} {w:12.6f} {abs(w+1):10.2e}")

# %%
fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
for i, quad in enumerate((False, True)):
    for j, N in enumerate((16, 32, 64, 128)):
        r = solve_duct(N, 'gaussian', quad=quad)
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
        r = solve_duct(N, 'gaussian', quad=quad)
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
r = solve_duct(128, 'gaussian')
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
