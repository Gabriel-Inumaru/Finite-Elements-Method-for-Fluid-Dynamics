# %% [markdown]
# # Exercício Computacional 2 — Normas em $L^2(\Omega)$ e $H^1(\Omega)$
#
# Lembrando as definições (Eq. 2.14–2.15 das notas):
#
# $$\|u\|_{L^2(\Omega)}^2=\int_\Omega u^2\,dx,\qquad
#   \|u\|_{H^1(\Omega)}^2=\int_\Omega u^2\,dx+\int_\Omega|\nabla u|^2\,dx .$$
#
# Para campos vetoriais $\mathbf u$, $u^2$ vira $\mathbf u\cdot\mathbf u$ e $|\nabla u|^2$ vira $\nabla\mathbf u:\nabla\mathbf u=\sum_{i,j}(\partial_j u_i)^2$.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os
import numpy as np
import matplotlib.pyplot as plt
import firedrake as fd

os.makedirs("figuras", exist_ok=True)


# %% [markdown]
# ## 1. Normas da solução $u_d$ do Exercício 1
#
# Resolvemos de novo o problema do duto ($-\nabla\cdot(\mu\nabla u)=1$, $u=0$ no contorno) e calculamos as normas
# com a `solver_poisson` do notebook do professor (`codigos-professor/02_basic_poisson_norm.ipynb`). Fazemos isso de duas formas: (a) com `inner`, (b) escrevendo as derivadas componente a componente (`ud.dx(0)`, `ud.dx(1)`).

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


def norms_inner(ud):
    L2sq = fd.assemble(fd.inner(ud, ud) * fd.dx)
    gradterms = fd.inner(fd.grad(ud), fd.grad(ud)) * fd.dx
    H1sq = L2sq + fd.assemble(gradterms)
    return np.sqrt(L2sq), np.sqrt(H1sq)


def norms_components(ud):
    L2sq = fd.assemble(ud * ud * fd.dx)
    gradterms = (ud.dx(0) ** 2 + ud.dx(1) ** 2) * fd.dx
    H1sq = L2sq + fd.assemble(gradterms)
    return np.sqrt(L2sq), np.sqrt(H1sq)


for variable_mu in (False, True):
    print("mu(x) da Eq. (1.36)" if variable_mu else "mu = 1")
    mu_expression = 'gaussian' if variable_mu else 'constant'
    print(f"  {'N':>4s} {'elementos':>9s} {'L2 (inner)':>12s} {'L2 (comp.)':>12s} {'H1 (inner)':>12s} {'H1 (comp.)':>12s}")
    for N in (4, 8, 16, 32, 64, 128):
        msh = fd.RectangleMesh(N, N, 1, 1, quadrilateral=False)
        ud, mu, tau_norm2, Wss, uh_L2, uh_H1, L2_norm, H1_norm = solver_poisson(msh, 'square', mu_expression)
        a, b = norms_inner(ud)
        c, d = norms_components(ud)
        assert np.allclose([a, b, a, b], [uh_L2, uh_H1, L2_norm, H1_norm])   # fd.norm e normas da solver_poisson
        print(f"  {N:4d} {msh.num_cells():9d} {a:12.6e} {c:12.6e} {b:12.6e} {d:12.6e}")

# %% [markdown]
# **Discussão.** As duas formas de escrever a integral dão o mesmo número até o último dígito, como esperado: para um
# escalar, `inner(grad u, grad u)` é exatamente $(\partial_x u)^2+(\partial_y u)^2$.
#
# Com o refinamento, as normas convergem para as da solução exata. Para $\mu=1$, $\|u\|_{L^2}\approx0{,}0413$ e
# $\|u\|_{H^1}\approx0{,}192$, e quase toda a norma $H^1$ vem do gradiente. Para $\mu(\mathbf x)$, as duas normas
# são cerca de 96 vezes maiores, porque o fluido é muito menos viscoso.
#
# A diferença entre duas malhas consecutivas cai cerca de 4 vezes a cada refinamento, nas duas normas. Na $H^1$ isso
# pode surpreender, já que o erro $\|\nabla(u-u_h)\|$ é só $O(h)$. A explicação é a ortogonalidade de Galerkin: com
# $a(u,v)=\int\mu\nabla u\cdot\nabla v$, vale $a(u,u)-a(u_h,u_h)=a(u-u_h,u-u_h)=O(h^2)$. A *norma* da solução discreta
# converge, portanto, com o quadrado da taxa do erro.
#
# As normas são sempre menores do que o limite. Isso também segue da identidade acima, já que $a(u_h,u_h)\le a(u,u)$.

# %% [markdown]
# ## 2. Campo vetorial $\mathbf u=[\sin x_1\sin x_2,\ \cos x_1\cos x_2]^\top$ em $\Omega=[0,1]^2$
#
# **Valor exato.** Com $s=\int_0^1\sin^2t\,dt=\tfrac12-\tfrac{\sin 2}{4}$ e $c=\int_0^1\cos^2t\,dt=\tfrac12+\tfrac{\sin2}{4}$,
# e como as integrais se separam em $x_1$ e $x_2$:
#
# $$\|\mathbf u\|_{L^2}^2=s^2+c^2,\qquad
#   \|\nabla\mathbf u\|_{L^2}^2=\underbrace{cs}_{(\partial_1u_1)^2}+\underbrace{sc}_{(\partial_2u_1)^2}+\underbrace{sc}_{(\partial_1u_2)^2}+\underbrace{cs}_{(\partial_2u_2)^2}=4sc,$$
#
# logo $\|\mathbf u\|_{H^1}^2=s^2+c^2+4sc$.
#
# Calculamos as normas (a) com `inner`, que para tensores é a dupla contração $\nabla\mathbf u:\nabla\mathbf u$, e (b) somando as
# quatro derivadas à mão. Fazemos isso para $\mathbf u$ interpolado em espaços vetoriais P1 e P2 cada vez mais finos.

# %%
s = 0.5 - np.sin(2.0) / 4
c = 0.5 + np.sin(2.0) / 4
L2_ex = np.sqrt(s ** 2 + c ** 2)
H1_ex = np.sqrt(s ** 2 + c ** 2 + 4 * s * c)
print(f"exato: ||u||_L2 = {L2_ex:.12f}   ||u||_H1 = {H1_ex:.12f}\n")


def vec_norms(N, deg):
    msh = fd.UnitSquareMesh(N, N)
    x = fd.SpatialCoordinate(msh)
    W = fd.VectorFunctionSpace(msh, "CG", deg)
    u = fd.Function(W).interpolate(fd.as_vector([fd.sin(x[0]) * fd.sin(x[1]), fd.cos(x[0]) * fd.cos(x[1])]))
    # (a) com inner
    L2a = fd.assemble(fd.inner(u, u) * fd.dx)
    H1a = L2a + fd.assemble(fd.inner(fd.grad(u), fd.grad(u)) * fd.dx)
    # (b) componente a componente
    u1, u2 = u[0], u[1]
    L2b = fd.assemble((u1 ** 2 + u2 ** 2) * fd.dx)
    H1b = L2b + fd.assemble((u1.dx(0) ** 2 + u1.dx(1) ** 2 + u2.dx(0) ** 2 + u2.dx(1) ** 2) * fd.dx)
    return np.sqrt([L2a, L2b, H1a, H1b])


print(f"{'grau':>4s} {'N':>4s} {'L2 inner':>14s} {'L2 comp.':>14s} {'H1 inner':>14s} {'H1 comp.':>14s} {'erro L2':>9s} {'erro H1':>9s}")
for deg in (1, 2):
    for N in (2, 4, 8, 16, 32, 64):
        L2a, L2b, H1a, H1b = vec_norms(N, deg)
        print(f"{deg:4d} {N:4d} {L2a:14.10f} {L2b:14.10f} {H1a:14.10f} {H1b:14.10f} "
              f"{abs(L2a-L2_ex):9.2e} {abs(H1a-H1_ex):9.2e}")

# %% [markdown]
# **Discussão.** De novo, `inner` e a soma manual coincidem. Para campos matriciais, `inner(A,B)` é a contração dupla
# $A:B=\sum_{ij}A_{ij}B_{ij}$, que é exatamente a soma dos quadrados das quatro derivadas. A diferença entre a norma
# calculada e a exata vem só da interpolação de $\mathbf u$ no espaço discreto, e ela cai com $h$: mais rápido em P2
# do que em P1.

# %% [markdown]
# ## 3. Produto interno de $\sin(mx)$ e $\sin(nx)$ em $[-\pi,\pi]$
#
# **À mão.** Com $\sin a\sin b=\tfrac12[\cos(a-b)-\cos(a+b)]$, para $m,n\in\mathbb N$:
#
# * se $m\neq n$: $\displaystyle\int_{-\pi}^{\pi}\sin(mx)\sin(nx)\,dx=\tfrac12\Big[\tfrac{\sin((m-n)x)}{m-n}-\tfrac{\sin((m+n)x)}{m+n}\Big]_{-\pi}^{\pi}=0$;
# * se $m=n$: $\displaystyle\int_{-\pi}^{\pi}\sin^2(mx)\,dx=\tfrac12\int_{-\pi}^{\pi}(1-\cos 2mx)\,dx=\pi$.
#
# Ou seja, $(\sin mx,\sin nx)_{L^2(-\pi,\pi)}=\pi\,\delta_{mn}$: as funções seno formam um sistema ortogonal.
#
# **No Firedrake.** Usamos a função `orthogonality` do professor, com o número de elementos e o grau como argumentos. Interpolamos $u$ e $v$ em P1 (e P2) numa malha de $N$ elementos e montamos $\int u_h v_h\,dx$.

# %%
def orthogonality(m,n,N=64,degree=1):
  # Define limits of the interval
  Xi, Xf = -np.pi, np.pi
  # Define the finite element mesh
  mesh = fd.IntervalMesh(N, Xi, Xf)
  # Extract the coordinates
  x = fd.SpatialCoordinate(mesh)

  # Define the finite element space
  CG1 = fd.FunctionSpace(mesh, "CG", degree = degree)

  # Define the two functions
  u, v =  fd.Function(CG1), fd.Function(CG1)
  u.interpolate(fd.sin(m*x[0]))
  v.interpolate(fd.sin(n*x[0]))

  # Compute the L2-inner product of u and v
  uv_L2inner = fd.assemble(fd.inner(u,v)*fd.dx)

  # Extract the values of x, u and v
  x_values = mesh.coordinates.dat.data
  u_values = u.dat.data
  v_values = v.dat.data

  return x_values, u_values, v_values, uv_L2inner


pairs = [(1, 1), (1, 2), (2, 2), (3, 5), (4, 4)]
Ns = [4, 8, 16, 32, 64, 128, 256]
fig, ax = plt.subplots(figsize=(7, 4.5))
for deg, mk in ((1, "o-"), (2, "s--")):
    print(f"Lagrange P{deg}")
    print(f"  {'(m,n)':>7s} " + " ".join(f"N={N:<9d}" for N in Ns) + "  exato")
    for (m, n) in pairs:
        exact = np.pi if m == n else 0.0
        vals = [orthogonality(m, n, N, deg)[3] for N in Ns]
        print(f"  {str((m, n)):>7s} " + " ".join(f"{v:<11.3e}" for v in vals) + f"  {exact:.6f}")
        if m == n:
            ax.loglog([2 * np.pi / N for N in Ns], [abs(v - exact) for v in vals], mk, label=f"P{deg}, m=n={m}")
ax.set_xlabel("h"); ax.set_ylabel(r"$|(u_h,v_h)-\pi|$"); ax.grid(which="both", alpha=.3); ax.legend()
ax.set_title(r"Erro em $(\sin mx,\sin mx)_{L^2}$")
fig.tight_layout(); fig.savefig("figuras/ex02_produto_interno.png", dpi=130)
plt.show()

# %% [markdown]
# **Discussão.**
#
# * **$m\ne n$.** Assim que a malha resolve as duas funções, o resultado é zero até o arredondamento ($10^{-16}$).
#   Em malhas grossas isso falha: para $(m,n)=(3,5)$ com $N=4$ ou $8$, o produto discreto vale $-2{,}09$ e $-1{,}35$.
#   A interpolação não distingue $\sin 3x$ de $\sin 5x$ nos poucos nós disponíveis (*aliasing*).
# * **$m=n$.** O valor converge para $\pi$, com taxa medida 2,00 em P1 e 4,00 em P2. Escrevendo
#   $\|I_hu\|^2-\|u\|^2=2(u,I_hu-u)+\|I_hu-u\|^2$, o termo dominante é o cruzado. Em P1, o erro de interpolação
#   em cada elemento é $\approx-\tfrac{h^2}{8}u''$ vezes uma parábola de média não nula, o que dá $O(h^2)$. Em P2, o erro
#   local é $\propto h^3u^{(3)}$ vezes um polinômio cúbico de média nula no elemento. A integral contra $u$ ganha
#   mais uma ordem, e o resultado é $O(h^4)$, um pouco melhor do que a taxa $O(h^3)$ do erro de interpolação em $L^2$.
# * **Malhas muito grossas.** Com $N=4$ e $m=4$, ou $N=8$ e $m=4$ em P1, os nós caem exatamente nos zeros de
#   $\sin(4x)$. A função interpolada é nula, e o produto também. Isso mostra que a malha precisa de vários
#   elementos por comprimento de onda.
