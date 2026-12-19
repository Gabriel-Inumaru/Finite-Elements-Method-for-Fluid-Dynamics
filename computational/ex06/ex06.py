# %% [markdown]
# # Exercício Computacional 6 — Convergência da solução de elementos finitos
#
# $\Omega=[0,1]^2$, $-\nabla\cdot(\mu\nabla u)=f$, $u=u_B$ em $\partial\Omega$, com a solução manufaturada
#
# $$u=\sin(2\pi x_1)\sin(2\pi x_2),\qquad \mu=1+\cos(2\pi x_1)\cos(2\pi x_2),$$
#
# e $f=-\nabla\cdot(\mu\nabla u)$ calculado simbolicamente pela UFL. Estudamos os erros
# $e_{L^2}=\|u-u_h\|_{L^2}\sim h^p$, $e_{H^1}=\|u-u_h\|_{H^1}\sim h^q$ e $e_\int=|\int_\Omega u-\int_\Omega u_h|\sim h^r$
# ao refinar a malha, ao aumentar o grau $k$ e ao trocar triângulos por quadriláteros.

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
# ## 1. Função que resolve e mede os erros
#
# Dois cuidados:
#
# * A condição de Dirichlet é a própria solução exata: `DirichletBC(V, uex, "on_boundary")`. Ela interpola
#   $u$ nos nós de contorno (aqui $u=0$ no contorno, mas o código serve para qualquer $u$).
# * As integrais de erro usam uma quadratura de grau alto (`dx(degree=k+6)`). Com a quadratura padrão, o erro de
#   integrar $\sin$ e $\cos$ "contaminaria" as taxas de P3 nas malhas finas.
#
# O esqueleto das notas usa `mesh.CellType.triangle`, que é sintaxe do FEniCSx. No Firedrake, o tipo de célula é
# escolhido com `quadrilateral=True/False` em `RectangleMesh`.

# %%
def uex(x):
    return fd.sin(2 * np.pi * x[0]) * fd.sin(2 * np.pi * x[1])


def mu(x):
    return 1.0 + fd.cos(2 * np.pi * x[0]) * fd.cos(2 * np.pi * x[1])


def SolvePoisson(N=16, degree=1, flag_quads=False):
    msh = fd.RectangleMesh(N, N, 1.0, 1.0, quadrilateral=flag_quads)
    V = fd.FunctionSpace(msh, "CG", degree)
    x = fd.SpatialCoordinate(msh)
    u, v = fd.TrialFunction(V), fd.TestFunction(V)
    f = -fd.div(mu(x) * fd.grad(uex(x)))
    a = fd.inner(mu(x) * fd.grad(u), fd.grad(v)) * fd.dx
    L = f * v * fd.dx
    bc = fd.DirichletBC(V, uex(x), "on_boundary")
    uh = fd.Function(V)
    fd.solve(a == L, uh, bcs=bc, solver_parameters={"ksp_type": "preonly", "pc_type": "lu",
                                                     "pc_factor_mat_solver_type": "mumps"})
    dxq = fd.dx(degree=degree + 6)
    eh = uh - uex(x)
    EL2 = np.sqrt(fd.assemble(eh ** 2 * dxq))
    EH1 = np.sqrt(EL2 ** 2 + fd.assemble(fd.inner(fd.grad(eh), fd.grad(eh)) * dxq))
    EInt = abs(fd.assemble(uex(x) * dxq) - fd.assemble(uh * dxq))
    return EL2, EH1, EInt


# %% [markdown]
# ## 2–3. Refinamento, grau e tipo de célula

# %%
Ns = [16, 32, 64, 128, 256]
hh = 1.0 / np.array(Ns)
results = {}
for quad in (False, True):
    for degree in (1, 2, 3):
        e = np.array([SolvePoisson(N, degree, quad) for N in Ns])
        results[quad, degree] = e

def rate(e):
    return np.log(e[:-1] / e[1:]) / np.log(2.0)

for quad in (False, True):
    print("QUADRILÁTEROS" if quad else "TRIÂNGULOS")
    for degree in (1, 2, 3):
        e = results[quad, degree]
        print(f"  grau {degree}")
        print(f"    {'N':>4s} {'e_L2':>10s} {'taxa':>5s} {'e_H1':>10s} {'taxa':>5s} {'e_int':>10s} {'taxa':>5s}")
        rL2, rH1, rI = rate(e[:, 0]), rate(e[:, 1]), rate(e[:, 2])
        for i, N in enumerate(Ns):
            t = lambda r: f"{r[i-1]:5.2f}" if i > 0 else "   - "
            print(f"    {N:4d} {e[i,0]:10.3e} {t(rL2)} {e[i,1]:10.3e} {t(rH1)} {e[i,2]:10.3e} {t(rI)}")

# %%
fig, axs = plt.subplots(2, 3, figsize=(16, 9))
labels = [r"$\|u-u_h\|_{L^2}$", r"$\|u-u_h\|_{H^1}$", r"$|\int u-\int u_h|$"]
for i, quad in enumerate((False, True)):
    for j in range(3):
        ax = axs[i, j]
        for degree, c in zip((1, 2, 3), ("C0", "C1", "C2")):
            e = results[quad, degree][:, j]
            fit = np.polyfit(np.log(hh), np.log(e), 1)[0]
            ax.loglog(hh, e, "o-", color=c, label=f"P{degree}" if not quad else f"Q{degree}")
            ax.annotate(f"{fit:.2f}", (hh[-1], e[-1]), textcoords="offset points", xytext=(-30, -12), color=c)
        ax.set_xlabel("h"); ax.set_title(labels[j] + (" (quadriláteros)" if quad else " (triângulos)"))
        ax.grid(which="both", alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig("figuras/ex06_convergencia.png", dpi=120); plt.show()

# %% [markdown]
# Inclinações por mínimos quadrados (todas as malhas):

# %%
print(f"{'':12s} {'p (L2)':>7s} {'q (H1)':>7s} {'r (int)':>8s}")
for quad in (False, True):
    for degree in (1, 2, 3):
        e = results[quad, degree]
        sl = [np.polyfit(np.log(hh), np.log(e[:, j]), 1)[0] for j in range(3)]
        print(f"{('Q' if quad else 'P') + str(degree):12s} {sl[0]:7.2f} {sl[1]:7.2f} {sl[2]:8.2f}")

# %% [markdown]
# ## 4. Discussão
#
# * **$H^1$: $q=k$.** Pelo lema de Céa, $\|u-u_h\|_{H^1}\le\frac{M}{\alpha}\inf_{v_h}\|u-v_h\|_{H^1}$. O ínfimo é
#   limitado pelo erro de interpolação de Lagrange, $\|u-I_hu\|_{H^1}\le Ch^k|u|_{H^{k+1}}$. O coeficiente
#   $\mu=1+\cos(2\pi x_1)\cos(2\pi x_2)$ é positivo no interior e só se anula em quatro pontos do contorno (por
#   exemplo, $(1/2,0)$). As taxas observadas são exatamente as da teoria: 1,00, 2,00 e 3,00.
# * **$L^2$: $p=k+1$.** Pelo argumento de dualidade de Aubin–Nitsche, que vale porque $\Omega$ é convexo e o problema
#   dual tem regularidade $H^2$, ganha-se uma potência de $h$. Observado: 2,00, 3,00 e 4,00.
# * **Integral, triângulos: superconvergência.** $\int_\Omega(u-u_h)$ é um funcional linear $J(e)=(e,1)$. Por dualidade,
#   $|J(e)|=|a(e,z-z_h)|\le C\|e\|_{H^1}\|z-z_h\|_{H^1}$, em que $z$ resolve o problema adjunto
#   $-\nabla\cdot(\mu\nabla z)=1$, $z=0$ no contorno. Se $z$ fosse tão regular quanto $u$, isso daria $O(h^{2k})$.
#   * Em P2 a taxa é exatamente 4,0, melhor do que $p=3$.
#   * Em P1 ela fica entre 2,4 e 2,9, ou seja, pelo menos $2=2k$.
#   * Em P3 ela chega a $\approx5{,}5$, abaixo de $2k=6$. Isso é esperado, porque $z$ não é suave nos cantos e
#     limita a regularidade. Na última malha, o erro ($10^{-13}$) já está no nível do arredondamento.
# * **Integral, quadriláteros: erro nulo.** Em Q$k$, $|\int u-\int u_h|$ fica em $10^{-14}$–$10^{-16}$ para qualquer $N$. A
#   razão é simetria, não precisão. A solução exata é ímpar em relação a $x_1=1/2$
#   ($u(1-x_1,x_2)=-u(x_1,x_2)$), e $\mu$ é par. A malha de quadriláteros é simétrica por essa reflexão, então a solução
#   discreta herda a antissimetria e $\int u_h=0=\int u$ exatamente. A malha de triângulos não é simétrica (todas as
#   diagonais têm a mesma orientação, e a reflexão as inverte), e por isso lá aparece o erro "verdadeiro" do funcional.
# * **Triângulos × quadriláteros nas normas.** As taxas são as mesmas, porque Q$k$ contém $\mathbb P_k$. As constantes
#   são menores nos quadriláteros: com o mesmo $N$, o erro em $L^2$ é de 2 a 4 vezes menor. Q$k$ tem o mesmo número de
#   graus de liberdade de P$k$ (para Lagrange, $(kN+1)^2$ nos dois casos) e um espaço local mais rico (contém $x_1x_2$).
# * **Custo.** Subir o grau é muito mais eficiente do que refinar a malha para uma solução suave como esta. P3 com
#   $N=32$ (≈9 mil graus de liberdade) já tem erro $L^2$ de $1{,}2\cdot10^{-6}$, menor do que o de P1 com $N=256$
#   (≈66 mil graus de liberdade, erro $8{,}4\cdot10^{-5}$).
