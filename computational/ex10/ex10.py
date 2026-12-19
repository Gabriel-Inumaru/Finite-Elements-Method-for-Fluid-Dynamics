# %% [markdown]
# # Exercício Computacional 10 — Quase-incompressibilidade e problema de Stokes
#
# $\Omega=[0,1]^2$, $-\nabla\cdot(\lambda(\nabla\cdot\mathbf u)\mathbf I+2\mu\nabla^S\mathbf u)=\mathbf 0$, com $\mathbf u=\mathbf 0$ embaixo, tração
# $\boldsymbol{\mathcal F}=(0,-e^{-20(x_1-0{,}5)^2})^\top$ em cima e laterais livres ($\boldsymbol\sigma\check{\mathbf n}=\mathbf 0$). Fixamos $\mu=1$ e variamos $\lambda=10^r$,
# $r=-2,\dots,6$.
#
# A formulação é: achar $\mathbf u_h\in V_h$, com $\mathbf u_h=\mathbf 0$ embaixo, tal que
# $\int_\Omega2\mu\,\nabla^S\mathbf u_h:\nabla^S\mathbf v_h+\lambda(\nabla\cdot\mathbf u_h)(\nabla\cdot\mathbf v_h)\,dx=\int_{\Gamma_{\text{top}}}\boldsymbol{\mathcal F}\cdot\mathbf v_h\,ds$.
# O problema de Stokes usa a função `SolveStokes` do professor (`solve_stokes.py`, com as lacunas preenchidas; original em
# `codigos-professor/`). A parte de elasticidade está em `elasticidade.py`, com a mesma carga e os mesmos marcadores.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os
import numpy as np
import matplotlib.pyplot as plt
import firedrake as fd
from firedrake.output import VTKFile
from firedrake.pyplot import tripcolor, triplot, quiver
from solve_stokes import SolveStokes, ProblemData
from elasticidade import solve_elasticity, deformed, area, infsup_singular_values

os.makedirs("figuras", exist_ok=True)
os.makedirs("paraview", exist_ok=True)
N = 32
mesh = fd.UnitSquareMesh(N, N)
rs = list(range(-2, 7))
el = {(k, r): solve_elasticity(mesh, 10.0 ** r, k) for k in (1, 2) for r in rs}
umax = lambda u: np.linalg.norm(u.dat.data_ro, axis=1).max()
for k in (1, 2):
    out = VTKFile(f"paraview/elasticidade_P{k}.pvd")
    for r in rs:
        out.write(*el[k, r], time=r)

# %% [markdown]
# ## 1. Campo de deslocamento em função de $\lambda$
#
# Resolvemos com P1 e também com P2, para separar o que é física do que é erro numérico.

# %%
def pcolor(f, ax, title, **kw):
    c = tripcolor(f, axes=ax, **kw); plt.colorbar(c, ax=ax, shrink=.8)
    ax.set_title(title, fontsize=10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


S = fd.FunctionSpace(mesh, "CG", 1)
mag = lambda u: fd.Function(S).interpolate(fd.sqrt(fd.dot(u, u)))
fig, axs = plt.subplots(2, 5, figsize=(18, 7))
for i, k in enumerate((1, 2)):
    for j, r in enumerate((-2, 0, 2, 4, 6)):
        pcolor(mag(el[k, r][0]), axs[i, j], f"P{k}: $|\\mathbf{{u}}|$, $\\lambda=10^{{{r}}}$", cmap="viridis", vmin=0, vmax=.15 if r > 0 else .3)
fig.tight_layout(); fig.savefig("figuras/ex10_deslocamento.png", dpi=110); plt.show()

# %% [markdown]
# ## 2–3. Configuração deformada, área e $p_\lambda=-\lambda\nabla\cdot\mathbf u$
#
# A malha deformada é uma malha **nova**, com vértices $\mathbf x+\mathbf u(\mathbf x)$. A original não é alterada, e por isso os casos não se
# acumulam. Comparamos a área com a sua versão linearizada:
#
# $$|\Omega_{\text{def}}|=\int_\Omega\det(\mathbf I+\nabla\mathbf u)\,dx=1+\int_\Omega\nabla\cdot\mathbf u\,dx+\int_\Omega\det\nabla\mathbf u\,dx .$$

# %%
print(f"{'':3s}{'lambda':>8s} {'max|u|':>9s} {'área':>9s} {'1+int div u':>12s} {'||div u||':>10s} {'min p':>9s} {'max p':>9s}")
tab = {}
for k in (1, 2):
    for r in rs:
        u, p = el[k, r]
        row = (umax(u), area(deformed(u)), 1 + fd.assemble(fd.div(u) * fd.dx), fd.norm(fd.div(u)), p.dat.data_ro.min(), p.dat.data_ro.max())
        tab[k, r] = row
        print(f"P{k} {10.0**r:8.0e} {row[0]:9.5f} {row[1]:9.5f} {row[2]:12.7f} {row[3]:10.2e} {row[4]:9.3f} {row[5]:9.3f}")

fig, axs = plt.subplots(1, 4, figsize=(19, 4.3))
lam = [10.0 ** r for r in rs]
for k, st in ((1, "o-"), (2, "s-")):
    axs[0].semilogx(lam, [tab[k, r][1] for r in rs], st, label=f"área, P{k}")
    axs[1].semilogx(lam, [tab[k, r][0] for r in rs], st, label=f"P{k}")
axs[0].semilogx(lam, [tab[2, r][2] for r in rs], "k--", lw=.9, label=r"$1+\int\nabla\cdot\mathbf{u}$, P2")
axs[0].set_title("Área deformada"); axs[1].set_title(r"$\max|\mathbf{u}_h|$")
for ax in axs[:2]:
    ax.set_xlabel(r"$\lambda$"); ax.grid(alpha=.3); ax.legend()
for ax, r in ((axs[2], -2), (axs[3], 6)):
    triplot(deformed(el[2, r][0]), axes=ax, interior_kw={"linewidth": .3}, boundary_kw={"linewidth": 1.2, "colors": "k"})
    ax.set_aspect("equal"); ax.set_title(f"P2, deformada, $\\lambda=10^{{{r}}}$"); ax.set_xlim(-.15, 1.15); ax.set_ylim(-.05, 1.1)
fig.tight_layout(); fig.savefig("figuras/ex10_area.png", dpi=120); plt.show()

# %%
fig, axs = plt.subplots(2, 5, figsize=(18, 7))
for i, k in enumerate((1, 2)):
    for j, r in enumerate((-2, 0, 2, 4, 6)):
        pcolor(el[k, r][1], axs[i, j], f"P{k}: $p_\\lambda$, $\\lambda=10^{{{r}}}$", cmap="coolwarm")
fig.tight_layout(); fig.savefig("figuras/ex10_plambda.png", dpi=110); plt.show()

# %% [markdown]
# **O P1 trava?** Com $\lambda=10^6$, comparamos $\max|\mathbf u_h|$ ao refinar a malha.

# %%
print(f"{'N':>4s} {'P1':>9s} {'P2':>9s}   (max|u_h|, lambda = 1e6)")
lock = {}
for n in (8, 16, 32, 64, 128):
    m = fd.UnitSquareMesh(n, n)
    lock[n] = [umax(solve_elasticity(m, 1e6, k)[0]) for k in (1, 2)]
    print(f"{n:4d} {lock[n][0]:9.5f} {lock[n][1]:9.5f}")

# %% [markdown]
# **Discussão dos itens 1–3.**
#
# * **Física (P2).** Com $\lambda$ pequeno, o material é compressível: a carga afunda o topo ($\max|\mathbf u|\approx0{,}29$) e a área cai para
#   $\approx0{,}82$. Com $\lambda$ grande, a variação de volume é penalizada. O material afunda menos ($\approx0{,}133$) e se abaula para os
#   lados. A partir de $\lambda\sim10^3$, o campo quase não muda: é o limite incompressível.
# * **Área.** A área linearizada $1+\int\nabla\cdot\mathbf u$ tende a 1, com $\|\nabla\cdot\mathbf u\|\sim1/\lambda$. A área da malha movida tende a $\approx0{,}994$, e
#   não a 1. Isso não é erro numérico: $\nabla\cdot\mathbf u=0$ é a incompressibilidade *linearizada*, e sobra o termo quadrático
#   $\int\det\nabla\mathbf u$, que só é desprezível para deslocamentos muito pequenos.
# * **Pressão.** $p_\lambda=-\lambda\nabla\cdot\mathbf u$ converge em P2 para um campo finito: $\nabla\cdot\mathbf u\to0$ e $\lambda\to\infty$ com produto limitado. Ela é positiva
#   (compressão) sob a carga.
# * **O P1 trava (*locking*).** Para $\lambda\ge10^2$, o P1 se afasta do P2. Em $\lambda=10^6$ dá $\max|\mathbf u_h|\approx0{,}105$, e **refinar não
#   ajuda**: de $N=8$ a $N=128$ o valor fica em $\approx0{,}105$, longe de $0{,}133$. O campo também está errado: o problema é simétrico
#   em relação a $x_1=1/2$, mas a solução P1 se anula no triângulo $x_1+x_2<1$ e só se move no outro.
# * **Por que esse padrão.** Quando $\lambda\to\infty$, o P1 precisa ter $\nabla\cdot\mathbf u_h=0$ em cada triângulo, porque o divergente é constante por
#   elemento. A partir da base fixa, essas restrições anulam os vértices em sequência, exceto num cisalhamento alinhado às
#   diagonais da malha, $\mathbf u=g(x_1+x_2)\,(1,-1)^\top$ com $g=0$ para $x_1+x_2\le1$. É o campo da figura. Para ele
#   $\det\nabla\mathbf u=0$, o que explica por que a área P1 tende a exatamente 1. A área "perfeita" do P1 é sintoma do travamento, e não
#   de precisão.
# * **Pressão em P1.** Em $\lambda=10^6$, $p_\lambda$ oscila entre $-25$ e $25$ de um triângulo para o vizinho, contra $[0;0{,}8]$ em P2. Com poucos
#   campos de divergente nulo em P1, a pressão perde o significado.

# %% [markdown]
# ## 4. Problema de Stokes: pares P1–P1 e P2–P1
#
# No limite $\lambda\to\infty$, $\nabla\cdot\mathbf u\to0$, mas $p=-\lambda\nabla\cdot\mathbf u$ continua finito. Tratando $p$ como incógnita, obtemos o problema misto
#
# $$\int_\Omega2\mu\nabla^S\mathbf u_h:\nabla^S\mathbf v_h-p_h\nabla\cdot\mathbf v_h+q_h\nabla\cdot\mathbf u_h\,dx=\int_\Omega\mathbf f\cdot\mathbf v_h\,dx+\int_{\Gamma_{\text{top}}}\boldsymbol{\mathcal F}\cdot\mathbf v_h\,ds .$$
#
# (O termo $\mu(\nabla\mathbf u+\nabla\mathbf u^\top):\nabla\mathbf v$ das notas é igual a $2\mu\nabla^S\mathbf u:\nabla^S\mathbf v$.) Como há tração no contorno, a pressão não tem a indeterminação
# por constante.

# %%
st = {"P1–P1": SolveStokes(mesh, *ProblemData(mesh), k=1), "P2–P1": SolveStokes(mesh, *ProblemData(mesh), k=2), "P1–P1 estab.": SolveStokes(mesh, *ProblemData(mesh), k=1, stab=True)}
for nm, fn in (("P1–P1", "P1P1"), ("P2–P1", "P2P1"), ("P1–P1 estab.", "P1P1_estab")):
    VTKFile(f"paraview/stokes_{fn}_u.pvd").write(st[nm][0]); VTKFile(f"paraview/stokes_{fn}_p.pvd").write(st[nm][1])
    p = st[nm][1].dat.data_ro
    print(f"{nm:13s} max|u| = {umax(st[nm][0]):.5f}   p em [{p.min():9.3f}, {p.max():9.3f}]")
fig, axs = plt.subplots(1, 4, figsize=(19, 4.4))
pcolor(st["P1–P1"][1], axs[0], "P1–P1: $p_h$ (modo espúrio)", cmap="coolwarm")
pcolor(st["P2–P1"][1], axs[1], "P2–P1: $p_h$", cmap="coolwarm", vmin=-.2, vmax=.8)
pcolor(el[2, 6][1], axs[2], r"elasticidade P2, $\lambda=10^6$: $p_\lambda$", cmap="coolwarm", vmin=-.2, vmax=.8)
mq = fd.UnitSquareMesh(16, 16)
c = quiver(SolveStokes(mq, *ProblemData(mq), k=2)[0], axes=axs[3]); plt.colorbar(c, ax=axs[3], shrink=.8)
axs[3].set_aspect("equal"); axs[3].set_title(r"P2–P1: $\mathbf{u}_h$", fontsize=10)
fig.tight_layout(); fig.savefig("figuras/ex10_stokes.png", dpi=120); plt.show()

uS, pS = st["P2–P1"]
print("\nElasticidade P2 -> Stokes P2–P1 quando lambda cresce:")
for r in rs:
    u, p = el[2, r]
    print(f"  lambda = 1e{r:+d}:  ||u_lam - u||_L2 = {fd.norm(u-uS):.2e}   ||p_lam - p||_L2 / ||p||_L2 = {fd.norm(p-pS)/fd.norm(pS):.2e}")

# %% [markdown]
# **Condição inf–sup discreta.** A boa colocação exige $\displaystyle\inf_{q_h}\sup_{\mathbf v_h}\frac{\int q_h\nabla\cdot\mathbf v_h}{\|\nabla\mathbf v_h\|\,\|q_h\|}=\beta_h\ge\beta>0$, com $\beta$ independente de $h$. As
# razões $\beta_i$ são raízes dos autovalores de $BA^{-1}B^\top\mathbf q=\beta^2M\mathbf q$, que calculamos em malhas pequenas:

# %%
for k in (1, 2):
    for n in (4, 8, 16):
        b = np.sort(infsup_singular_values(n, k))
        print(f"P{k}–P1, N={n:2d}: {(b < 1e-6).sum()} modo(s) com beta = 0;  menores beta não nulos: " + ", ".join(f"{x:.4f}" for x in b[b > 1e-6][:3]))

# %% [markdown]
# ## 5. Formulação estabilizada
#
# Somamos $\sum_K\int_K\tau_K\mathbf R(\mathbf u_h,p_h)\cdot\mathbf P(\mathbf v_h,q_h)\,dx$, com $\tau_K=h_K^2/(4k\mu)$, $\mathbf R=-\nabla\cdot(2\mu\nabla^S\mathbf u_h)+\nabla p_h-\mathbf f$ e
# $\mathbf P=\pm\nabla\cdot(2\mu\nabla^S\mathbf v_h)+\nabla q_h$. Interpretamos o $k$ de $\tau_K$ como o grau da velocidade.
#
# * O sinal global importa. A continuidade entra como $+q_h\nabla\cdot\mathbf u_h$, então o termo também entra com $+$. Em P1, as segundas derivadas
#   são nulas em cada elemento e sobra $+\sum_K\tau_K\int_K\nabla p_h\cdot\nabla q_h$. Tomando $\mathbf v_h=\mathbf u_h$ e $q_h=p_h$, a forma vale
#   $2\mu\|\nabla^S\mathbf u_h\|^2+\sum_K\tau_K\|\nabla p_h\|_K^2$, que controla a pressão sem precisar da inf–sup.
# * O método é consistente: para a solução exata, $\mathbf R=\mathbf 0$. Mas ele não é de Galerkin, porque a função que multiplica o resíduo não é
#   $\mathbf v_h$.
# * O $\pm$ só faz diferença para $k\ge2$. Testamos os dois sinais com P2–P1, embora esse par já seja estável.
#
# Como não há solução exata, medimos os erros em relação a P2–P1 numa malha $128\times128$.

# %%
mref = fd.UnitSquareMesh(128, 128)
uref, pref = SolveStokes(mref, *ProblemData(mref), k=2)
Vr, Qr = uref.function_space(), pref.function_space()
meths = {"P1–P1": dict(k=1), "P1–P1 estab.": dict(k=1, stab=True), "P2–P1": dict(k=2),
         "P2–P1 estab. (+)": dict(k=2, stab=True, sign=1), "P2–P1 estab. (-)": dict(k=2, stab=True, sign=-1)}
ns = [4, 8, 16, 32]
errs = {}
print(f"{'método':>18s} {'N':>4s} {'erro L2 de u':>13s} {'erro L2 de p':>13s}")
for nm, kw in meths.items():
    for n in ns:
        m = fd.UnitSquareMesh(n, n)
        u, p = SolveStokes(m, *ProblemData(m), **kw)
        errs[nm, n] = (fd.norm(fd.Function(Vr).interpolate(u) - uref), fd.norm(fd.Function(Qr).interpolate(p) - pref))
        print(f"{nm:>18s} {n:4d} {errs[nm, n][0]:13.3e} {errs[nm, n][1]:13.3e}")
    if nm != "P1–P1":
        print(" " * 24 + "taxas (ajuste): u %.2f, p %.2f" % tuple(-np.polyfit(np.log(ns), np.log([errs[nm, n][i] for n in ns]), 1)[0] for i in (0, 1)))
i = np.argmax(pref.dat.data_ro)
xp = fd.Function(fd.VectorFunctionSpace(mref, "CG", 1)).interpolate(fd.SpatialCoordinate(mref)).dat.data_ro[i]
print(f"max p de referência = {pref.dat.data_ro[i]:.3f} no ponto {xp};  no meio do topo p = {pref.at((0.5, 1.0)):.4f}")

# %%
fig, axs = plt.subplots(1, 4, figsize=(19, 4.4))
pcolor(st["P1–P1 estab."][1], axs[0], "P1–P1 estabilizado: $p_h$", cmap="coolwarm", vmin=-.2, vmax=.8)
xs = np.linspace(0, 1, 201)
axs[1].plot(xs, pref.at([(a, .9) for a in xs]), "k", lw=2.5, alpha=.4, label="referência")
axs[1].plot(xs, st["P2–P1"][1].at([(a, .9) for a in xs]), label="P2–P1")
axs[1].plot(xs, st["P1–P1 estab."][1].at([(a, .9) for a in xs]), "--", label="P1–P1 estab.")
axs[1].set_title("$p_h$ em $x_2=0{,}9$ ($32\\times32$)"); axs[1].set_xlabel("$x_1$"); axs[1].legend(); axs[1].grid(alpha=.3)
for j, t in ((0, "erro $L^2$ de $\\mathbf{u}$"), (1, "erro $L^2$ de $p$")):
    for nm in meths:
        axs[2 + j].loglog([1 / n for n in ns], [errs[nm, n][j] for n in ns], "o-", label=nm)
    axs[2 + j].set_title(t); axs[2 + j].set_xlabel("1/N"); axs[2 + j].grid(which="both", alpha=.3)
axs[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig("figuras/ex10_estabilizado.png", dpi=120); plt.show()

# %% [markdown]
# **Discussão dos itens 4–5.**
#
# * **Elasticidade → Stokes.** A diferença em $\mathbf u$ entre a elasticidade P2 e o Stokes P2–P1 cai como $1/\lambda$ até $\lambda\approx10^3$ e depois estaciona em
#   $\sim10^{-4}$. O que resta é a diferença entre as duas discretizações. Em $p$, o patamar é de 4,5%, porque $p_\lambda$ está
#   em DG0 e $p_h$ em CG1.
# * **P1–P1 instável.** A velocidade é razoável, mas a pressão oscila entre $-25$ e $15$ num padrão periódico, o modo espúrio da
#   Figura 10.2. O cálculo da inf–sup explica o motivo: há **dois** modos com $\beta=0$, ou seja, pressões $q_h\ne0$ com
#   $\int q_h\nabla\cdot\mathbf v_h=0$ para todo $\mathbf v_h$. A matriz é singular, e a amplitude do modo que aparece depende do arredondamento da fatoração. Por
#   isso o erro de $p$ varia sem padrão com $N$. Além disso, o menor $\beta$ não nulo cai como $O(h)$, então remover os dois
#   modos não bastaria.
# * **P2–P1 (Taylor–Hood) estável.** Não há modo nulo, e $\beta_h\approx0{,}614$ em todas as malhas, como pede a teoria.
# * **P1–P1 estabilizado.** O modo espúrio some, e a pressão coincide com a de referência no corte $x_2=0{,}9$, com um pequeno desvio junto
#   às laterais. A estabilização em P1 equivale a impor $\partial_np_h\approx0$ no contorno, o que distorce a
#   pressão ali. Para o mesmo $N$, o P2–P1 ainda é mais preciso, mas tem mais graus de liberdade.
# * **Sinal de $\mathbf P$ em P2–P1.** Com o sinal $-$, $\mathbf P(\mathbf v,q)$ tem a mesma forma de $\mathbf R$, e o termo acrescentado é
#   $\tau_K\|\mathbf R\|^2\ge0$ (tipo mínimos quadrados, GLS): estável para qualquer $\tau_K$. Com o sinal $+$, ele vale
#   $\tau_K(\|\nabla p\|^2-\|\nabla\cdot2\mu\nabla^S\mathbf u\|^2)$, que pode ser negativo e só é controlado se $\tau_K$ for pequeno o bastante. Com o
#   $\tau_K$ do enunciado e $k=2$, não foi: os erros são grandes e não convergem. Em P1 os dois sinais coincidem.
# * **Taxas.** São menores do que as ótimas para solução suave (em P2–P1, $\approx1{,}3$ em $\mathbf u$ e $0{,}7$ em $p$, contra 3 e 2). A causa é a
#   falta de regularidade nos cantos de baixo, onde a base fixa encontra a lateral livre. A pressão é singular ali:
#   o máximo da referência está no canto $(0,0)$ e cresce com o refinamento. No meio do topo, $p\approx0{,}85$.
