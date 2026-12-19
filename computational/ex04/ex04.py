# %% [markdown]
# # Exercício Computacional 4 — Furos, Dirichlet e Robin
#
# $\Omega=[0,2]^2\setminus\Omega_{\text{holes}}$ (os três discos do Exercício 3 agora são furos). O problema é
#
# $$\begin{cases}-\nabla\cdot(\mu\nabla u)=f & \text{em }\Omega\\
# u=u_\ell \text{ em }\Gamma_{\text{left}},\quad u=u_r\text{ em }\Gamma_{\text{right}},\quad u=u_i \text{ em }\Gamma_i\\
# \mu\nabla u\cdot\check{\mathbf n}+\gamma u=h_t\text{ em }\Gamma_{\text{top}},\quad \mu\nabla u\cdot\check{\mathbf n}+\gamma u=h_b\text{ em }\Gamma_{\text{bottom}}\end{cases}$$
#
# e a formulação discreta (4.23) é: achar $u_h\in V_{hg}$ tal que
# $\int_\Omega\mu\nabla u_h\cdot\nabla v_h+\int_{\Gamma_t\cup\Gamma_b}\gamma u_hv_h=\int_\Omega fv_h+\int_{\Gamma_t}h_tv_h+\int_{\Gamma_b}h_bv_h$
# para todo $v_h\in V_{h0}$.
#
# O código está em `variants_poisson.py`, que é o script do professor com as lacunas preenchidas (original em `codigos-professor/`). O item 7 (3D) é
# **opcional** e não foi feito.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os, json
import numpy as np
import matplotlib.pyplot as plt
import firedrake as fd
from firedrake.output import VTKFile
from firedrake.pyplot import tripcolor, tricontour, triplot
from variants_poisson import GenerateMesh, SolvePoisson, Lx, Ly, centers, radii, top_wall, bottom_wall

os.makedirs("figuras", exist_ok=True)
os.makedirs("paraview", exist_ok=True)

mesh = GenerateMesh(0.01)
print("triângulos:", mesh.num_cells(), "  vértices:", mesh.num_vertices())
fig, ax = plt.subplots(figsize=(5, 5))
triplot(mesh, axes=ax, interior_kw={"linewidth": 0.2}, boundary_kw={"linewidth": 1.0})
ax.set_aspect("equal"); ax.set_title("Malha (refinada junto aos furos)")
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig("figuras/ex04_malha.png", dpi=130); plt.show()

# %% [markdown]
# ## 1. Inspeção do código
#
# Em relação ao Exercício 3, o esqueleto troca `fragment` por `occ.cut`, ou seja, os discos são removidos do domínio.
# Ele marca as sete curvas de contorno (quatro paredes e três furos) e usa um campo `Distance` + `Threshold` para
# refinar a malha perto dos furos: $h=r$ junto deles e $4r$ longe. Na forma variacional, o termo de Robin aparece
# **nos dois lados**: $\gamma u v$ entra na forma bilinear e $h_t v$, $h_b v$ entram na forma linear. Os furos e as
# paredes laterais são condições de Dirichlet (`DirichletBC`), impostas no espaço.
#
# **De onde vem a forma.** Integrando por partes, o termo de contorno é $-\int_{\partial\Omega}\mu\partial_nu\,v$. Ele some
# onde $v=0$ (Dirichlet). Em $\Gamma_t\cup\Gamma_b$, substituímos $\mu\partial_n u=h-\gamma u$, o que dá
# $-\int(h-\gamma u)v$. O termo $\gamma u v$ passa para a esquerda e $h v$ para a direita.
#
# ## 2. $\gamma=0$ (Neumann): comparação com o Exercício 3
#
# Dados: $h_t=h_b=1$, $\mu=1$, $f=0$, $u_\ell=100$, $u_r=1$ e $u_i=\bar T_i$, as temperaturas médias das inclusões do
# Ex. 3 (situação 1, $\mu_B/\mu_A=10^4$), lidas de `../ex03/temperaturas_medias.json`.

# %%
Tbar = json.load(open("../ex03/temperaturas_medias.json"))["situacao1_muB1e4_lc0.025"]
print("u_i =", Tbar)
u_g0 = SolvePoisson(mesh, gamma=0.0, f=0.0, uleft=100.0, uright=1.0, ui=Tbar, ht=1.0, hb=1.0)
VTKFile("paraview/item2_gamma0.pvd").write(u_g0)

# solução do Ex. 3 (inclusões quase isotérmicas, paredes adiabáticas) para comparação
import sys
sys.path.insert(0, "../ex03")
from inclusions_poisson import GenerateMesh as mesh_inc, SolvePoisson as solve_inc
r3 = solve_inc(mesh_inc(0.025), muA=1.0, muB=1e4, f=0.0, uleft=100.0, uright=1.0)

fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, u, t in ((axs[0], r3["u"], r"Ex. 3: $\mu_B/\mu_A=10^4$, paredes adiabáticas"),
                 (axs[1], u_g0, r"Ex. 4: furos com $u=\bar T_i$, $\gamma=0$, $h_t=h_b=1$")):
    c = tripcolor(u, axes=ax, cmap="coolwarm", vmin=1, vmax=100); fig.colorbar(c, ax=ax)
    tricontour(u, axes=ax, levels=np.linspace(5, 95, 19), colors="k", linewidths=0.5)
    ax.set_aspect("equal"); ax.set_title(t, fontsize=10)
# diferença ao longo de y = 0.3 e y = 1.0 (fora dos furos / passando entre eles)
xs = np.linspace(0.001, 1.999, 300)
for y, ls in ((0.3, "-"), (1.0, "--"), (1.95, ":")):
    pts = [(xx, y) for xx in xs if all(np.hypot(xx - c[0], y - c[1]) > r + 1e-3 for c, r in zip(centers, radii))]
    px = [p[0] for p in pts]
    axs[2].plot(px, r3["u"].at(pts), "k" + ls, lw=1, label=f"Ex. 3, y={y}")
    axs[2].plot(px, u_g0.at(pts), "C3" + ls, lw=1, label=f"Ex. 4, y={y}")
axs[2].set_xlabel("x"); axs[2].set_ylabel("u"); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3)
fig.tight_layout(); fig.savefig("figuras/ex04_item2.png", dpi=120); plt.show()

# %% [markdown]
# **Discussão.** Fora dos furos, os dois campos são muito parecidos. Uma inclusão muito condutora se comporta
# como um corpo isotérmico, e impor $u=\bar T_i$ na borda do furo reproduz esse efeito: as isolinhas se curvam
# do mesmo jeito em volta dos círculos. A diferença está nas paredes de cima e de baixo. No Ex. 3 elas são
# adiabáticas. Aqui $\mu\partial_n u=h=1>0$, isto é, $\partial_n u>0$, o que significa um fluxo de calor
# $\mathbf q\cdot\mathbf n=-\mu\partial_nu=-1$ **entrando** pelas duas paredes. Esse fluxo é pequeno perto do fluxo que atravessa
# o domínio ($\mu|\nabla u|\approx 50$), então o efeito é discreto: as isolinhas deixam de ser exatamente
# perpendiculares às paredes, e o corte em $y=1{,}95$ fica ligeiramente acima do corte do Ex. 3. Nos cortes em
# $y=1$, os patamares do Ex. 3 (inclusões quase isotérmicas) coincidem com os trechos sobre os furos do Ex. 4.

# %% [markdown]
# ## 3. Mesmo caso com $\gamma=1$

# %%
u_g1 = SolvePoisson(mesh, gamma=1.0, f=0.0, uleft=100.0, uright=1.0, ui=Tbar, ht=1.0, hb=1.0)
VTKFile("paraview/item3_gamma1.pvd").write(u_g1)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, u, t in ((axs[0], u_g0, r"$\gamma=0$"), (axs[1], u_g1, r"$\gamma=1$")):
    c = tripcolor(u, axes=ax, cmap="coolwarm", vmin=1, vmax=100); fig.colorbar(c, ax=ax)
    tricontour(u, axes=ax, levels=np.linspace(5, 95, 19), colors="k", linewidths=0.5)
    ax.set_aspect("equal"); ax.set_title(t + r", $h_t=h_b=1$")
fig.tight_layout(); fig.savefig("figuras/ex04_item3.png", dpi=120); plt.show()

# %% [markdown]
# **Discussão.** Com $\gamma=1$, a condição $\mu\partial_nu+\gamma u=h$ equivale a uma troca de calor por convecção com um
# meio externo a temperatura $u_\infty=h/\gamma=1$: $-\mu\partial_nu=\gamma(u-u_\infty)$. Como o interior está bem
# mais quente (entre 1 e 100), as paredes de cima e de baixo agora **perdem** calor. A temperatura perto delas cai,
# e as isolinhas se curvam em direção à parede quente. É o oposto do item 2, em que entrava um fluxo fixo.

# %% [markdown]
# ## 4. Continuação em $\gamma$ com $u_\ell=u_r=10$ e $h_t=h_b=\gamma u_\ell$
#
# Agora a condição de Robin é $-\mu\partial_nu=\gamma(u-10)$: troca convectiva com um meio a 10, a mesma
# temperatura das paredes laterais. O código abaixo segue o modelo das notas (um único `Function`, com o
# $\gamma$ atualizado e o resultado gravado com `time=gam` no `.pvd`).

# %%
gams = [1.0e-5, 0.1, 1.0, 10.0, 100.0, 1000.0]
def continuation(uleft, uright, fname):
    out = VTKFile(fname)
    sols = []
    for gam in gams:
        uh = SolvePoisson(mesh, gamma=gam, f=0.0, uleft=uleft, uright=uright, ui=Tbar,
                   ht=gam * uleft, hb=gam * uleft)
        out.write(uh, time=gam)
        sols.append(uh)
    return sols

sols4 = continuation(10.0, 10.0, "paraview/item4_continuacao.pvd")
fig, axs = plt.subplots(2, 3, figsize=(14, 8.6))
for ax, gam, u in zip(axs.flat, gams, sols4):
    c = tripcolor(u, axes=ax, cmap="coolwarm", vmin=10, vmax=76); fig.colorbar(c, ax=ax)
    tricontour(u, axes=ax, levels=np.linspace(12, 74, 14), colors="k", linewidths=0.4)
    ax.set_aspect("equal"); ax.set_title(f"$\\gamma={gam:g}$"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig("figuras/ex04_item4.png", dpi=110); plt.show()

xc = 1.0
ys = np.linspace(0.0005, 1.3, 300)
fig, ax = plt.subplots(figsize=(6.5, 4))
for gam, u in zip(gams, sols4):
    ax.plot(ys, u.at([(xc, y) for y in ys]), label=f"$\\gamma={gam:g}$")
ax.set_xlabel("y  (x = 1, da parede de baixo até o furo 2)"); ax.set_ylabel("u"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figuras/ex04_item4_corte.png", dpi=130); plt.show()
print("u no ponto (1, 0) da parede de baixo:", [f"{u.at((1.0, 0.0)):.3f}" for u in sols4])

# %% [markdown]
# **Interpretação.** O parâmetro $\gamma$ interpola entre as duas condições clássicas:
#
# * **$\gamma\to0$:** $h=\gamma u_\ell\to0$ e a condição vira $\mu\partial_nu=0$, ou seja, paredes **adiabáticas**
#   (Neumann). O calor que entra pelos furos quentes ($\bar T_1\approx74$, $\bar T_2\approx50$) só pode sair pelas
#   paredes laterais a 10, e o domínio fica quente.
# * **$\gamma\to\infty$:** dividindo por $\gamma$, $\tfrac{\mu}{\gamma}\partial_n u+u=u_\ell\Rightarrow u\to u_\ell=10$, ou seja,
#   a condição vira uma **Dirichlet** $u=10$ em cima e embaixo. Agora as quatro paredes estão a 10, e o calor dos
#   furos escapa também por cima e por baixo. O interior esfria.
# * Para valores intermediários, há uma camada de transição de espessura $\sim\mu/\gamma$ junto à parede. O corte
#   em $x=1$ mostra a temperatura na parede passando de "livre" para 10 conforme $\gamma$ cresce.
#
# Nessa formulação, a mesma matriz cobre os dois extremos sem trocar o tipo de condição de contorno. A imposição
# fraca da Dirichlet por penalização (como no método de Nitsche) segue essa mesma ideia.

# %% [markdown]
# ## 5. Agora $u_\ell=100$ e $u_r=10$

# %%
sols5 = continuation(100.0, 10.0, "paraview/item5_continuacao.pvd")
fig, axs = plt.subplots(2, 3, figsize=(14, 8.6))
for ax, gam, u in zip(axs.flat, gams, sols5):
    c = tripcolor(u, axes=ax, cmap="coolwarm", vmin=10, vmax=100); fig.colorbar(c, ax=ax)
    tricontour(u, axes=ax, levels=np.linspace(15, 95, 17), colors="k", linewidths=0.4)
    ax.set_aspect("equal"); ax.set_title(f"$\\gamma={gam:g}$"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig("figuras/ex04_item5.png", dpi=110); plt.show()

xs = np.linspace(0, 2, 400)
fig, ax = plt.subplots(figsize=(6.5, 4))
for gam, u in zip(gams, sols5):
    ax.plot(xs, u.at([(xx, 0.0) for xx in xs]), label=f"$\\gamma={gam:g}$")
ax.set_xlabel("x  (parede de baixo, y = 0)"); ax.set_ylabel("u"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figuras/ex04_item5_parede.png", dpi=130); plt.show()

# %% [markdown]
# **O que acontece com $\gamma$ grande.** A Robin tem $h=\gamma u_\ell=100\gamma$, ou seja, o meio externo está a
# $u_\infty=h/\gamma=u_\ell=100$, e não mais a 10. Quando $\gamma\to\infty$, as paredes de cima e de baixo tendem a
# $u=100$. Nos cantos da **direita**, essa Dirichlet limite ($u=100$) encontra a parede direita a $u_r=10$. O dado de
# contorno fica **descontínuo** no canto, com um salto de 90.
#
# * Para $\gamma$ finito, a solução é regular: a Robin não fixa $u$, e a transição de 100 para 10 acontece numa
#   camada de espessura $\sim\mu/\gamma$ ao longo da parede de baixo, perto de $x=2$.
# * Quando $\gamma$ cresce, essa camada fica mais fina do que a malha ($h\approx0{,}04$ longe dos furos). O gradiente
#   explode no canto, e a solução discreta passa a ter um "degrau" de um só elemento. No limite, $u\notin H^1(\Omega)$:
#   uma função de $H^1$ não pode ter traço com salto, e o problema contínuo deixa de ter solução em $H^1$.
#
# Os gráficos mostram a parede de baixo cada vez mais perto de 100 e a queda brusca para 10 concentrada junto a
# $x=2$. Para $\gamma=100$ aparecem oscilações espúrias junto ao canto, e para $\gamma=1000$ um *overshoot*: $u_h$ passa de 100, chegando a $\approx120$, junto ao
# canto. O princípio do máximo garante que a solução exata fica entre 10 e 100, então isso é um artefato numérico. A
# camada de espessura $\mu/\gamma\le0{,}01$ é mais fina do que os elementos ali ($\approx0{,}04$), e a discretização P1
# sem refinamento local não é monótona nessa situação. Refinar a malha junto aos cantos da direita resolveria o
# problema, mas só até a camada: no limite $\gamma\to\infty$, o salto do dado é inevitável. No item 4 isso não acontecia, porque lá $u_\infty=u_\ell=u_r=10$ e os dados eram compatíveis nos quatro
# cantos.

# %% [markdown]
# ## 6. Dados de contorno que dependem de $\mathbf x$
#
# $f=0$, $\mu=1$, $\gamma=0$, $u_\ell=u_r=0$, $h_t=h_b=0{,}2\,x_1(L_x-x_1)$ e, no furo $i$,
# $u_i=0{,}1\sin^2[(i+2)\theta_i]$ com $\theta_i=\arctan\frac{x_2-x_{c,i2}}{x_1-x_{c,i1}}$.
#
# Usamos `atan2` em vez de `atan(dy/dx)` para evitar a divisão por zero em $x_1=x_{c,i1}$. O resultado é o
# mesmo: $\arctan$ e $\operatorname{atan2}$ diferem por $\pi$, e
# $\sin^2[(i+2)(\theta+\pi)]=\sin^2[(i+2)\theta]$. O furo $i$ recebe, portanto, $2(i+2)$ lóbulos: 6, 8 e 10.

# %%
def gfunc(x, i):
    xc, yc = centers[i - 1]
    theta = fd.atan2(x[1] - yc, x[0] - xc)
    return 0.1 * fd.sin((i + 2) * theta) ** 2

u6 = SolvePoisson(mesh, gamma=0.0, f=0.0, uleft=0.0, uright=0.0, ui=gfunc,
           ht=lambda x: 0.2 * x[0] * (Lx - x[0]), hb=lambda x: 0.2 * x[0] * (Lx - x[0]))
VTKFile("paraview/item6.pvd").write(u6)
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
c = tripcolor(u6, axes=axs[0], cmap="viridis"); fig.colorbar(c, ax=axs[0])
tricontour(u6, axes=axs[0], levels=20, colors="k", linewidths=0.4)
axs[0].set_aspect("equal"); axs[0].set_title("Item 6: $u_h$")
for i, (cc, rr) in enumerate(zip(centers, radii), start=1):
    th = np.linspace(-np.pi, np.pi, 400)
    pts = [(cc[0] + (rr + 1e-4) * np.cos(t), cc[1] + (rr + 1e-4) * np.sin(t)) for t in th]
    axs[1].plot(th, u6.at(pts), label=f"furo {i}: $u_h$ na borda")
    axs[1].plot(th, 0.1 * np.sin((i + 2) * th) ** 2, "k:", lw=.8)
axs[1].set_xlabel(r"$\theta_i$"); axs[1].set_ylabel("u"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
axs[1].set_title(r"Traço nos furos (pontilhado: $0{,}1\sin^2[(i+2)\theta]$)")
fig.tight_layout(); fig.savefig("figuras/ex04_item6.png", dpi=120); plt.show()
print("max u_h =", u6.dat.data_ro.max(), "  min u_h =", u6.dat.data_ro.min())

# %% [markdown]
# **Discussão.** Nos furos, $u_h$ reproduz o padrão de lóbulos prescrito: 6, 8 e 10 máximos de valor 0,1. O
# traço segue a curva pontilhada, o que confirma que a `DirichletBC` com uma expressão UFL interpola o dado nos nós
# do furo. As oscilações decaem rapidamente para dentro do domínio. Isso é típico de dados de contorno com alta
# frequência angular: o modo $\sin(n\theta)$ decai como $(r_i/\rho)^n$ longe do furo, e quanto maior $n$, mais
# rápido (o furo 3, com 10 lóbulos, influencia uma região menor).
#
# Em cima e embaixo entra um fluxo $\mu\partial_nu=h=0{,}2x_1(2-x_1)$, nulo nos cantos e máximo ($0{,}2$) em $x_1=1$.
# Ele aquece o domínio pelo meio das paredes, enquanto as laterais a 0 e os furos (entre 0 e 0,1) retiram calor.
# O máximo de $u_h$ fica junto ao meio das paredes de cima e de baixo. A condição de Neumann aparece nas isolinhas,
# que não chegam perpendiculares à parede nesses pontos (porque o fluxo não é nulo).
