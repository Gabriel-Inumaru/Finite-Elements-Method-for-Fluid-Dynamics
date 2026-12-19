# %% [markdown]
# # Exercício Computacional 3 — Condução de calor com inclusões circulares
#
# $\Omega=[0,2]^2$, $\partial\Omega=\Gamma_{\text{left}}\cup\Gamma_{\text{ad}}\cup\Gamma_{\text{right}}$:
#
# $$-\nabla\cdot(\mu\nabla u)=f \text{ em }\Omega,\quad u=u_\ell \text{ em }\Gamma_{\text{left}},\quad
#   u=u_r\text{ em }\Gamma_{\text{right}},\quad -\mu\nabla u\cdot\check{\mathbf n}=0\text{ em }\Gamma_{\text{ad}},$$
#
# com $\mu=\mu_A$ no fundo e $\mu=\mu_B$ em três inclusões circulares $\omega_i$: centros $(0{,}5;1)$, $(1;1{,}5)$ e
# $(1{,}5;1)$, raios $0{,}25$, $0{,}15$ e $0{,}25$.
#
# O código está em `inclusions_poisson.py`, que é o script do professor com as lacunas preenchidas (original em `codigos-professor/`).
# Usamos a mesma geometria e os mesmos marcadores, com o tamanho de elemento como parâmetro, os fluxos e as
# temperaturas médias.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os, json
import numpy as np
import matplotlib.pyplot as plt
import firedrake as fd
from firedrake.output import VTKFile
from firedrake.pyplot import tripcolor, tricontour
from inclusions_poisson import GenerateMesh, SolvePoisson, Lx, Ly, radii, ninclusions, inclusion_marker

os.makedirs("figuras", exist_ok=True)
os.makedirs("paraview", exist_ok=True)

# %% [markdown]
# ## 1. Inspeção do código
#
# O script base tem três partes:
#
# 1. **Pré-processamento (Gmsh).** Cria o retângulo e os três discos com `occ.fragment`, que mantém as
#    interfaces e faz a malha seguir os círculos. Depois identifica cada superfície pelo centro de massa e
#    lhe dá um *physical group*: 2 para o fundo e 3, 4, 5 para as inclusões. As paredes esquerda (3) e
#    direita (1) também são marcadas.
# 2. **Coeficiente $\mu_h$.** É obtido por projeção $L^2$ em DG0. Como cada célula está inteira dentro de uma região,
#    a projeção é exata: $\mu_h=\mu_A$ ou $\mu_B$ célula a célula.
# 3. **Problema de Poisson.** Usa P1, `DirichletBC` nas paredes 3 e 1 e as formas $a$ e $L$ da Eq. (3.14).
#    As paredes de cima e de baixo não aparecem em lugar nenhum do código.
#
# ## 2. Como a formulação impõe a condição de Neumann em $\Gamma_{\text{ad}}$
#
# Multiplicando a EDP por $v$ e integrando por partes:
#
# $$\int_\Omega\mu\nabla u\cdot\nabla v\,dx-\int_{\partial\Omega}\mu\nabla u\cdot\check{\mathbf n}\,v\,ds=\int_\Omega fv\,dx.$$
#
# O termo de contorno se divide em três partes. Em $\Gamma_{\text{left}}\cup\Gamma_{\text{right}}$ ele some porque a função
# teste se anula ali ($v\in V_{h0}$). Em $\Gamma_{\text{ad}}$ ele some porque $\mu\nabla u\cdot\check{\mathbf n}=0$. A
# Eq. (3.14) é exatamente o que sobra.
#
# A recíproca é o ponto importante. Se $u$ é suave e satisfaz (3.14) para toda $v$ que se anula só em
# $\Gamma_{\text{left}}\cup\Gamma_{\text{right}}$, voltando a integração por partes obtemos
# $\int_\Omega(-\nabla\cdot\mu\nabla u-f)v+\int_{\Gamma_{\text{ad}}}\mu\partial_nu\,v=0$. Tomando primeiro $v$ com
# suporte no interior, vem a EDP. Depois, como $v$ é livre em $\Gamma_{\text{ad}}$, vem $\mu\partial_nu=0$ ali. A
# condição de Neumann homogênea é **natural**: ela não é imposta no espaço, sai da própria formulação, e basta
# "não fazer nada" em $\Gamma_{\text{ad}}$. No discreto, ela só vale de forma aproximada (fraca): $\partial_n u_h$
# não é exatamente zero na parede, mas tende a zero com o refinamento.

# %% [markdown]
# ## 3–4. Caso $\mu_A=\mu_B=1$, $f=0$: comparação com a solução exata
#
# Sem fonte e com $\mu$ constante, a solução só depende de $x$ e é afim:
# $u(\mathbf x)=u_\ell-(u_\ell-u_r)\,x/L_x$, com $\nabla u=(-(u_\ell-u_r)/L_x,\,0)$. Ela satisfaz a EDP, as
# condições de Dirichlet e $\partial_n u=\partial_y u=0$ nas paredes adiabáticas. Como $u\in\mathbb P_1$, o
# espaço P1 a contém, e a solução de Galerkin deve ser **exatamente** $u$ (erro só de arredondamento).

# %%
uleft, uright = 100.0, 1.0
for lc in (0.1, 0.05, 0.025):
    mesh = GenerateMesh(lc)
    r = SolvePoisson(mesh, muA=1.0, muB=1.0, f=0.0, uleft=uleft, uright=uright)
    uh = r["u"]
    x = fd.SpatialCoordinate(mesh)
    ue = uleft - (uleft - uright) * x[0] / Lx
    gradue = fd.as_vector([-(uleft - uright) / Lx, 0.0])
    errorL2 = fd.assemble(((uh - ue) ** 2) * fd.dx)
    errorH1 = errorL2 + fd.assemble(fd.inner(fd.grad(uh) - gradue, fd.grad(uh) - gradue) * fd.dx)
    print(f"lc = {lc:5.3f} ({r['ncells']:6d} triângulos):  |-L2error = {np.sqrt(errorL2):.3e}"
          f"   |-H1error = {np.sqrt(errorH1):.3e}")

mesh = GenerateMesh(0.025)
r1 = SolvePoisson(mesh, 1.0, 1.0, 0.0, uleft, uright)
VTKFile("paraview/u_muB1.pvd").write(r1["u"])
fig, ax = plt.subplots(figsize=(5.5, 4.5))
c = tripcolor(r1["u"], axes=ax, cmap="coolwarm"); fig.colorbar(c, ax=ax)
tricontour(r1["u"], axes=ax, levels=np.linspace(1, 100, 12), colors="k", linewidths=0.6)
ax.set_aspect("equal"); ax.set_title(r"$u_h$, $\mu_A=\mu_B=1$, $f=0$")
fig.tight_layout(); fig.savefig("figuras/ex03_exata.png", dpi=130); plt.show()

# %% [markdown]
# Os erros são da ordem de $10^{-12}$ a $10^{-13}$, o que confirma que a implementação reproduz a solução afim
# exatamente. As isolinhas são verticais e atravessam as inclusões sem perturbação, porque com
# $\mu_A=\mu_B$ elas não existem do ponto de vista físico.

# %% [markdown]
# ## 5. Variação de $\mu_B$ nas duas situações
#
# * **Situação 1:** $f=0$, $u_\ell=100$, $u_r=1$.
# * **Situação 2:** $f=100$, $u_\ell=u_r=0$.
#
# Usamos $\mu_A=1$ e $\mu_B\in\{10^{-2},10^{-1},1,10,10^2,10^4\}$, com malha de $h\approx0{,}025$.

# %%
muBs = [1e-2, 1e-1, 1.0, 10.0, 1e2, 1e4]
situ = {1: dict(f=0.0, uleft=100.0, uright=1.0), 2: dict(f=100.0, uleft=0.0, uright=0.0)}
res = {}
for s, d in situ.items():
    for muB in muBs:
        res[s, muB] = SolvePoisson(mesh, muA=1.0, muB=muB, **d)
        VTKFile(f"paraview/u_sit{s}_muB{muB:g}.pvd").write(res[s, muB]["u"])

fig, axs = plt.subplots(2, len(muBs), figsize=(3.2 * len(muBs), 6.4))
for i, s in enumerate((1, 2)):
    for j, muB in enumerate(muBs):
        ax = axs[i, j]; u = res[s, muB]["u"]
        tripcolor(u, axes=ax, cmap="coolwarm")
        tricontour(u, axes=ax, levels=12, colors="k", linewidths=0.5)
        for (cx, cy), rr in zip([(0.5, 1.0), (1.0, 1.5), (1.5, 1.0)], radii):
            ax.add_patch(plt.Circle((cx, cy), rr, fill=False, ec="w", lw=1, ls="--"))
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"sit. {s}, $\\mu_B={muB:g}$", fontsize=10)
fig.tight_layout(); fig.savefig("figuras/ex03_muB.png", dpi=120); plt.show()

# %% [markdown]
# **Discussão.**
#
# * **Situação 1.** Com $\mu_B\ll\mu_A$, as inclusões são isolantes: o calor as contorna, as isolinhas se
#   concentram dentro delas (gradiente grande) e o fluxo total cai. Com $\mu_B\gg\mu_A$, elas são condutoras: a
#   temperatura dentro de cada uma fica praticamente uniforme, as isolinhas são "expulsas" delas e se curvam em
#   volta, e o fluxo total aumenta.
# * **Situação 2.** Com fonte uniforme e paredes laterais a 0, o perfil é aproximadamente uma parábola em $x$
#   (máximo $f L_x^2/8\mu = 50$ para $\mu=1$ uniforme). Com inclusões muito condutoras, cada inclusão fica a
#   temperatura quase constante e "achata" o perfil. Com inclusões isolantes, o calor gerado dentro delas sai
#   com dificuldade e elas aquecem mais.

# %% [markdown]
# ## 6–8. Fluxos de calor, $\mu_{\text{eff}}$ e balanço de energia
#
# **Convenção de sinal.** O fluxo de calor é $\mathbf q=-\mu\nabla u$, e $\Phi_\Gamma=\int_\Gamma\mathbf q\cdot\check{\mathbf n}\,ds$ é
# o calor que **sai** por $\Gamma$. Com $\check{\mathbf n}=-\check{\mathbf e}_1$ à esquerda e $+\check{\mathbf e}_1$ à direita:
#
# * Com essa convenção, o $Q_{\text{in}}=\int_{\Gamma_\text{left}}\mu_A\nabla u_h\cdot\check{\mathbf e}_1\,ds$ das notas é exatamente
#   $\Phi_{\text{left}}$ (pois $\check{\mathbf n}=-\check{\mathbf e}_1$), e $Q_{\text{out}}=\int_{\Gamma_\text{right}}-\mu_A\nabla u_h\cdot\check{\mathbf e}_1\,ds=\Phi_{\text{right}}$.
#   As duas grandezas são "positivas para fora". O `Qleft` do esqueleto, `inner(mu grad u, n) ds(left)`, vale $-\Phi_{\text{left}}$.
# * O balanço global, obtido integrando a EDP e usando que o fluxo é nulo em $\Gamma_{\text{ad}}$, é
#   $$\Phi_{\text{left}}+\Phi_{\text{right}}=S=\int_\Omega f\,dx .$$
#
# **Duas formas de calcular o fluxo.**
#
# * *Direta:* $-\int_\Gamma\mu\nabla u_h\cdot\check{\mathbf n}\,ds$, que usa o gradiente constante do elemento vizinho à parede.
#   Tem erro $O(h)$.
# * *Consistente (variacional):* para a solução exata, $\int_\Gamma\mu\partial_nu\,w\,ds=a(u,w)-(f,w)$ para qualquer $w$.
#   Tomando $w_h$ igual a 1 nos nós de $\Gamma$ e 0 nos demais, vem
#   $\Phi_\Gamma\approx-[a(u_h,w_h)-(f,w_h)]$. Esse é o "fluxo de reação" do sistema linear, e ele satisfaz o balanço
#   discreto exatamente.
#
# **Condutividade efetiva** (situação 1): $\mu_{\text{eff}}=\dfrac{|Q|/L_y}{|u_\ell-u_r|/L_x}$, a condutividade de um
# meio homogêneo que transmitiria o mesmo fluxo sob o mesmo salto de temperatura.

# %%
print("Situação 1 (f = 0, u_l = 100, u_r = 1)")
print(f"{'mu_B':>8s} {'Phi_left(dir)':>14s} {'Phi_right(dir)':>15s} {'Phi_left(cons)':>15s} {'Phi_right(cons)':>16s} {'mu_eff':>8s}")
mueff = []
for muB in muBs:
    r = res[1, muB]
    Q = abs(r["Phi_left_c"])
    me = (Q / Ly) / (abs(100.0 - 1.0) / Lx)
    mueff.append(me)
    print(f"{muB:8g} {r['Phi_left']:14.4f} {r['Phi_right']:15.4f} {r['Phi_left_c']:15.4f} {r['Phi_right_c']:16.4f} {me:8.4f}")

print("\nSituação 2 (f = 100, u_l = u_r = 0)")
print(f"{'mu_B':>8s} {'S':>10s} {'soma Phi (dir)':>15s} {'erro rel.':>10s} {'soma Phi (cons)':>16s} {'erro rel.':>10s}")
for muB in muBs:
    r = res[2, muB]
    sd = r["Phi_left"] + r["Phi_right"]; sc = r["Phi_left_c"] + r["Phi_right_c"]
    print(f"{muB:8g} {r['S']:10.4f} {sd:15.4f} {abs(sd-r['S'])/r['S']:10.2e} {sc:16.6f} {abs(sc-r['S'])/r['S']:10.2e}")

# %%
# mu_eff em mais valores de mu_B e convergência do fluxo direto com h
muB_dense = np.logspace(-3, 4, 15)
me_dense = []
for muB in muB_dense:
    r = SolvePoisson(mesh, 1.0, muB, **situ[1])
    me_dense.append(abs(r["Phi_left_c"]) / Ly / (99.0 / Lx))
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].semilogx(muB_dense, me_dense, "o-")
axs[0].set_xlabel(r"$\mu_B/\mu_A$"); axs[0].set_ylabel(r"$\mu_{\mathrm{eff}}$"); axs[0].grid(alpha=.3)
axs[0].set_title("Condutividade efetiva (situação 1)")
hs, ed, ec = [], [], []
for lc in (0.2, 0.1, 0.05, 0.025, 0.0125):
    m = GenerateMesh(lc); r = SolvePoisson(m, 1.0, 1e2, **situ[2])
    hs.append(r["hmax"]); ed.append(abs(r["Phi_left"] + r["Phi_right"] - r["S"]) / r["S"])
    ec.append(abs(r["Phi_left_c"] + r["Phi_right_c"] - r["S"]) / r["S"] + 1e-16)
axs[1].loglog(hs, ed, "o-", label="fluxo direto")
axs[1].loglog(hs, ec, "s-", label="fluxo consistente")
axs[1].loglog(hs, [ed[0] * (h / hs[0]) for h in hs], "k--", lw=.8, label="$O(h)$")
axs[1].set_xlabel("h"); axs[1].set_ylabel(r"$|\Phi_\ell+\Phi_r-S|/S$"); axs[1].legend(); axs[1].grid(which="both", alpha=.3)
axs[1].set_title(r"Balanço de energia, situação 2, $\mu_B=100$")
fig.tight_layout(); fig.savefig("figuras/ex03_fluxos.png", dpi=130); plt.show()

# %% [markdown]
# **Discussão.**
#
# * **Item 6 (situação 1).** $\Phi_{\text{left}}<0$, ou seja, o calor entra pela parede quente, e
#   $\Phi_{\text{right}}=-\Phi_{\text{left}}$, porque não há fonte. Com $\mu_B=1$, $|Q|=99$, que é exatamente
#   $\mu\,L_y\,(u_\ell-u_r)/L_x$.
# * **Item 7.** $\mu_{\text{eff}}$ cresce de forma monótona com $\mu_B$, mas satura. Inclusões isolantes
#   ($\mu_B\to0$) só tiram área útil do meio. Inclusões perfeitamente condutoras ($\mu_B\to\infty$) viram curtos
#   isotérmicos, mas o calor ainda precisa atravessar o fundo entre elas. Os dois limites ficam perto de 1,
#   porque a fração de área das inclusões é pequena ($\phi\approx 11{,}6\%$). Um modelo de Maxwell–Garnett
#   ($\mu_{\text{eff}}\approx\mu_A\frac{1+\phi\beta}{1-\phi\beta}$, com $\beta=\frac{\mu_B-\mu_A}{\mu_B+\mu_A}$ e
#   $\phi\approx0{,}116$) prevê $\approx0{,}79$ e $\approx1{,}26$ nos limites, contra $0{,}81$ ($\mu_B=0{,}01$) e $1{,}29$ ($\mu_B=10^4$) obtidos.
#   A diferença vem da disposição finita das inclusões e da interação com as paredes.
# * **Item 8 (situação 2).** O fluxo consistente fecha o balanço $\Phi_\ell+\Phi_r=S=400$ até o arredondamento,
#   para qualquer $\mu_B$. O fluxo direto erra alguns por cento numa malha grossa, e o erro cai como $O(h)$.
#   Esse é o mesmo efeito do pôster: o gradiente P1 junto à parede é só de primeira ordem. A diferença não é um
#   erro da solução $u_h$, e sim do pós-processamento do fluxo.

# %% [markdown]
# ## 9. Temperatura média nas inclusões ($\mu_B\gg\mu_A$)
#
# $\bar T_i^h=\frac1{|\omega_i|}\int_{\omega_i}u_h\,dx$. A área $|\omega_i|$ é calculada na malha (o polígono inscrito), e
# não pela fórmula $\pi r_i^2$, para que a média de uma constante seja exatamente a constante.

# %%
mesh = GenerateMesh(0.025)
Tbar = {}
for s in (1, 2):
    r = SolvePoisson(mesh, 1.0, 1e4, **situ[s])
    Tbar[s] = r["Tmean"]
    # variação dentro de cada inclusão: max - min dos valores nodais de u_h nas células da inclusão
    print(f"Situação {s}, mu_B/mu_A = 1e4:")
    for k in range(ninclusions):
        print(f"   T_{k+1} = {r['Tmean'][k]:.6f}")
json.dump({"situacao1_muB1e4_lc0.025": list(Tbar[1]), "situacao2_muB1e4_lc0.025": list(Tbar[2])},
          open("temperaturas_medias.json", "w"), indent=1)

# %% [markdown]
# Na situação 1, as inclusões 1 e 3 ficam simétricas em relação a $x=1$ e a temperatura do problema é
# antissimétrica em torno de $50{,}5$ ($\bar T_1+\bar T_3\approx101$). A inclusão 2 está sobre o eixo $x=1$ e fica a
# $\approx50{,}5$. Esses valores são usados como $u_i$ no Exercício 4 (gravados em `temperaturas_medias.json`).
# Na situação 2, por simetria, $\bar T_1\approx\bar T_3$.

# %% [markdown]
# ## 10. Convergência de $\bar T_i^h$ com $h$
#
# Referência: a mesma conta numa malha muito fina ($h\approx0{,}004$, cerca de $5\times10^5$ triângulos).

# %%
lcs = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
lc_ref = 0.004
mref = GenerateMesh(lc_ref)
for s in (1, 2):
    Tref = SolvePoisson(mref, 1.0, 1e4, **situ[s])["Tmean"]
    print(f"Situação {s}: referência (lc={lc_ref}) T = {Tref}")
    H, E = [], []
    for lc in lcs:
        r = SolvePoisson(GenerateMesh(lc), 1.0, 1e4, **situ[s])
        H.append(r["hmax"]); E.append(np.abs(r["Tmean"] - Tref))
    E = np.array(E)
    print(f"  {'lc':>8s} {'h_max':>8s} " + " ".join(f"{'|err T'+str(k+1)+'|':>11s}" for k in range(3)))
    for lc, h, e in zip(lcs, H, E):
        print(f"  {lc:8.5f} {h:8.5f} " + " ".join(f"{x:11.3e}" for x in e))
    rates = np.log(E[:-1] / E[1:]) / np.log(np.array(H[:-1]) / np.array(H[1:]))[:, None]
    print("  taxas observadas (entre malhas consecutivas):")
    for k in range(3):
        print(f"    T{k+1}: " + " ".join(f"{x:5.2f}" for x in rates[:, k])
              + f"   | inclinação por mínimos quadrados (sem a última malha): "
              f"{np.polyfit(np.log(H[:-1]), np.log(E[:-1, k]), 1)[0]:.2f}")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for k in range(3):
        ax.loglog(H, E[:, k], "o-", label=f"inclusão {k+1}")
    ax.loglog(H, [E[0, 0] * (h / H[0]) ** 2 for h in H], "k--", lw=.8, label="$O(h^2)$")
    ax.set_xlabel("h"); ax.set_ylabel(r"$|\bar T_i^h-\bar T_i^{\mathrm{ref}}|$")
    ax.set_title(f"Situação {s}, $\\mu_B/\\mu_A=10^4$"); ax.grid(which="both", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"figuras/ex03_conv_Tmedia_sit{s}.png", dpi=130); plt.show()

# %% [markdown]
# **Discussão.** O erro de $\bar T_i^h$ cai pelo menos como $O(h^2)$: as inclinações ajustadas ficam entre 2 e 3,5. Isso é o
# esperado para um funcional linear suave da solução (uma média) com P1. A taxa é a do erro em $L^2$ (dualidade de
# Aubin–Nitsche) ou até melhor, porque a média sobre a inclusão filtra parte do erro, que oscila.
#
# Há duas fontes de erro que caem juntas: o erro de Galerkin de $u_h$ e o erro geométrico, já que o círculo é
# aproximado por um polígono cuja área erra por $O(h^2)$. As taxas entre malhas consecutivas são irregulares por
# dois motivos:
#
# * as malhas não são encaixadas: cada `lc` gera uma malha nova, com nós em outras posições;
# * na malha mais fina, o próprio erro da referência ($h\approx0{,}004$) já pesa.
#
# Por isso a última malha não entra no ajuste.
