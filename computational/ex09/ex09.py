# %% [markdown]
# # Exercício Computacional 9 — Elastostática em 2D e 3D
#
# $-\nabla\cdot\boldsymbol\sigma=\mathbf f$ em $\Omega$, com $\boldsymbol\sigma=\lambda(\nabla\cdot\mathbf u)\mathbf I+\mu(\nabla\mathbf u+\nabla\mathbf u^\top)$,
# $\mathbf u=\mathbf 0$ em $\Gamma_{\text{bottom}}$, $\mathbf u=(0;0{,}1)^\top$ em $\Gamma_{\text{top}}$ e $\boldsymbol\sigma\check{\mathbf n}=\mathbf 0$ no
# resto do contorno ($\Gamma_N$). Dados: $E=10$, $\nu=0{,}3$, $\mathbf f=\mathbf 0$ e $\boldsymbol{\mathcal F}=\mathbf 0$.
#
# A malha 2D é a da função `CreateMeshBody` do professor (`create_body_2d.py`), com o tamanho `lc` como argumento. O solver e a
# malha 3D estão em `corpo.py`. O item 7 (axissimétrico) é **opcional** e não foi feito.
#
# ## 1. Formulação variacional contínua
#
# Multiplicamos por $\mathbf v$ e integramos por partes:
# $\int_\Omega\boldsymbol\sigma(\mathbf u):\nabla\mathbf v\,dx-\int_{\partial\Omega}(\boldsymbol\sigma\check{\mathbf n})\cdot\mathbf v\,ds=\int_\Omega\mathbf f\cdot\mathbf v\,dx$.
# Como $\boldsymbol\sigma$ é simétrico, $\boldsymbol\sigma:\nabla\mathbf v=\boldsymbol\sigma:\boldsymbol\varepsilon(\mathbf v)$, com $\boldsymbol\varepsilon(\mathbf v)=\frac12(\nabla\mathbf v+\nabla\mathbf v^\top)$. Os espaços são
#
# * **tentativa:** $V_g=\{\mathbf v\in[H^1(\Omega)]^2:\ \mathbf v=\mathbf u_{\text{bottom}}\text{ em }\Gamma_{\text{bottom}},\ \mathbf v=\mathbf u_{\text{top}}\text{ em }\Gamma_{\text{top}}\}$;
# * **teste:** $V_0=\{\mathbf v\in[H^1(\Omega)]^2:\ \mathbf v=\mathbf 0\text{ em }\Gamma_{\text{bottom}}\cup\Gamma_{\text{top}}\}$.
#
# O problema é: achar $\mathbf u\in V_g$ tal que $a(\mathbf u,\mathbf v)=\ell(\mathbf v)$ para todo $\mathbf v\in V_0$, com
#
# $$a(\mathbf u,\mathbf v)=\int_\Omega 2\mu\,\boldsymbol\varepsilon(\mathbf u):\boldsymbol\varepsilon(\mathbf v)+\lambda(\nabla\cdot\mathbf u)(\nabla\cdot\mathbf v)\,dx,\qquad
#   \ell(\mathbf v)=\int_\Omega\mathbf f\cdot\mathbf v\,dx+\int_{\Gamma_N}\boldsymbol{\mathcal F}\cdot\mathbf v\,ds=0 .$$
#
# A forma $a$ é contínua e simétrica. Ela é coerciva em $V_0$ pela desigualdade de Korn, já que $\mathbf v=\mathbf 0$ numa
# parte do contorno de medida positiva elimina os movimentos rígidos. Por Lax–Milgram, há solução única.
#
# ## 2. Formulação discreta
#
# Com uma triangulação $\mathcal T_h$, $W_h=\{\mathbf v_h\in[C^0(\bar\Omega)]^2:\ \mathbf v_h|_K\in[\mathbb P_1(K)]^2\ \forall K\in\mathcal T_h\}$,
# $V_{hg}=W_h\cap V_g$ e $V_{h0}=W_h\cap V_0$ (os dados de Dirichlet são constantes em cada face, logo P1 os representa
# exatamente). O problema é: achar $\mathbf u_h\in V_{hg}$ tal que $a(\mathbf u_h,\mathbf v_h)=\ell(\mathbf v_h)$ para todo $\mathbf v_h\in V_{h0}$. São 2 graus de
# liberdade por vértice. Em 3D, basta trocar $[\,\cdot\,]^2$ por $[\,\cdot\,]^3$.

# %%
import warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import firedrake as fd
from firedrake.output import VTKFile
from create_body_2d import CreateMeshBody
from corpo import make_mesh_3d, solve, width, BOTTOM, TOP, FREE, E, NU, MU, LAM, H, NECK

os.makedirs("figuras", exist_ok=True)
os.makedirs("paraview", exist_ok=True)
print(f"mu = {MU:.5f}   lambda = {LAM:.5f}   largura do pescoço = {NECK:.5f}")

# %% [markdown]
# ## 3. Solução em 2D

# %%
def tri_data(mesh):
    xy = mesh.coordinates.dat.data_ro
    return xy, mesh.coordinates.function_space().cell_node_map().values


def plot2d(mesh, r, fname, title):
    xy, cells = tri_data(mesh)
    U, s = r["u"].dat.data_ro, r["sv"].dat.data_ro
    sc = s[r["sv"].function_space().cell_node_map().values[:, 0]]
    fig, axs = plt.subplots(1, 4, figsize=(13, 6.5))
    axs[0].triplot(xy[:, 0], xy[:, 1], cells, lw=.25, color="k"); axs[0].set_title("malha")
    for ax, val, t in ((axs[1], U[:, 0], "$u_1$"), (axs[2], U[:, 1], "$u_2$")):
        c = ax.tricontourf(mtri.Triangulation(xy[:, 0], xy[:, 1], cells), val, levels=20, cmap="viridis")
        fig.colorbar(c, ax=ax); ax.set_title(t)
    d = xy + U                                     # configuração deformada, escala 1:1
    axs[3].triplot(xy[:, 0], xy[:, 1], cells, lw=.1, color="0.7")
    c = axs[3].tripcolor(d[:, 0], d[:, 1], cells, facecolors=sc, cmap="inferno")
    fig.colorbar(c, ax=axs[3]); axs[3].set_title(r"$\sigma_V$ (DG0), deformada 1:1")
    for ax in axs:
        ax.set_aspect("equal"); ax.set_xlim(-0.03, 0.46); ax.set_ylim(-0.05, 2.55)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(fname, dpi=120); plt.show()


mesh, tags = CreateMeshBody()          # lc = 0.05, como no original
for tag, name in ((BOTTOM, "bottom"), (TOP, "top"), (FREE, "livre")):
    print(f"comprimento da fronteira {name:6s}: {fd.assemble(fd.Constant(1.0)*fd.ds(tag, domain=mesh)):.5f}")
rc = solve(mesh)
print(f"{rc['ncells']} triângulos, {rc['ndof']} GL")
VTKFile("paraview/2d_engastado.pvd").write(rc["u"], rc["sv"])
plot2d(mesh, rc, "figuras/ex09_2d_engastado.png", "Item 3–4: topo com $\\mathbf{u}=(0;\\,0{,}1)$")

# %% [markdown]
# O lado esquerdo ($x_1=0$) pertence a $\Gamma_N$: ele é uma borda **livre**, e não um eixo de simetria. O corpo 2D é,
# portanto, assimétrico. A carga passa pelas extremidades, centradas em $x_1=0{,}2$, mas o centro do pescoço está em
# $x_1\approx0{,}047$. Essa excentricidade gera flexão, e ao ser puxado o corpo se endireita: o pescoço se desloca cerca
# de $0{,}11$ para a direita, um valor da mesma ordem do alongamento imposto.
#
# ## 4. Tensão de von Mises
#
# A fórmula $\mathbf s=\boldsymbol\sigma-\frac{\operatorname{tr}\boldsymbol\sigma}{3}\mathbf I$ é a do tensor $3\times3$. Um problema 2D com esse $\lambda$ corresponde a **deformação
# plana** ($\varepsilon_{33}=0$), em que $\sigma_{33}=\lambda\nabla\cdot\mathbf u=\nu(\sigma_{11}+\sigma_{22})\neq0$. Por isso montamos o tensor $3\times3$ com esse $\sigma_{33}$
# antes de calcular o desviador. Usar a fórmula só com o bloco $2\times2$ daria um "desviador" com traço não nulo.
# A projeção $L^2$ em DG0 dá a média de $\sigma_V$ em cada célula.
#
# ## 5. Topo com $u_1$ livre
#
# Agora só $u_2=0{,}1$ é imposto em $\Gamma_{\text{top}}$, com `DirichletBC(V.sub(1), ...)`. Na formulação, os espaços mudam: as
# funções teste só precisam ter $v_2=0$ no topo. Como $v_1$ fica livre ali, aparece a condição natural
# $(\boldsymbol\sigma\check{\mathbf n})_1=\sigma_{12}=0$, ou seja, um apoio deslizante sem atrito.

# %%
rf = solve(mesh, lateral_free=True)
VTKFile("paraview/2d_deslizante.pvd").write(rf["u"], rf["sv"])
plot2d(mesh, rf, "figuras/ex09_2d_deslizante.png", "Item 5: topo com $u_2=0{,}1$ e $u_1$ livre")


def top_u1(mesh, r):
    xy, _ = tri_data(mesh)
    u1 = r["u"].dat.data_ro[np.isclose(xy[:, 1], H), 0]
    return u1.min(), u1.max()


print("u_1 no topo (min, max): engastado (%.2e, %.2e)   deslizante (%.2e, %.2e)" % (*top_u1(mesh, rc), *top_u1(mesh, rf)))

# %% [markdown]
# ### Refinamento e verificação
#
# Comparamos a força vertical no topo, $F=\int_{\Gamma_{\text{top}}}\sigma_{22}\,ds$, e o máximo de $\sigma_V$. A força é calculada de
# forma consistente, $F=a(\mathbf u_h,\mathbf w_h)$, com $\mathbf w_h=\mathbf e_2$ nos nós do topo e zero nos demais. Há três testes:
#
# * **equilíbrio:** $F_{\text{top}}+F_{\text{bottom}}=0$;
# * **trabalho:** $a(\mathbf u_h,\mathbf u_h)=0{,}1\,F$, o Princípio dos Trabalhos Virtuais com $\mathbf v=\mathbf u_h$;
# * **estimativa 1D:** barra de seção variável, $F_{1D}=\delta\big/\int_0^H\frac{dy}{E'A(y)}$, com $E'=E/(1-\nu^2)$ em deformação plana
#   e $E'=E$ em 3D. Ela despreza a flexão e os efeitos de seção.

# %%
ys = np.linspace(0, H, 20001)
F1D_2 = 0.1 * E / (1 - NU ** 2) / np.trapezoid(1 / width(ys), ys)
F1D_3 = 0.1 * E / np.trapezoid(1 / (np.pi * width(ys) ** 2), ys)


def line(tag, lc, r):
    print(f"{tag:>14s} {lc[0]:6.3f} {lc[1]:7.4f} {r['ncells']:8d} {r['ndof']:8d} {r['Ftop']:10.6f} "
          f"{abs(r['Ftop']+r['Fbot']):10.1e} {abs(r['energy']-0.1*r['Ftop']):10.1e} {r['sv'].dat.data_ro.max():9.4f}")


head = f"{'caso':>14s} {'lc':>6s} {'lc_pesc':>7s} {'células':>8s} {'GL':>8s} {'F_top':>10s} {'|Ft+Fb|':>10s} {'|a-dF|':>10s} {'max s_V':>9s}"
print(head)
for l in (0.1, 0.05, 0.025, 0.0125):
    m, _ = CreateMeshBody(l); lc = (l, 0.1 * l)      # no pescoço, o tamanho é 0.1*lc
    line("engastado P1", lc, solve(m)); line("deslizante P1", lc, solve(m, lateral_free=True))
line("engastado P2", lc, solve(m, degree=2)); line("deslizante P2", lc, solve(m, lateral_free=True, degree=2))
print(f"\nestimativa 1D (sem flexão): F = {F1D_2:.6f}")

# %% [markdown]
# **Discussão (2D).**
#
# * O equilíbrio e o trabalho fecham até o arredondamento. A força P1 decresce com o refinamento em direção ao
#   valor P2 ($F\approx0{,}0598$). Isso é o esperado: com deslocamento imposto, a energia discreta é sempre maior ou igual à
#   exata, então o método é "rígido demais".
# * A força é só cerca de 67% da estimativa 1D ($0{,}0895$). A diferença é a flexão causada pela excentricidade, que
#   torna o corpo mais flexível.
# * $\sigma_V$ se concentra no pescoço, com máximo $\approx1{,}12$ no lado do arco. A tensão média ali é $F/0{,}0944\approx0{,}63$. O máximo é
#   maior porque a flexão se soma à tração no lado curvo.
# * Liberar $u_1$ no topo muda pouco: a força cai 0,2%, e no topo $u_1$ fica entre $-0{,}9\cdot10^{-3}$ e $1{,}7\cdot10^{-3}$
#   (deformação local, sem translação apreciável). O corpo é simétrico em relação a $y=H/2$, e por isso quase não há
#   força lateral a liberar. A rotação das extremidades
#   continua bloqueada nos dois casos, e é ela que controla a flexão.
# * Como $\sigma_V/E\approx0{,}11$, as deformações no pescoço são da ordem de 10%. O modelo linear, de pequenas deformações, está
#   no limite da validade. Os números são a solução correta do problema linear proposto, não uma previsão para
#   um material real.

# %% [markdown]
# ## 6. Versão 3D
#
# A geometria da Figura 9.5 é a revolução do perfil 2D em torno de $x_1=0$: raio $0{,}4$ nas extremidades e raio $0{,}0944$ no
# pescoço. Os dados são os mesmos, com $\mathbf u_{\text{top}}=(0;0{,}1;0)^\top$. O código é o mesmo `solve`, que se adapta à dimensão da
# malha. Em 3D, o tensor já é $3\times3$, e a fórmula de von Mises se aplica diretamente.

# %%
print(head)
for lc in ((0.12, 0.04), (0.09, 0.025), (0.06, 0.016), (0.045, 0.011)):
    m3 = make_mesh_3d(*lc)
    r3 = solve(m3)
    line("3D engastado", lc, r3)
r3f = solve(m3, lateral_free=True)
line("3D deslizante", lc, r3f)
print(f"\nestimativa 1D: F = {F1D_3:.6f}   volume: malha {fd.assemble(fd.Constant(1.0)*fd.dx(domain=m3)):.5f}, "
      f"exato {np.trapezoid(np.pi*width(ys)**2, ys):.5f}")
VTKFile("paraview/3d_engastado.pvd").write(r3["u"], r3["sv"])
VTKFile("paraview/3d_deslizante.pvd").write(r3f["u"], r3f["sv"])

# %%
# superfície deformada colorida por sigma_V e corte pelo plano z = 0
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
X = m3.coordinates.dat.data_ro; C = m3.coordinates.function_space().cell_node_map().values
U = r3["u"].dat.data_ro; s = r3["sv"].dat.data_ro[r3["sv"].function_space().cell_node_map().values[:, 0]]
faces = np.concatenate([C[:, [0, 1, 2]], C[:, [0, 1, 3]], C[:, [0, 2, 3]], C[:, [1, 2, 3]]])
owner = np.tile(np.arange(len(C)), 4)
_, idx, cnt = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
ext = idx[cnt == 1]                                  # faces de contorno: pertencem a um só tetraedro
D = X + U
fig = plt.figure(figsize=(14, 6.5))
ax = fig.add_subplot(1, 3, 1, projection="3d")
norm = plt.Normalize(0, s.max())
pc = Poly3DCollection(D[faces[ext]][:, :, [0, 2, 1]], facecolors=plt.cm.inferno(norm(s[owner[ext]])),
                      edgecolors="k", linewidths=0.03)
ax.add_collection3d(pc); ax.set_xlim(-.5, .5); ax.set_ylim(-.5, .5); ax.set_zlim(0, 2.5); ax.set_box_aspect((1, 1, 2.5))
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_3$"); ax.set_zlabel("$x_2$"); ax.set_title(r"$\sigma_V$ na superfície deformada")
cen = X[C].mean(1)
ax = fig.add_subplot(1, 3, 2)
sel = np.abs(cen[:, 2]) < 0.02
p = ax.scatter(cen[sel, 0], cen[sel, 1], c=s[sel], s=6, cmap="inferno", norm=norm)
fig.colorbar(p, ax=ax); ax.set_aspect("equal"); ax.set_title(r"$\sigma_V$, células com $|x_3|<0{,}02$")
ax = fig.add_subplot(1, 3, 3)
yb = np.linspace(0, H, 49); ym = 0.5 * (yb[1:] + yb[:-1])
for mm, rr, lab, cc in ((mesh, rc, "2D", "C0"), (m3, r3, "3D", "C3")):
    xx = mm.coordinates.dat.data_ro; cc_ = mm.coordinates.function_space().cell_node_map().values
    yc = xx[cc_].mean(1)[:, 1]; sv = rr["sv"].dat.data_ro[rr["sv"].function_space().cell_node_map().values[:, 0]]
    ax.plot(ym, [sv[(yc >= a) & (yc < b)].max() for a, b in zip(yb[:-1], yb[1:])], cc, label=lab + ": máximo na seção")
ax.plot(ys, r3["Ftop"] / (np.pi * width(ys) ** 2), "k--", lw=.9, label="3D: $F/A(x_2)$")
ax.set_xlabel("$x_2$"); ax.set_ylabel(r"$\sigma_V$"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figuras/ex09_3d.png", dpi=120); plt.show()
print("max |u_1| em 3D:", np.abs(U[:, 0]).max(), "   max |u_1| em 2D:", np.abs(rc["u"].dat.data_ro[:, 0]).max())

# %% [markdown]
# **Discussão (3D).**
#
# * O corpo 3D é simétrico em torno do eixo, então a carga é centrada e **não há flexão**. O deslocamento lateral
#   máximo é $\approx0{,}0036$ (contração de Poisson e acomodação do arco), cerca de 30 vezes menor do que em 2D.
# * A força fica a cerca de 4% da estimativa 1D ($0{,}0381$), contra 33% de diferença em 2D. Isso confirma que a
#   diferença do caso 2D vem da flexão.
# * O máximo de $\sigma_V$ está no pescoço e vale cerca de 1,35, próximo da tensão média $F/(\pi r^2)\approx1{,}31$. Perto do pescoço, $\sigma_V$ segue $F/A(x_2)$. Em
#   3D a área cai com o quadrado do raio, e por isso a tensão se concentra mais no pescoço do que em 2D.
# * Em 3D, a força P1 *cresce* um pouco com o refinamento, ao contrário do caso 2D. O motivo é geométrico: a malha de faces planas
#   fica por dentro da superfície curva, e a seção do pescoço, que controla a rigidez, é menor nas malhas
#   grossas. Esse erro supera o excesso de rigidez do P1.
# * O caso 2D (deformação plana, corpo assimétrico) não é, portanto, uma aproximação do caso 3D. A redução correta para 2D é
#   a axissimétrica, do item opcional.
