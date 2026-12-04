"""
Fio helicoidal (tubo) gerado com a API Python do gmsh.

Curva central:
    gamma(t) = 0.01 * (cos(10 t), t, sin(10 t)),   -10 <= t <= 10
Diametro do fio: 0.001 (raio 0.0005).

Construcao: o disco de raio 0.0005, perpendicular a gamma'(-10) e centrado
em gamma(-10), e varrido por um movimento helicoidal (rotacao em torno do
eixo y + translacao em y). Como a helice e invariante por esse movimento
rigido, o solido gerado e exatamente o tubo em torno de gamma. A varredura
e feita em varios trechos (cada um com menos de meia volta, exigencia do
kernel "geo" do gmsh).

Tags fisicas (para usar no Firedrake com ds(tag) / dx(tag)):
    1 -> secao transversal inicial  (t = -10)
    2 -> secao transversal final    (t = +10)
    3 -> restante da fronteira (superficie lateral)
    4 -> volume do fio

Uso:
    python fio_helicoidal.py                    # lc padrao = 2.5e-4
    python fio_helicoidal.py --lc 5e-4          # malha mais grossa
    python fio_helicoidal.py --lc 2.5e-4 --gui  # abre a interface do gmsh

No Firedrake:
    mesh = Mesh("fio_helicoidal.msh")
    ds(1), ds(2), ds(3)  # inicial, final, lateral
"""

import argparse
import math

import gmsh

# ---------------------------------------------------------------------------
# Parametros do problema
# ---------------------------------------------------------------------------
A = 0.01            # fator de escala da curva
OMEGA = 10.0        # frequencia angular
T0, T1 = -10.0, 10.0
DIAMETRO = 0.001
RAIO = DIAMETRO / 2

TAG_INICIAL = 1
TAG_FINAL = 2
TAG_LATERAL = 3
TAG_VOLUME = 4


def gamma(t):
    return (A * math.cos(OMEGA * t), A * t, A * math.sin(OMEGA * t))


def dgamma(t):
    """Vetor tangente gamma'(t)."""
    return (-A * OMEGA * math.sin(OMEGA * t), A, A * OMEGA * math.cos(OMEGA * t))


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


def construir_fio(lc=2.5e-4, trechos_por_volta=8, ordem=1,
                  arquivo="fio_helicoidal.msh", gui=False, msh2=False):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("fio_helicoidal")
    # pontos de controle usados para representar as curvas helicoidais
    # criadas na varredura (o padrao 5 deixa erro visivel no raio)
    gmsh.option.setNumber("Geometry.ExtrudeSplinePoints", 30)
    geo = gmsh.model.geo

    # --- Secao transversal inicial: disco normal a gamma'(T0) --------------
    c = gamma(T0)
    T = _unit(dgamma(T0))
    N = (-math.cos(OMEGA * T0), 0.0, -math.sin(OMEGA * T0))  # normal principal
    B = _cross(T, N)                                          # binormal
    centro = geo.addPoint(*c, lc)
    pts = []
    for k in range(4):
        a = k * math.pi / 2
        p = [c[i] + RAIO * (math.cos(a) * N[i] + math.sin(a) * B[i]) for i in range(3)]
        pts.append(geo.addPoint(*p, lc))
    arcos = [geo.addCircleArc(pts[k], centro, pts[(k + 1) % 4]) for k in range(4)]
    disco = geo.addPlaneSurface([geo.addCurveLoop(arcos)])

    # --- Varredura helicoidal em trechos ------------------------------------
    # angulo total = OMEGA*(T1-T0); rotacao em torno de +y por -dtheta leva
    # (cos th, sin th) em (cos(th+dtheta), sin(th+dtheta)) no plano xz
    theta_total = OMEGA * (T1 - T0)
    n_trechos = max(int(math.ceil(theta_total / (2 * math.pi) * trechos_por_volta)), 3)
    dtheta = theta_total / n_trechos
    dy = A * (T1 - T0) / n_trechos
    assert dtheta < math.pi, "cada trecho precisa ter menos de meia volta"

    topo = (2, disco)
    volumes, lateral = [], []
    for _ in range(n_trechos):
        out = geo.twist([topo], 0, 0, 0, 0, dy, 0, 0, 1, 0, -dtheta)
        topo = out[0]                       # nova secao (topo do trecho)
        volumes.append(out[1][1])           # volume do trecho
        lateral += [e[1] for e in out[2:]]  # 4 superficies laterais
    geo.synchronize()

    # --- Grupos fisicos ------------------------------------------------------
    gmsh.model.addPhysicalGroup(2, [disco], TAG_INICIAL, name="secao_inicial")
    gmsh.model.addPhysicalGroup(2, [topo[1]], TAG_FINAL, name="secao_final")
    gmsh.model.addPhysicalGroup(2, lateral, TAG_LATERAL, name="lateral")
    gmsh.model.addPhysicalGroup(3, volumes, TAG_VOLUME, name="fio")

    # --- Tamanho caracteristico do elemento ---------------------------------
    gmsh.option.setNumber("Mesh.MeshSizeMin", lc)
    gmsh.option.setNumber("Mesh.MeshSizeMax", lc)

    gmsh.model.mesh.generate(3)
    if ordem > 1:
        gmsh.model.mesh.setOrder(ordem)
    if msh2:
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)

    gmsh.write(arquivo)

    if gui:
        gmsh.fltk.run()
    gmsh.finalize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lc", type=float, default=2.5e-4,
                    help="tamanho caracteristico do elemento (padrao 2.5e-4)")
    ap.add_argument("--trechos-por-volta", type=int, default=8,
                    help="trechos da varredura por volta da helice (padrao 8)")
    ap.add_argument("--ordem", type=int, default=1,
                    help="ordem geometrica dos elementos (padrao 1). Atencao: com 2 "
                         "o gmsh gera alguns elementos curvos invertidos")
    ap.add_argument("--msh2", action="store_true",
                    help="salva no formato MSH 2.2 em vez do 4.1")
    ap.add_argument("-o", "--saida", default="fio_helicoidal.msh")
    ap.add_argument("--gui", action="store_true", help="abre a GUI do gmsh")
    args = ap.parse_args()
    construir_fio(args.lc, args.trechos_por_volta, args.ordem, args.saida,
                  args.gui, args.msh2)
