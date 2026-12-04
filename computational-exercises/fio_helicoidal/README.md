# Fio helicoidal (gmsh + Firedrake)

Malha 3D de um fio (tubo de diâmetro 0.001) em torno da curva

    gamma(t) = 0.01 (cos(10t), t, sin(10t)),   -10 <= t <= 10

## Gerar a malha

```bash
python fio_helicoidal.py --lc 2.5e-4          # lc = tamanho característico do elemento
python fio_helicoidal.py --lc 5e-4 -o grossa.msh
```

| lc     | tetraedros | tempo  |
|--------|-----------:|-------:|
| 5e-4   | ~97 mil    | ~20 s  |
| 2.5e-4 | ~640 mil   | ~45 s  |

## Tags físicas

| tag | entidade                       | uso no Firedrake |
|----:|--------------------------------|------------------|
| 1   | seção transversal inicial      | `ds(1)`          |
| 2   | seção transversal final        | `ds(2)`          |
| 3   | restante da fronteira (lateral)| `ds(3)`          |
| 4   | volume do fio                  | `dx(4)`          |

## Testar no Firedrake

```bash
export OMPI_MCA_btl=self,vader   # necessário nesta máquina: sem isso o MPI trava
export OMP_NUM_THREADS=1
. ~/usp/elementos-finitos/firedrake/venv-firedrake/bin/activate
python teste_firedrake.py fio_helicoidal.msh
```

O teste confere as áreas de `ds(1..3)`, o volume de `dx(4)`, que a soma das
tags cobre toda a fronteira e resolve um Poisson com Dirichlet nas duas seções.
As razões menores que 1 vêm da aproximação poligonal do círculo da seção e
tendem a 1 ao refinar (0,90 → 0,97 nas seções de lc = 5e-4 para 2.5e-4).
