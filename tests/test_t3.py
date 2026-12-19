"""Pruebas del entorno propio, la discretización y los agentes de Q-Learning."""
import numpy as np
import pytest

from src.inventario import (
    InventarioEnv,
    entrenar_q,
    evaluar_politica,
    ganancia_v2,
    politica_fija,
    politica_q,
    politica_s_S,
)
from src.qlearning import (
    Discretizador,
    bins_cartpole,
    disc_cartpole,
    discretizador_mountaincar,
    entrenar_corregido,
    entrenar_roto,
    media_movil,
)


# ---------------------------------------------------------------- entorno propio
def test_reset_devuelve_estado():
    env = InventarioEnv()
    s = env.reset(semilla=0)
    assert s == (8, 0)


def test_step_devuelve_tupla_de_tres():
    env = InventarioEnv()
    env.reset(semilla=0)
    salida = env.step(1)
    assert len(salida) == 3
    estado, recompensa, done = salida
    assert isinstance(estado, tuple) and len(estado) == 2
    assert isinstance(recompensa, float)
    assert done is False


def test_al_menos_tres_acciones():
    assert InventarioEnv().n_acciones >= 3


def test_episodio_termina_en_28_dias():
    env = InventarioEnv()
    env.reset(semilla=1)
    pasos, done = 0, False
    while not done:
        _, _, done = env.step(0)
        pasos += 1
    assert pasos == 28


def test_step_tras_fin_de_episodio_falla():
    env = InventarioEnv()
    env.reset(semilla=1)
    for _ in range(InventarioEnv.DIAS_EPISODIO):
        env.step(0)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_stock_inicial_invalido():
    with pytest.raises(ValueError):
        InventarioEnv(stock_inicial=25)


def test_stock_respeta_capacidad():
    env = InventarioEnv()
    env.reset(semilla=2)
    for _ in range(28):
        s, _, _ = env.step(3)  # pedir 12 siempre
        assert 0 <= s[0] <= InventarioEnv.CAPACIDAD
        assert env.info["vendidos"] <= env.info["demanda"]


def test_accion_invalida():
    env = InventarioEnv()
    env.reset()
    with pytest.raises(ValueError):
        env.step(9)


def test_recompensa_v2_formula():
    env = InventarioEnv("v2")
    r = env.recompensa_de(vendidos=5, pedido=8, sobrante=3, faltantes=2)
    assert np.isclose(r, 1.2 * 5 - 2.0 - 0.15 * 3 - 1.0 * 2)
    assert np.isclose(ganancia_v2({"vendidos": 5, "pedido": 8, "faltantes": 2}, 3), r)


def test_recompensa_v1_solo_costos():
    env = InventarioEnv("v1")
    assert env.recompensa_de(vendidos=10, pedido=0, sobrante=0, faltantes=0) == 0
    assert env.recompensa_de(vendidos=10, pedido=4, sobrante=2, faltantes=0) < 0


def test_reproducible_con_semilla():
    a, b = InventarioEnv(), InventarioEnv()
    a.reset(semilla=5); b.reset(semilla=5)  # noqa: E702
    assert [a.step(1) for _ in range(5)] == [b.step(1) for _ in range(5)]


def test_q_learning_supera_politica_fija():
    Q, r, _ = entrenar_q(InventarioEnv("v2"), episodios=4000, semilla=0)
    assert r[-500:].mean() > r[:500].mean()  # la recompensa sube con el tiempo
    g_q = evaluar_politica(politica_q(Q), episodios=200)["ganancia media (USD/28 días)"]
    g_fija = evaluar_politica(politica_fija(2), episodios=200)["ganancia media (USD/28 días)"]
    assert g_q > g_fija


def test_heuristica_s_S():
    p = politica_s_S(6)
    assert p((3, 0)) == 3 and p((10, 0)) == 0


# ---------------------------------------------------------------- discretización
def test_bins_cartpole_indices_validos():
    bins = bins_cartpole(10)
    assert all(len(b) == 9 for b in bins)
    for obs in ([-5, -5, -1, -5], [0, 0, 0, 0], [5, 5, 1, 5]):
        idx = disc_cartpole(np.array(obs, dtype=float), bins)
        assert all(0 <= i <= 9 for i in idx)


def test_discretizador_extremos():
    d = Discretizador([0.0, -1.0], [1.0, 1.0], [10, 4])
    assert d([0.0, -1.0]) == (0, 0)
    assert d([1.0, 1.0]) == (9, 3)  # el borde superior cae en la última casilla
    assert d([2.0, -3.0]) == (9, 0)  # fuera de rango se recorta


def test_qtable_mountaincar_forma():
    d = discretizador_mountaincar(20, 20)
    assert tuple(d.n) == (20, 20)


def test_media_movil():
    x = np.arange(1, 6, dtype=float)
    np.testing.assert_allclose(media_movil(x, 2), [1, 1.5, 2.5, 3.5, 4.5])


# ---------------------------------------------------------------- Parte A
def test_agente_corregido_aprende_mas_que_el_roto():
    _, r_roto, eps_roto = entrenar_roto(episodios=300, semilla=0)
    _, r_corr, eps_corr = entrenar_corregido(episodios=300, eps_decay=0.99, semilla=0)
    assert np.all(eps_roto == 1.0)  # EPS_DECAY = 1 nunca cambia epsilon
    assert eps_corr[-1] < eps_corr[0]
    assert r_corr[-100:].mean() > 2 * r_roto[-100:].mean()


def test_roto_tiene_q_acotada_por_gamma_cero():
    Q, _, _ = entrenar_roto(episodios=50, semilla=0)
    assert Q.max() <= 1.0  # con gamma = 0 y Q = alpha*(r - Q) nunca supera r = 1
