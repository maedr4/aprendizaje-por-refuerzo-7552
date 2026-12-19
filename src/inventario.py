"""Entorno propio (Python puro): inventario de botellones de agua en una tienda de barrio.

MDP
---
* Estado S = (stock al abrir, día de la semana): stock 0..20, día 0 (lunes) .. 6 (domingo).
  Son 21 x 7 = 147 estados.
* Acciones A (4): pedir 0, 4, 8 o 12 botellones al distribuidor, que entrega antes de abrir.
  Lo que no cabe en la bodega (capacidad 20) no se pide.
* Transición: la demanda del día es Poisson con media según el día (más alta el fin de semana).
  Se vende min(stock, demanda); la demanda no atendida se pierde.
* Recompensa (versión "v2", la final), en USD del día:
      + 1.20 por botellón vendido (margen)
      - 2.00 si hace un pedido (transporte)
      - 0.15 por botellón que queda al cierre (almacenamiento y capital inmovilizado)
      - 1.00 por cliente que se va sin agua (pérdida de confianza)
  La versión "v1" (descartada) solo restaba costos y no premiaba vender.
* Episodio: 28 días (cuatro semanas). gamma = 0.95.
"""
from __future__ import annotations

import numpy as np

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
DEMANDA_MEDIA = np.array([4.0, 4.0, 4.5, 5.0, 6.5, 9.0, 7.5])  # botellones por día


class InventarioEnv:
    """Entorno con la interfaz pedida: ``reset() -> estado`` y ``step(a) -> (estado, recompensa, done)``."""

    ACCIONES = (0, 4, 8, 12)
    CAPACIDAD = 20
    DIAS_EPISODIO = 28
    MARGEN = 1.20
    COSTO_PEDIDO = 2.00
    COSTO_ALMACEN = 0.15
    PENALIZACION_QUIEBRE = 1.00

    def __init__(self, recompensa: str = "v2", stock_inicial: int = 8, semilla: int | None = None):
        if recompensa not in ("v1", "v2"):
            raise ValueError("recompensa debe ser 'v1' o 'v2'")
        if not 0 <= stock_inicial <= self.CAPACIDAD:
            raise ValueError(f"stock_inicial debe estar entre 0 y {self.CAPACIDAD}")
        self.version = recompensa
        self.stock_inicial = stock_inicial
        self.rng = np.random.default_rng(semilla)
        self.n_acciones = len(self.ACCIONES)
        self.forma_estado = (self.CAPACIDAD + 1, len(DIAS))
        self.stock = stock_inicial
        self.dia = 0
        self.info: dict = {}

    @property
    def estado(self) -> tuple[int, int]:
        return (self.stock, self.dia % 7)

    def reset(self, semilla: int | None = None) -> tuple[int, int]:
        if semilla is not None:
            self.rng = np.random.default_rng(semilla)
        self.stock = self.stock_inicial
        self.dia = 0
        self.info = {}
        return self.estado

    def recompensa_de(self, vendidos: int, pedido: int, sobrante: int, faltantes: int) -> float:
        costo_pedido = self.COSTO_PEDIDO if pedido > 0 else 0.0
        if self.version == "v1":
            # v1: solo costos. El agente aprende que no pedir nunca "cuesta" menos.
            return -(costo_pedido + self.COSTO_ALMACEN * sobrante)
        return (self.MARGEN * vendidos - costo_pedido - self.COSTO_ALMACEN * sobrante
                - self.PENALIZACION_QUIEBRE * faltantes)

    def step(self, accion: int):
        if not 0 <= accion < self.n_acciones:
            raise ValueError(f"acción inválida: {accion}")
        if self.dia >= self.DIAS_EPISODIO:
            raise RuntimeError("el episodio terminó: llame a reset() antes de step()")
        pedido = min(self.ACCIONES[accion], self.CAPACIDAD - self.stock)
        self.stock += pedido
        demanda = int(self.rng.poisson(DEMANDA_MEDIA[self.dia % 7]))
        vendidos = min(self.stock, demanda)
        faltantes = demanda - vendidos
        self.stock -= vendidos
        recompensa = self.recompensa_de(vendidos, pedido, self.stock, faltantes)
        self.info = {"día": DIAS[self.dia % 7], "pedido": pedido, "demanda": demanda,
                     "vendidos": vendidos, "faltantes": faltantes}
        self.dia += 1
        done = self.dia >= self.DIAS_EPISODIO
        return self.estado, float(recompensa), done


def ganancia_v2(info: dict, stock_final: int) -> float:
    """Ganancia del día con la recompensa v2, para comparar políticas entrenadas con v1."""
    return (InventarioEnv.MARGEN * info["vendidos"] - (InventarioEnv.COSTO_PEDIDO if info["pedido"] else 0.0)
            - InventarioEnv.COSTO_ALMACEN * stock_final - InventarioEnv.PENALIZACION_QUIEBRE * info["faltantes"])


def entrenar_q(env: InventarioEnv, episodios: int = 20000, alpha: float = 0.1, gamma: float = 0.95,
               eps_inicio: float = 1.0, eps_min: float = 0.02, eps_decay: float = 0.9997, semilla: int = 42):
    """Q-Learning tabular sobre el entorno de inventario."""
    rng = np.random.default_rng(semilla)
    Q = np.zeros(env.forma_estado + (env.n_acciones,))
    epsilon = eps_inicio
    recompensas, epsilons = [], []
    for ep in range(episodios):
        s = env.reset(semilla=semilla + ep)
        total, done = 0.0, False
        while not done:
            a = int(rng.integers(env.n_acciones)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            objetivo = r + (0.0 if done else gamma * np.max(Q[s2]))
            Q[s][a] += alpha * (objetivo - Q[s][a])
            s = s2
            total += r
        recompensas.append(total)
        epsilons.append(epsilon)
        epsilon = max(eps_min, epsilon * eps_decay)
    return Q, np.array(recompensas), np.array(epsilons)


def politica_q(Q):
    return lambda s: int(np.argmax(Q[s]))


def politica_aleatoria(semilla: int = 0):
    rng = np.random.default_rng(semilla)
    return lambda s: int(rng.integers(len(InventarioEnv.ACCIONES)))


def politica_fija(accion: int):
    return lambda s: accion


def politica_s_S(s_min: int = 6):
    """Heurística clásica: si el stock baja de ``s_min``, pedir 12."""
    return lambda s: 3 if s[0] < s_min else 0


def evaluar_politica(politica, episodios: int = 500, semilla: int = 10_000) -> dict:
    """Ganancia (recompensa v2) y métricas de servicio de una política."""
    env = InventarioEnv("v2")
    ganancias, faltantes, demanda, stock_medio, pedidos = [], 0, 0, [], 0
    for ep in range(episodios):
        s = env.reset(semilla=semilla + ep)
        total, done = 0.0, False
        while not done:
            s, r, done = env.step(politica(s))
            total += r
            faltantes += env.info["faltantes"]
            demanda += env.info["demanda"]
            stock_medio.append(s[0])
            pedidos += env.info["pedido"] > 0
        ganancias.append(total)
    g = np.array(ganancias)
    return {"ganancia media (USD/28 días)": g.mean(), "desv. est.": g.std(),
            "nivel de servicio %": 100 * (1 - faltantes / demanda),
            "stock medio al cierre": float(np.mean(stock_medio)),
            "pedidos por semana": pedidos / episodios / 4}


def demo_episodio(Q, semilla: int = 7, dias: int = 14, imprimir=print) -> float:
    """Juega un episodio con la política aprendida e imprime estado, acción y recompensa por día."""
    env = InventarioEnv("v2")
    s = env.reset(semilla=semilla)
    total = 0.0
    imprimir(f"{'día':>3} {'semana':<10}{'stock':>6} {'acción':>10} {'demanda':>8} {'vende':>6} "
             f"{'falta':>6} {'cierre':>7} {'recompensa':>11}")
    for t in range(dias):
        a = int(np.argmax(Q[s]))
        s2, r, done = env.step(a)
        total += r
        i = env.info
        imprimir(f"{t + 1:>3} {i['día']:<10}{s[0]:>6} {'pedir ' + str(i['pedido']):>10} {i['demanda']:>8} "
                 f"{i['vendidos']:>6} {i['faltantes']:>6} {s2[0]:>7} {r:>+11.2f}")
        s = s2
        if done:
            break
    imprimir(f"Recompensa acumulada en {dias} días: {total:+.2f} USD")
    return total


if __name__ == "__main__":
    # Demostración en vivo: entrena (≈5 s) y juega dos semanas imprimiendo cada día.
    import argparse

    parser = argparse.ArgumentParser(description="Entrena el agente de inventario y muestra un episodio.")
    parser.add_argument("--semilla", type=int, default=7, help="semilla de la demanda del episodio")
    parser.add_argument("--dias", type=int, default=14, help="días a mostrar (máx. 28)")
    args = parser.parse_args()
    Q, recompensas, _ = entrenar_q(InventarioEnv("v2"))
    print(f"Entrenado: ganancia media primeros 100 episodios = {recompensas[:100].mean():.1f} USD, "
          f"últimos 100 = {recompensas[-100:].mean():.1f} USD\n")
    demo_episodio(Q, semilla=args.semilla, dias=min(args.dias, InventarioEnv.DIAS_EPISODIO))
