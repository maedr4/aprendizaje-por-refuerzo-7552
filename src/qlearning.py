"""Q-Learning tabular para CartPole (agente roto y corregido) y MountainCar."""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

# ---------------------------------------------------------------------------
# Discretización
# ---------------------------------------------------------------------------
LIMITES_CARTPOLE = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]


def bins_cartpole(n_bins: int = 10) -> list[np.ndarray]:
    """Bordes internos usados por el código del enunciado (N_BINS - 1 cortes por variable)."""
    return [np.linspace(lo, hi, n_bins - 1) for lo, hi in LIMITES_CARTPOLE]


def disc_cartpole(obs, bins) -> tuple:
    """Índice de casilla (0 .. N_BINS-1) de cada una de las 4 variables de CartPole."""
    return tuple(int(np.digitize(obs[i], bins[i])) for i in range(4))


@dataclass
class Discretizador:
    """Divide cada variable continua en ``n`` casillas iguales entre ``bajo`` y ``alto``."""

    bajo: np.ndarray
    alto: np.ndarray
    n: np.ndarray
    ancho: np.ndarray = field(init=False)

    def __post_init__(self):
        self.bajo = np.asarray(self.bajo, dtype=float)
        self.alto = np.asarray(self.alto, dtype=float)
        self.n = np.asarray(self.n, dtype=int)
        self.ancho = (self.alto - self.bajo) / self.n

    def __call__(self, obs) -> tuple:
        idx = ((np.asarray(obs, dtype=float) - self.bajo) / self.ancho).astype(int)
        return tuple(np.clip(idx, 0, self.n - 1).tolist())


# ---------------------------------------------------------------------------
# Parte A · CartPole
# ---------------------------------------------------------------------------
def entrenar_roto(episodios: int = 3000, n_bins: int = 10, semilla: int = 42):
    """Reproduce el código del enunciado con sus 4 errores. Solo añade el registro de recompensas.

    Errores que se conservan a propósito:
      1. GAMMA = 0.0          -> el agente ignora el retorno futuro.
      2. EPS_DECAY = 1.0      -> la exploración nunca se programa (epsilon no decae).
      3. a = argmax(Q[s])     -> política 100 % codiciosa, epsilon no se usa.
      4. Q[s][a] = ALPHA*(...) -> asigna el error TD en vez de sumarlo: la función Q se borra.
    """
    env = gym.make("CartPole-v1")
    bins = bins_cartpole(n_bins)
    Q = np.zeros([n_bins] * 4 + [2])
    ALPHA = 0.1; GAMMA = 0.0; EPSILON = 1.0; EPS_MIN = 0.01; EPS_DECAY = 1.0  # noqa: E702,F841
    recompensas, epsilons = [], []
    for ep in range(episodios):
        obs, _ = env.reset(seed=semilla + ep)
        s = disc_cartpole(obs, bins); total = 0; done = False  # noqa: E702
        while not done:
            a = np.argmax(Q[s])  # siempre explotar
            obs2, r, done, trunc, _ = env.step(a)
            s2 = disc_cartpole(obs2, bins); done = done or trunc  # noqa: E702
            Q[s][a] = ALPHA * (r + GAMMA * np.max(Q[s2]) - Q[s][a])  # error aqui
            s = s2; total += r  # noqa: E702
        recompensas.append(total)
        epsilons.append(EPSILON)
    env.close()
    return Q, np.array(recompensas), np.array(epsilons)


def entrenar_corregido(episodios: int = 3000, n_bins: int = 10, alpha: float = 0.1, gamma: float = 0.99,
                       eps_inicio: float = 1.0, eps_min: float = 0.01, eps_decay: float = 0.998,
                       semilla: int = 42):
    """Misma discretización y entorno que el agente roto, con los 4 errores corregidos."""
    env = gym.make("CartPole-v1")
    bins = bins_cartpole(n_bins)
    rng = np.random.default_rng(semilla)
    Q = np.zeros([n_bins] * 4 + [2])
    epsilon = eps_inicio
    recompensas, epsilons = [], []
    for ep in range(episodios):
        obs, _ = env.reset(seed=semilla + ep)
        s = disc_cartpole(obs, bins)
        total, done = 0.0, False
        while not done:
            # Corrección 3: política epsilon-greedy (explorar con probabilidad epsilon).
            a = int(rng.integers(2)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            obs2, r, terminado, truncado, _ = env.step(a)
            s2 = disc_cartpole(obs2, bins)
            done = terminado or truncado
            # Corrección 1: gamma = 0.99 valora el retorno futuro.
            # Mejora adicional: si el palo cayó (terminado), no hay valor futuro que sumar.
            objetivo = r + (0.0 if terminado else gamma * np.max(Q[s2]))
            # Corrección 4: Q <- Q + alpha * (objetivo - Q)  (se SUMA el error TD).
            Q[s][a] += alpha * (objetivo - Q[s][a])
            s = s2
            total += r
        recompensas.append(total)
        epsilons.append(epsilon)
        # Corrección 2: epsilon decae por episodio hasta eps_min.
        epsilon = max(eps_min, epsilon * eps_decay)
    env.close()
    return Q, np.array(recompensas), np.array(epsilons)


def evaluar(Q, entorno: str, disc, episodios: int = 20, semilla: int = 1000) -> np.ndarray:
    """Recompensa total de ``episodios`` jugados sin exploración (siempre argmax Q)."""
    env = gym.make(entorno)
    totales = []
    for ep in range(episodios):
        obs, _ = env.reset(seed=semilla + ep)
        total, done = 0.0, False
        while not done:
            a = int(np.argmax(Q[disc(obs)]))
            obs, r, terminado, truncado, _ = env.step(a)
            total += r
            done = terminado or truncado
        totales.append(total)
    env.close()
    return np.array(totales)


def media_movil(x, ventana: int = 100) -> np.ndarray:
    """Media móvil con ventana creciente al inicio (misma longitud que ``x``)."""
    x = np.asarray(x, dtype=float)
    acumulado = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    inicio = np.maximum(0, idx - ventana)
    return (acumulado[idx] - acumulado[inicio]) / (idx - inicio)


# ---------------------------------------------------------------------------
# Parte B · MountainCar
# ---------------------------------------------------------------------------
def discretizador_mountaincar(n_pos: int = 20, n_vel: int = 20) -> Discretizador:
    env = gym.make("MountainCar-v0")
    d = Discretizador(env.observation_space.low, env.observation_space.high, [n_pos, n_vel])
    env.close()
    return d


def entrenar_mountaincar(episodios: int = 5000, n_pos: int = 20, n_vel: int = 20, alpha: float = 0.1,
                         gamma: float = 0.99, eps_inicio: float = 1.0, eps_min: float = 0.01,
                         episodios_exploracion: int = 2500, semilla: int = 42):
    """Q-Learning en MountainCar-v0.

    epsilon baja de forma lineal hasta ``eps_min`` en ``episodios_exploracion`` episodios.
    La Q-table empieza en 0: como toda recompensa es -1, los pares (s, a) no visitados
    parecen mejores que los visitados (inicialización optimista) y empujan a explorar.
    """
    env = gym.make("MountainCar-v0")
    disc = discretizador_mountaincar(n_pos, n_vel)
    rng = np.random.default_rng(semilla)
    Q = np.zeros((n_pos, n_vel, env.action_space.n))
    recompensas, epsilons, exitos = [], [], []
    for ep in range(episodios):
        epsilon = max(eps_min, eps_inicio - (eps_inicio - eps_min) * ep / episodios_exploracion)
        obs, _ = env.reset(seed=semilla + ep)
        s = disc(obs)
        total, done, terminado = 0.0, False, False
        while not done:
            a = int(rng.integers(3)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            obs2, r, terminado, truncado, _ = env.step(a)
            s2 = disc(obs2)
            objetivo = r + (0.0 if terminado else gamma * np.max(Q[s2]))
            Q[s][a] += alpha * (objetivo - Q[s][a])
            s = s2
            total += r
            done = terminado or truncado
        recompensas.append(total)
        epsilons.append(epsilon)
        exitos.append(bool(terminado))  # terminado = llegó a la bandera antes de 200 pasos
    env.close()
    return Q, np.array(recompensas), np.array(epsilons), np.array(exitos), disc


def episodios_aleatorios(entorno: str = "MountainCar-v0", episodios: int = 5, semilla: int = 0):
    """Recompensa total y éxito de un agente que elige acciones al azar."""
    env = gym.make(entorno)
    env.action_space.seed(semilla)
    filas = []
    for ep in range(episodios):
        obs, _ = env.reset(seed=semilla + ep)
        total, done, terminado, pos_max = 0.0, False, False, obs[0]
        while not done:
            obs, r, terminado, truncado, _ = env.step(env.action_space.sample())
            total += r
            pos_max = max(pos_max, obs[0])
            done = terminado or truncado
        filas.append({"episodio": ep + 1, "recompensa": total, "llegó a la meta": bool(terminado),
                      "posición máxima": round(float(pos_max), 3)})
    env.close()
    return filas
