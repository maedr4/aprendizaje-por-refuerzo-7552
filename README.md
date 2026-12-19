# Tarea 3 · Aprendizaje por refuerzo

Base de Conocimiento · Ingeniería de Software · 7.º semestre · ESPOCH

| Parte | Contenido |
|---|---|
| A | Diagnóstico del agente de Q-Learning roto en CartPole: 4 errores, versión corregida, curvas y evaluación |
| B | Q-Learning en MountainCar-v0 (discretización 20 × 20, γ = 0.99, exploración lineal) |
| C | Entorno propio en Python puro: inventario de botellones de agua de una tienda de barrio |

## Estructura

```
tarea3-refuerzo/
├─ notebooks/tarea3_refuerzo.ipynb   notebook principal con las partes A, B y C, ya ejecutado
├─ src/qlearning.py                  agente roto, agente corregido, MountainCar, evaluación
├─ src/inventario.py                 entorno InventarioEnv (reset/step) y su Q-Learning
├─ resultados/                       figuras (.png) y tablas (.csv)
├─ tests/                            pruebas automáticas (pytest)
└─ requirements.txt
```

## Instalación y ejecución

Requisitos: Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

| Qué | Comando |
|---|---|
| Abrir el notebook | `jupyter notebook notebooks/tarea3_refuerzo.ipynb` → *Run All* (≈ 1 min) |
| Ejecutarlo sin abrirlo | `jupyter nbconvert --to notebook --execute --inplace notebooks/tarea3_refuerzo.ipynb` |
| Episodio en vivo del entorno propio | `python -m src.inventario --semilla 7 --dias 14` |
| Pruebas | `python -m pytest -q` |

## Resultados principales

| Parte | Resultado |
|---|---|
| A | Evaluación sin exploración (20 episodios): roto 9.35 de media; corregido 139.65 |
| B | Primera llegada a la meta en el episodio 1532; 92 % de éxito en los últimos 500 episodios; 18/20 sin exploración |
| C | Q-Learning: 131.16 USD por 28 días y 98.1 % de servicio; supera a la política aleatoria (84.82) y a «pedir 8 cada día» (81.66) |
