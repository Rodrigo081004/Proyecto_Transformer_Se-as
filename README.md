# Sistema inteligente basado en arquitectura Transformer para el reconocimiento del alfabeto en lengua de señas

Proyecto final de Inteligencia Artificial (Universidad Andina del Cusco), equipo **Tralaleros**.
El sistema reconoce en tiempo real, con una cámara web, las letras del alfabeto de la lengua de señas americana (ASL)
mediante un **Vision Transformer (ViT)** adaptado con **transfer learning**, siguiendo la metodología **CRISP-DM**.

## Estado del proyecto

| Fase CRISP-DM | Estado | Entregable |
|---|---|---|
| 1. Comprensión del negocio | Completa (Avance 1) | Informe del Avance 1 |
| 2. Comprensión de los datos | Completa (Avance 1) | `notebooks/01_comprension_de_datos.ipynb`, `reports/` |
| 3. Preparación de los datos | Pendiente | — |
| 4. Modelado | Pendiente | — |
| 5. Evaluación | Pendiente | — |
| 6. Despliegue | Pendiente | `app/` |

## Estructura

```
ASL_ViT/
├── data/                 # dataset (no se sube al repositorio, ver data/README.md)
├── notebooks/            # ciencia de datos: un notebook por fase de CRISP-DM
│   ├── 01_comprension_de_datos.py     # fuente (formato percent, se abre en VS Code / Jupyter)
│   └── 01_comprension_de_datos.ipynb  # notebook ejecutado con sus resultados
├── reports/
│   ├── figures/          # figuras generadas por los notebooks
│   ├── tablas/           # tablas CSV
│   └── resumen_eda.json  # cifras del análisis exploratorio
├── tools/ejecutar_notebook.py         # ejecuta un notebook .py y guarda el .ipynb con salidas
├── app/                  # aplicación de despliegue (fase 6), separada de la ciencia de datos
└── requirements.txt
```

## Cómo reproducir la Fase 2

1. Descargar el dataset (ver `data/README.md`) y descomprimirlo en `data/raw/`.
2. Instalar dependencias: `pip install -r requirements.txt`
3. Ejecutar: `python tools/ejecutar_notebook.py notebooks/01_comprension_de_datos.py`
   (o abrir el notebook en Jupyter / VS Code y ejecutar todas las celdas).
