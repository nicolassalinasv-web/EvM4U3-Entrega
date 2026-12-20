# Desarrollo de la evaluación sumativa del Módulo 4, Unidad 3

Este repositorio reúne el desarrollo reproducible del caso didáctico SIAE-ML con datos sintéticos.

| Archivo o carpeta | Contenido |
| --- | --- |
| [analisis_u3.py](analisis_u3.py) | Análisis exploratorio, regresión, clasificación, agrupamiento y detección de anomalías. |
| [datos/](datos/) | Cuatro conjuntos de datos utilizados. |
| [resultados/](resultados/) | Estadísticos exploratorios, configuraciones probadas, métricas y predicciones. |
| [resultados/resumen.json](resultados/resumen.json) | Resultados consolidados, tamaños de muestra, semilla y versiones. |

## Ejecutar en VS Code

Abre la carpeta del repositorio y ejecuta estos comandos en la terminal PowerShell de VS Code.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analisis_u3.py
```

El script guarda los CSV, los gráficos PNG y el resumen JSON en `resultados/`. La ejecución original se realizó con Python 3.10.11 y semilla 42.
