# SafeBuild AI - versión simple

Detecta **casco (`helmet`)** y **sin casco (`no_helmet`)** con la cámara de la laptop usando YOLO, y dibuja
**3 gráficas** del entrenamiento. Son solo dos programas:

| Archivo | Qué hace |
|---|---|
| `entrenar.py` | Descarga/usa el dataset, entrena YOLO, guarda el mejor modelo en `modelos/best.pt` y dibuja las 3 gráficas |
| `camara.py` | Abre la cámara, detecta casco / sin casco en vivo (verde / rojo) y muestra FPS |

> Es una herramienta de apoyo: muestra **detecciones del modelo**, no identifica personas. Las métricas salen de un
> dataset público, no de una obra real.

## 1. Instalación (Windows, terminal de VS Code)

1. Mira tu versión de Python: `python --version` (si no existe, prueba `py --version`).
   Sirve **3.10, 3.11 o 3.12**. Si no tienes Python o tienes 3.13 o más nuevo y la instalación falla, instala Python 3.12 desde python.org (marca *Add Python to PATH*).
2. Abre esta carpeta en VS Code (`File > Open Folder`) y en la terminal ejecuta:

```powershell
py -3.12 -m venv .venv              # si no tienes el comando py: python -m venv .venv
.\.venv\Scripts\Activate.ps1        # si PowerShell lo bloquea: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt     # instala ultralytics (incluye PyTorch CPU y OpenCV) y matplotlib
```
3. En VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → elige el de `.venv`.

## 2. Dataset
- **Opción A (automática):** no hagas nada; `entrenar.py` lo descarga la primera vez (**~650 MB**) en `datos/`.
- **Opción B (ya lo tienes):** si un compañero ya lo descargó, copia su carpeta para que exista
  `datos\construction-ppe\images\train` y `datos\construction-ppe\images\val`. Entonces no se descarga nada.
- Si falla la descarga, revisa tu internet y vuelve a ejecutar: el programa lo intenta de nuevo.

## 3. Entrenar y ver las gráficas

```powershell
python entrenar.py --rapido     # PRIMERO: prueba corta para comprobar que todo funciona (no sirve como modelo final)
python entrenar.py              # entrenamiento normal
python entrenar.py --epocas 15 --imgsz 320 --fraccion 0.5     # versión más ligera si tu laptop va lenta
```
- Al terminar se guardan las gráficas en `resultados\entrenamiento_FECHA\graficas\` y se abre esa carpeta.
- El mejor modelo se copia a `modelos\best.pt` (el anterior se respalda).
- **En CPU puede tardar mucho** (la barra de YOLO muestra el tiempo por época). Si es demasiado, baja `--epocas`, `--imgsz` o `--fraccion`.
- Rehacer solo las gráficas: `python entrenar.py --solo-graficas resultados\entrenamiento_FECHA`

### Las 3 gráficas (cómo explicarlas)
1. **`1_perdidas_por_epoca.png` – Descenso del error (gradiente descendente).** Cada época el modelo ajusta sus pesos para reducir el error (cajas, clasificación). Si la línea de *validación* sube mientras la de *entrenamiento* baja → **sobreajuste**.
2. **`2_metricas_por_epoca.png` – Precisión, recall, mAP50 y mAP50-95 por época.** Muestra cuánto aprende con cada vuelta y en qué época llega al mejor mAP50.
3. **`3_matriz_de_confusion.png` – Qué acierta y qué confunde.** Columna = clase real, fila = predicha; la diagonal son los aciertos; "fondo" = no detectó nada. Están resaltadas `helmet` y `no_helmet`.

Además se guarda `resumen_metricas.json` con precisión, recall y mAP **reales de tu entrenamiento** (global, `helmet` y `no_helmet`). Usa esos números en tu informe, no los de otros proyectos.

## 4. Cámara en vivo
```powershell
python camara.py                     # cámara 0
python camara.py --camara 1          # otra cámara
python camara.py --imgsz 416         # más precisión (320 = más rápido)
python camara.py --fuente video.mp4  # probar con un video
```
Teclas: **Q** salir · **S** guardar captura (`capturas/`). Si no abre la cámara: cierra Teams/Zoom y prueba `--camara 1`.

## 5. Dónde cambiar o agregar cosas
Cada archivo empieza con una sección `1. CONFIGURACION` y está dividido en secciones numeradas.

| Quiero... | Dónde |
|---|---|
| Cambiar épocas, tamaño de imagen, batch | `entrenar.py` → sección 1 (`EPOCAS`, `IMGSZ`, `BATCH`) |
| Usar otro modelo base (p. ej. `yolo11n.pt`) | `entrenar.py` → `MODELO_BASE` |
| **Agregar una gráfica** | `entrenar.py` → sección 4: escribe `def grafica_xxx(ctx)` (copia una existente) y agrégala a la lista `GRAFICAS` |
| Cambiar confianza, colores, resolución | `camara.py` → sección 1 |
| Agregar lógica por fotograma (contar, guardar CSV, alertas) | `camara.py` → función `detectar()` o el bucle de `main()` |
| Cambiar lo que se dibuja | `camara.py` → sección 5 (`dibujar_detecciones`, `dibujar_panel`) |

`ctx["csv"]` trae todas las columnas de `results.csv` (por ejemplo `lr/pg0`, la tasa de aprendizaje) para nuevas gráficas.

## 6. Qué se probó y qué no
Probado (Linux, Python 3.12, Ultralytics 8.4.220, solo CPU): descarga del dataset, entrenamiento corto, las 3 gráficas, evaluación, `camara.py` con video y con cámara **simulada** (teclas S y Q, desconexión, modelo ausente, cámara inexistente).
**No probado:** Windows, una webcam real y un entrenamiento completo. La calidad de detección depende de tu entrenamiento; con un entrenamiento corto en CPU el modelo será débil.

## 7. Licencias
- Código y modelos de **Ultralytics: AGPL-3.0** (obligaciones si distribuyes el proyecto).
- Dataset **Construction-PPE: CC BY 4.0** según la copia descargada (cita: *Ultralytics Construction-PPE Dataset*). Verifica la licencia vigente en docs.ultralytics.com antes de publicar.
