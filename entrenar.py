"""
entrenar.py - Entrena YOLO para detectar casco (helmet) y sin casco (no_helmet) y dibuja 3 graficas.

USO (desde la terminal de VS Code, con el entorno activado):
    python entrenar.py --rapido                     # prueba corta para ver que todo funciona
    python entrenar.py                              # entrenamiento normal (usa los valores de la seccion 1)
    python entrenar.py --epocas 20 --imgsz 320      # cambiar valores sin editar el archivo
    python entrenar.py --solo-graficas resultados/entrenamiento_XXXX   # rehacer graficas de un entrenamiento ya hecho

ESTRUCTURA DEL ARCHIVO (para encontrar y cambiar cosas facilmente):
    1. CONFIGURACION       -> numeros y rutas que puedes cambiar
    2. DATASET             -> descarga / localiza el dataset Construction-PPE
    3. ENTRENAMIENTO       -> entrena el modelo y copia el mejor a modelos/best.pt
    4. GRAFICAS            -> una funcion por grafica + lista GRAFICAS para agregar mas
    5. PROGRAMA PRINCIPAL  -> lee argumentos y ejecuta los pasos en orden
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # dibuja a archivos PNG; no abre ventanas (evita problemas en Windows)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

# =============================================================================
# 1. CONFIGURACION  (edita aqui)
# =============================================================================
CARPETA = Path(__file__).resolve().parent            # carpeta donde esta este archivo
CARPETA_DATOS = CARPETA / "datos"                    # aqui vive el dataset
CARPETA_RESULTADOS = CARPETA / "resultados"          # cada entrenamiento crea una subcarpeta
MODELO_FINAL = CARPETA / "modelos" / "best.pt"       # lo que usa camara.py

MODELO_BASE = "yolo26n.pt"          # modelo pequeno preentrenado (se descarga solo, ~5 MB)
MODELO_ALTERNATIVO = "yolo11n.pt"   # se usa si el principal no se puede cargar
NOMBRE_DATASET = "construction-ppe" # carpeta del dataset dentro de datos/
URL_DATASET = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"

# Las 12 clases del dataset (el orden NO se cambia: asi esta etiquetado)
NOMBRES_CLASES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
                  "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]
CLASES_INTERES = ("helmet", "no_helmet")

# Valores de entrenamiento pensados para una laptop SOLO CON CPU
EPOCAS = 30        # vueltas completas al dataset (mas epocas = mas tiempo)
IMGSZ = 416        # tamano de imagen (320 = mas rapido, 640 = mas preciso y mas lento)
BATCH = 8          # imagenes por paso; baja a 4 si te quedas sin memoria RAM
PACIENCIA = 10     # se detiene si no mejora en tantas epocas
SEMILLA = 0        # para que el entrenamiento sea repetible

# Modo --rapido: solo para comprobar que el flujo funciona (NO produce un buen modelo)
RAPIDO = {"epocas": 1, "fraccion": 0.05, "imgsz": 320, "batch": 8}


# =============================================================================
# 2. DATASET
# =============================================================================
def dataset_listo(raiz: Path) -> bool:
    return (raiz / "images" / "train").is_dir() and (raiz / "images" / "val").is_dir()


def buscar_dataset() -> Path | None:
    """Busca datos/construction-ppe (o una carpeta con images/train e images/val dentro de datos/)."""
    directa = CARPETA_DATOS / NOMBRE_DATASET
    if dataset_listo(directa):
        return directa
    for hijo in CARPETA_DATOS.glob("*"):
        if hijo.is_dir() and dataset_listo(hijo):
            return hijo
    return None


def descargar_dataset() -> Path:
    """Descarga y descomprime el dataset en datos/. Solo ocurre si todavia no esta en tu PC."""
    from ultralytics.utils.downloads import safe_download
    CARPETA_DATOS.mkdir(exist_ok=True)
    print(f"Descargando el dataset (~650 MB) en {CARPETA_DATOS} ...")
    try:
        archivo = safe_download(url=URL_DATASET, dir=CARPETA_DATOS, unzip=False, delete=False)
    except Exception as error:
        sys.exit(f"\nERROR: no se pudo descargar el dataset ({error}).\n"
                 "  -> Revisa tu internet, o descomprime el dataset que te entregaron dentro de esta carpeta\n"
                 "     para que exista datos/construction-ppe/images/train")
    destino = CARPETA_DATOS / NOMBRE_DATASET
    with zipfile.ZipFile(archivo) as z:
        # Algunos zip traen la carpeta construction-ppe/ y otros no: se maneja ambos casos
        raiz_zip = {n.split("/")[0] for n in z.namelist() if n.strip("/")}
        z.extractall(CARPETA_DATOS if raiz_zip == {NOMBRE_DATASET} else destino)
    Path(archivo).unlink(missing_ok=True)
    encontrado = buscar_dataset()
    if encontrado is None:
        sys.exit("ERROR: el dataset se descargo pero no tiene la estructura esperada (images/train, images/val).")
    return encontrado


def preparar_dataset() -> Path:
    """Devuelve la ruta del archivo .yaml que se le pasa a YOLO (con ruta absoluta a tu dataset)."""
    raiz = buscar_dataset() or descargar_dataset()
    print(f"Dataset: {raiz}")
    ruta_yaml = CARPETA_DATOS / "dataset.yaml"
    lineas = [f"path: {raiz.as_posix()}", "train: images/train", "val: images/val", "names:"]
    lineas += [f"  {i}: {nombre}" for i, nombre in enumerate(NOMBRES_CLASES)]
    ruta_yaml.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta_yaml


# =============================================================================
# 3. ENTRENAMIENTO
# =============================================================================
def cargar_modelo_base():
    from ultralytics import YOLO
    for nombre in (MODELO_BASE, MODELO_ALTERNATIVO):
        try:
            modelo = YOLO(nombre)
            print(f"Modelo base: {nombre}")
            return modelo
        except Exception as error:
            print(f"AVISO: no se pudo cargar {nombre}: {error}")
    sys.exit("ERROR: no se pudo cargar ningun modelo base. Revisa tu internet y vuelve a intentar.")


def entrenar(ruta_yaml: Path, epocas: int, imgsz: int, batch: int, fraccion: float) -> Path:
    """Entrena y devuelve la carpeta del entrenamiento (con weights/best.pt y results.csv)."""
    modelo = cargar_modelo_base()
    nombre = f"entrenamiento_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"\nEntrenando: {epocas} epocas, imgsz={imgsz}, batch={batch}, fraccion del dataset={fraccion}")
    print("En CPU esto puede tardar. Puedes ver el avance epoca por epoca abajo.\n")
    modelo.train(data=str(ruta_yaml), epochs=epocas, imgsz=imgsz, batch=batch, fraction=fraccion,
                 patience=PACIENCIA, seed=SEMILLA, project=str(CARPETA_RESULTADOS), name=nombre,
                 plots=False)  # las graficas las dibujamos nosotros (seccion 4)
    return Path(modelo.trainer.save_dir)


def instalar_mejor_modelo(carpeta_entrenamiento: Path) -> Path:
    """Copia weights/best.pt a modelos/best.pt (guarda copia del anterior si existia)."""
    mejor = carpeta_entrenamiento / "weights" / "best.pt"
    if not mejor.is_file():
        sys.exit(f"ERROR: no se encontro {mejor}. El entrenamiento no termino correctamente.")
    MODELO_FINAL.parent.mkdir(exist_ok=True)
    if MODELO_FINAL.exists():
        copia = MODELO_FINAL.with_name(f"best_anterior_{datetime.now():%Y%m%d_%H%M%S}.pt")
        shutil.copy2(MODELO_FINAL, copia)
        print(f"Copia del modelo anterior: {copia.name}")
    shutil.copy2(mejor, MODELO_FINAL)
    return MODELO_FINAL


def evaluar(mejor_pt: Path, ruta_yaml: Path, imgsz: int, carpeta: Path):
    """Valida los pesos con el dataset y devuelve las metricas (de aqui salen la matriz y los resumenes)."""
    from ultralytics import YOLO
    return YOLO(str(mejor_pt)).val(data=str(ruta_yaml), imgsz=imgsz, plots=True, verbose=False,  # plots=True: sin esto YOLO no calcula la matriz
                                   project=str(carpeta), name="evaluacion_final", exist_ok=True)


# =============================================================================
# 4. GRAFICAS
#    Cada grafica es una funcion con la forma:  def grafica_xxx(ctx) -> Path
#    'ctx' es un diccionario con:
#        ctx["csv"]      -> {"nombre de columna": [valores por epoca]}   (results.csv de YOLO)
#        ctx["matriz"]   -> matriz de confusion (numpy) o None
#        ctx["nombres"]  -> nombres de clases (+ "fondo" al final)
#        ctx["salida"]   -> carpeta donde guardar el PNG
#    Para AGREGAR una grafica: escribe su funcion y anadela a la lista GRAFICAS (al final de esta seccion).
# =============================================================================
def leer_resultados_csv(ruta: Path) -> dict:
    """Lee results.csv (una fila por epoca) como {columna: [numeros]}."""
    if not ruta.is_file():
        sys.exit(f"ERROR: no existe {ruta}. El entrenamiento llego a terminar al menos una epoca?")
    with open(ruta, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    datos = {}
    for fila in filas:
        for clave, valor in fila.items():
            try:
                datos.setdefault(clave.strip(), []).append(float(valor))
            except (TypeError, ValueError):
                pass
    return datos


def _columna(csv_datos: dict, *candidatas):
    """Devuelve la primera columna que exista (los nombres cambian un poco entre versiones de YOLO)."""
    for nombre in candidatas:
        if nombre in csv_datos:
            return csv_datos[nombre]
    return None


def grafica_perdidas(ctx) -> Path:
    """GRAFICA 1 - Descenso del error por epoca (idea de gradiente descendente). Entrenamiento vs validacion."""
    d = ctx["csv"]
    epocas = d.get("epoch", list(range(len(next(iter(d.values()))))))
    epocas = [int(e) + 1 for e in epocas] if min(epocas) == 0 else [int(e) for e in epocas]
    # Los modelos YOLO usan distintas perdidas: YOLO11 trae dfl_loss y YOLO26 trae l1_loss. Se usan las que existan.
    nombres_perdida = {"box_loss": "Error de ubicacion de la caja", "cls_loss": "Error de clasificacion",
                       "dfl_loss": "Error de bordes (DFL)", "l1_loss": "Error L1 (ajuste fino de caja)"}
    tipos = [(c, t) for c, t in nombres_perdida.items() if f"train/{c}" in d][:3]
    fig, ejes = plt.subplots(1, len(tipos), figsize=(5 * len(tipos), 4.5), squeeze=False)
    ejes = ejes[0]
    for eje, (clave, titulo) in zip(ejes, tipos):
        entren = _columna(d, f"train/{clave}")
        valid = _columna(d, f"val/{clave}")
        if entren:
            eje.plot(epocas[:len(entren)], entren, "o-", color="#1f77b4", label="Entrenamiento")
        if valid:
            eje.plot(epocas[:len(valid)], valid, "s--", color="#d62728", label="Validacion")
        eje.set_title(titulo)
        eje.set_xlabel("Epoca")
        eje.xaxis.set_major_locator(MaxNLocator(integer=True))
        eje.set_ylabel("Error (loss)")
        eje.grid(alpha=0.3)
        eje.legend()
    fig.suptitle("Descenso del error durante el entrenamiento (gradiente descendente)\n"
                 "Si 'Validacion' sube mientras 'Entrenamiento' baja, hay sobreajuste", fontsize=12)
    fig.tight_layout()
    ruta = ctx["salida"] / "1_perdidas_por_epoca.png"
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def grafica_metricas(ctx) -> Path:
    """GRAFICA 2 - Precision, recall y mAP por epoca: cuanto aprende el modelo con cada vuelta."""
    d = ctx["csv"]
    series = [("Precision", _columna(d, "metrics/precision(B)", "metrics/precision")),
              ("Recall", _columna(d, "metrics/recall(B)", "metrics/recall")),
              ("mAP50", _columna(d, "metrics/mAP50(B)", "metrics/mAP50")),
              ("mAP50-95", _columna(d, "metrics/mAP50-95(B)", "metrics/mAP50-95"))]
    series = [(n, v) for n, v in series if v]
    fig, eje = plt.subplots(figsize=(9, 5))
    colores = ["#2ca02c", "#ff7f0e", "#1f77b4", "#9467bd"]
    for (nombre, valores), color in zip(series, colores):
        eje.plot(range(1, len(valores) + 1), valores, "o-", label=nombre, color=color)
    map50 = dict(series).get("mAP50")
    if map50:
        mejor = int(np.argmax(map50))
        eje.axvline(mejor + 1, color="gray", linestyle=":")
        eje.annotate(f"mejor mAP50 = {map50[mejor]:.3f}\n(epoca {mejor + 1})", (mejor + 1, map50[mejor]),
                     textcoords="offset points", xytext=(10, -35), fontsize=9,
                     arrowprops={"arrowstyle": "->", "color": "gray"})
    eje.set_title("Metricas de validacion por epoca (todas las clases)")
    eje.set_xlabel("Epoca")
    eje.xaxis.set_major_locator(MaxNLocator(integer=True))
    eje.set_ylabel("Valor (0 a 1)")
    eje.set_ylim(0, 1.02)
    eje.grid(alpha=0.3)
    eje.legend(loc="lower right")
    fig.tight_layout()
    ruta = ctx["salida"] / "2_metricas_por_epoca.png"
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def grafica_matriz_confusion(ctx) -> Path | None:
    """GRAFICA 3 - Matriz de confusion normalizada: que clase real se predijo como cual."""
    matriz = ctx.get("matriz")
    if matriz is None:
        print("AVISO: no hay matriz de confusion; se omite la grafica 3.")
        return None
    nombres = ctx["nombres"]
    # YOLO guarda filas = prediccion, columnas = clase real. Normalizamos por clase real (cada columna suma 1).
    suma = matriz.sum(axis=0, keepdims=True)
    norm = np.divide(matriz, suma, out=np.zeros_like(matriz, dtype=float), where=suma > 0)
    n = len(nombres)
    fig, eje = plt.subplots(figsize=(10, 8.5))
    imagen = eje.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    eje.set_xticks(range(n))
    eje.set_xticklabels(nombres, rotation=60, ha="right")
    eje.set_yticks(range(n))
    eje.set_yticklabels(nombres)
    eje.set_xlabel("Clase REAL (etiqueta del dataset)")
    eje.set_ylabel("Clase PREDICHA por el modelo")
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.005:
                eje.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                         color="white" if norm[i, j] > 0.5 else "black")
    for clase in CLASES_INTERES:  # resalta las dos clases del proyecto
        if clase in nombres:
            k = nombres.index(clase)
            eje.add_patch(plt.Rectangle((k - 0.5, -0.5), 1, n, fill=False, edgecolor="red", linewidth=1.5))
    eje.set_title("Matriz de confusion normalizada (validacion)\nLa diagonal es lo que acerto; 'fondo' = nada / no detectado")
    fig.colorbar(imagen, ax=eje, fraction=0.046)
    fig.tight_layout()
    ruta = ctx["salida"] / "3_matriz_de_confusion.png"
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


# Lista de graficas que se generan, en orden. Para agregar una: GRAFICAS.append(("nombre", funcion))
GRAFICAS = [
    ("perdidas por epoca", grafica_perdidas),
    ("metricas por epoca", grafica_metricas),
    ("matriz de confusion", grafica_matriz_confusion),
]


def generar_graficas(carpeta_entrenamiento: Path, ruta_yaml: Path, imgsz: int) -> list:
    """Lee los resultados del entrenamiento, evalua el mejor modelo y dibuja todas las graficas."""
    salida = carpeta_entrenamiento / "graficas"
    salida.mkdir(exist_ok=True)
    ctx = {"csv": leer_resultados_csv(carpeta_entrenamiento / "results.csv"), "matriz": None,
           "nombres": NOMBRES_CLASES + ["fondo"], "salida": salida}

    mejor = carpeta_entrenamiento / "weights" / "best.pt"
    try:
        print("\nEvaluando el mejor modelo para la matriz de confusion...")
        metricas = evaluar(mejor, ruta_yaml, imgsz, carpeta_entrenamiento)
        ctx["matriz"] = np.asarray(metricas.confusion_matrix.matrix)
        guardar_resumen(metricas, salida / "resumen_metricas.json")
    except Exception as error:  # una grafica no debe tumbar todo el programa
        print(f"AVISO: no se pudo evaluar el modelo ({error}).")

    generadas = []
    for nombre, funcion in GRAFICAS:
        try:
            ruta = funcion(ctx)
            if ruta:
                generadas.append(ruta)
                print(f"Grafica '{nombre}': {ruta}")
        except Exception as error:
            print(f"AVISO: fallo la grafica '{nombre}': {error}")
    return generadas


def guardar_resumen(metricas, ruta: Path) -> None:
    """Guarda en JSON las metricas REALES de este entrenamiento (precision, recall, mAP por clase)."""
    caja = metricas.box
    nombres = dict(metricas.names)
    por_clase = {}
    for pos, idx in enumerate(caja.ap_class_index):
        por_clase[nombres[int(idx)]] = {"precision": round(float(caja.p[pos]), 4), "recall": round(float(caja.r[pos]), 4),
                                        "mAP50": round(float(caja.ap50[pos]), 4), "mAP50-95": round(float(caja.ap[pos]), 4)}
    resumen = {"global": {"precision": round(float(caja.mp), 4), "recall": round(float(caja.mr), 4),
                          "mAP50": round(float(caja.map50), 4), "mAP50-95": round(float(caja.map), 4)},
               "helmet_y_no_helmet": {c: por_clase.get(c) for c in CLASES_INTERES}, "por_clase": por_clase,
               "nota": "Medido sobre el conjunto de validacion del dataset publico; no es una prueba en obra real."}
    ruta.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    g = resumen["global"]
    print(f"\nMetricas finales (validacion): precision={g['precision']}  recall={g['recall']}  mAP50={g['mAP50']}")
    for clase, m in resumen["helmet_y_no_helmet"].items():
        if m:
            print(f"   {clase}: AP50={m['mAP50']}  precision={m['precision']}  recall={m['recall']}")


# =============================================================================
# 5. PROGRAMA PRINCIPAL
# =============================================================================
def leer_argumentos():
    p = argparse.ArgumentParser(description="Entrena el detector de casco y dibuja las graficas.")
    p.add_argument("--rapido", action="store_true", help="Prueba corta (1 epoca, 5%% de datos). No sirve como modelo final.")
    p.add_argument("--epocas", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--fraccion", type=float, default=None, help="Fraccion del dataset a usar (0 a 1). Util para pruebas.")
    p.add_argument("--solo-graficas", metavar="CARPETA", default=None,
                   help="No entrena: solo dibuja las graficas de una carpeta de entrenamiento existente.")
    p.add_argument("--no-abrir", action="store_true", help="No abrir la carpeta de graficas al terminar.")
    return p.parse_args()


def abrir_carpeta(ruta: Path) -> None:
    if sys.platform == "win32":
        try:
            os.startfile(ruta)  # abre el Explorador de archivos
        except OSError:
            pass


def main() -> None:
    args = leer_argumentos()
    imgsz = args.imgsz or (RAPIDO["imgsz"] if args.rapido else IMGSZ)
    ruta_yaml = preparar_dataset()

    if args.solo_graficas:
        carpeta = Path(args.solo_graficas).resolve()
        if not (carpeta / "weights" / "best.pt").is_file():
            sys.exit(f"ERROR: {carpeta} no parece una carpeta de entrenamiento (falta weights/best.pt).")
    else:
        epocas = args.epocas or (RAPIDO["epocas"] if args.rapido else EPOCAS)
        batch = args.batch or (RAPIDO["batch"] if args.rapido else BATCH)
        fraccion = args.fraccion or (RAPIDO["fraccion"] if args.rapido else 1.0)
        carpeta = entrenar(ruta_yaml, epocas, imgsz, batch, fraccion)
        if args.rapido:
            print("\nModo --rapido: NO se reemplaza modelos/best.pt (este modelo es solo una prueba).")
        else:
            print(f"\nMejor modelo copiado a: {instalar_mejor_modelo(carpeta)}")

    graficas = generar_graficas(carpeta, ruta_yaml, imgsz)
    print(f"\nListo. Carpeta del entrenamiento: {carpeta}")
    if graficas and not args.no_abrir:
        abrir_carpeta(graficas[0].parent)


if __name__ == "__main__":  # esta guarda es obligatoria en Windows
    main()
