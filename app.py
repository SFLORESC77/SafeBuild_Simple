"""
app.py - SafeBuild AI: interfaz grafica (deteccion de casco en vivo + historial de entrenamientos).

USO (con el entorno activado, en la misma carpeta que camara.py):
    python app.py

NO entrena nada: usa los modelos y los resultados que ya generaste con entrenar.py
    modelos/best.pt                           -> modelo actual
    resultados/entrenamiento_*/               -> cada entrenamiento (graficas, metricas)
    assets/logo.png                           -> logo de la universidad (opcional, PNG)

ESTRUCTURA DEL ARCHIVO (para encontrar y cambiar cosas facilmente):
    1. CONFIGURACION            -> universidad, logo, textos en espanol, colores (claro/oscuro), reglas de alerta
    2. ENTRENAMIENTOS           -> lee la carpeta resultados/ (para la pestana Entrenamientos)
    3. DIBUJO SOBRE EL VIDEO    -> cajas redondeadas con textos en espanol
    4. HILO DE DETECCION        -> camara + modelo + alertas (corre aparte para no congelar la ventana)
    5. WIDGETS PROPIOS          -> tarjetas, botones, pestanas y visor con bordes redondeados
    6. VENTANA PRINCIPAL        -> cabecera, pestanas Deteccion / Entrenamientos / Acerca de, modo oscuro
    7. PROGRAMA PRINCIPAL

PARA CONVERTIR A .EXE (mas adelante): ver el final de este archivo.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

_RES = getattr(Image, "Resampling", Image)   # compatible con versiones nuevas y antiguas de Pillow
LANCZOS, BILINEAR = _RES.LANCZOS, _RES.BILINEAR

# =============================================================================
# 1. CONFIGURACION  (edita aqui)
# =============================================================================
FROZEN = getattr(sys, "frozen", False)                                   # True cuando ya es un .exe
BASE = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))                                         # para importar camara.py

import camara  # noqa: E402  (reutiliza detectar() y las constantes de camara.py)

UNIVERSIDAD = "Universidad Autónoma del Perú"
FACULTAD = "Facultad de Ingeniería y Arquitectura"
NOMBRE_APP = "SafeBuild AI"
LEMA = "Detección de casco de seguridad con visión artificial"
INTEGRANTES = ["Samuel Flores cruz · Ingeniería Industrial","Denilson Mallqui Tanta · Arquitectura "]
ASESOR = "Italo Tresierra Zavaleta"

# Textos en espanol para las clases del modelo (el modelo sigue usando helmet / no_helmet por dentro)
ETIQUETAS_ES = {camara.CLASE_CASCO: "Casco", camara.CLASE_SIN_CASCO: "Sin casco"}

RUTA_LOGO = BASE / "assets" / "logo.png"                 # logo normal (PNG)
RUTA_LOGO_OSCURO = BASE / "assets" / "logo_oscuro.png"   # opcional: version para el modo oscuro
RUTA_MODELO_ACTUAL = BASE / "modelos" / "best.pt"
CARPETA_RESULTADOS = BASE / "resultados"
CARPETA_CAPTURAS = BASE / "capturas"
RUTA_PREFERENCIAS = BASE / "preferencias.json"
CARPETA_DATASET_VAL = BASE / "datos" / "construction-ppe" / "images" / "val"

# Reglas de alerta: una "alerta" es una deteccion CONFIRMADA del modelo, no una infraccion de una persona concreta
FRAMES_PARA_ALERTA = 5        # cuadros seguidos sin casco para confirmar
FRAMES_PARA_LIMPIAR = 10      # cuadros seguidos sin deteccion para quitar la alerta
ENFRIAMIENTO_ALERTA_S = 5.0   # segundos minimos entre dos alertas contadas / con sonido
UMBRAL_DIAGNOSTICO = 0.08     # el modelo tambien busca con este umbral bajo para poder explicar "por que no hay cajas"

CONFIANZA_INICIAL = 0.25
LOGO_ADAPTAR_OSCURO = True    # en modo oscuro, aclara solo las partes grises/oscuras del logo
IMGSZ_AUTO = 0                # 0 = usar el tamano con el que se entreno el modelo

# Paletas de colores (cada clave debe tener un valor distinto dentro de su paleta)
PALETAS = {
    "claro": {"fondo": "#f3f4f6", "tarjeta": "#ffffff", "texto": "#1f2933", "suave": "#6b7280", "acento": "#f28c28",
              "oscuro": "#22272e", "verde": "#2ea043", "rojo": "#d93036", "rojo_oscuro": "#8f1d21", "gris": "#9aa0a6",
              "video": "#101418", "borde": "#e2e5ea", "campo": "#f6f7f9"},
    "oscuro": {"fondo": "#14171c", "tarjeta": "#1f242c", "texto": "#e6e9ee", "suave": "#9aa4b2", "acento": "#f5993d",
               "oscuro": "#0b0d10", "verde": "#3fb950", "rojo": "#f0555a", "rojo_oscuro": "#8a2327", "gris": "#4a515c",
               "video": "#0a0c0f", "borde": "#323a46", "campo": "#272d38"},
}
C: dict = dict(PALETAS["claro"])   # paleta activa (se modifica al cambiar de tema)
FUENTE = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
RADIO = 14                          # redondeo de tarjetas y del video


def cargar_preferencias() -> dict:
    try:
        return json.loads(RUTA_PREFERENCIAS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def guardar_preferencias(datos: dict) -> None:
    try:
        RUTA_PREFERENCIAS.write_text(json.dumps(datos, indent=2), encoding="utf-8")
    except OSError:
        pass


def tema_del_sistema() -> str:
    """En Windows lee si el sistema esta en modo oscuro; en otros sistemas usa el claro."""
    if sys.platform == "win32":
        try:
            import winreg
            clave = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
            return "claro" if winreg.QueryValueEx(clave, "AppsUseLightTheme")[0] else "oscuro"
        except Exception:
            pass
    return "claro"

def adaptar_logo_oscuro(logo: Image.Image) -> Image.Image:
    """Aclara los pixeles grises u oscuros y deja intactos los de color (p. ej. el naranja)."""
    arr = np.array(logo.convert("RGBA")).astype(np.int16)
    rgb = arr[..., :3]
    saturacion = rgb.max(axis=2) - rgb.min(axis=2)
    luminosidad = rgb.mean(axis=2)
    mascara = (saturacion < 45) & (luminosidad < 175) & (arr[..., 3] > 0)
    rgb[mascara] = np.clip(290 - rgb[mascara], 0, 255)
    arr[..., :3] = rgb
    return Image.fromarray(arr.astype(np.uint8), "RGBA")

def mezclar(a: str, b: str, t: float) -> str:
    """Mezcla dos colores hex: t=0 -> a, t=1 -> b."""
    ra, rb = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(x * (1 - t) + y * t):02x}" for x, y in zip(ra, rb))


# =============================================================================
# 2. ENTRENAMIENTOS  (lee resultados/; no entrena nada)
# =============================================================================
def leer_csv(ruta: Path) -> dict:
    """results.csv -> {columna: [valores por epoca]}"""
    datos: dict = {}
    try:
        with open(ruta, newline="", encoding="utf-8") as f:
            for fila in csv.DictReader(f):
                for clave, valor in fila.items():
                    try:
                        datos.setdefault(clave.strip(), []).append(float(valor))
                    except (TypeError, ValueError):
                        pass
    except OSError:
        pass
    return datos


def formato_tiempo(segundos: float | None) -> str:
    if not segundos:
        return "—"
    h, resto = divmod(int(segundos), 3600)
    return f"{h} h {resto // 60:02d} min" if h else f"{resto // 60} min {resto % 60:02d} s"


def listar_entrenamientos() -> list:
    """Una entrada por carpeta resultados/entrenamiento_*, de la mas reciente a la mas antigua."""
    lista = []
    if not CARPETA_RESULTADOS.is_dir():
        return lista
    for carpeta in sorted(CARPETA_RESULTADOS.glob("entrenamiento_*"), reverse=True):
        if not carpeta.is_dir():
            continue
        datos = leer_csv(carpeta / "results.csv")
        map50 = datos.get("metrics/mAP50(B)") or datos.get("metrics/mAP50") or []
        tiempos = datos.get("time") or []
        try:
            fecha = datetime.strptime(carpeta.name.replace("entrenamiento_", ""), "%Y%m%d_%H%M%S")
        except ValueError:
            fecha = None
        resumen, config = None, {}
        try:
            resumen = json.loads((carpeta / "graficas" / "resumen_metricas.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        try:
            import yaml
            config = yaml.safe_load((carpeta / "args.yaml").read_text(encoding="utf-8")) or {}
        except Exception:
            pass
        graficas = {k: carpeta / "graficas" / n for k, n in (
            ("perdidas", "1_perdidas_por_epoca.png"), ("metricas", "2_metricas_por_epoca.png"),
            ("matriz", "3_matriz_de_confusion.png"))}
        lista.append({
            "nombre": carpeta.name, "carpeta": carpeta, "fecha": fecha, "epocas": len(map50),
            "map50_por_epoca": map50, "mejor_map50": max(map50) if map50 else None,
            "map50_final": map50[-1] if map50 else None, "tiempo_s": tiempos[-1] if tiempos else None,
            "modelo": carpeta / "weights" / "best.pt", "graficas": graficas, "resumen": resumen, "config": config,
        })
    return lista


def etiqueta_corta(e: dict) -> str:
    fecha = e["fecha"].strftime("%d/%m %H:%M") if e["fecha"] else e["nombre"]
    return f"{fecha} ({e['epocas']} ép.)"


def generar_comparativa(entrenamientos: list, destino: Path, oscuro: bool = False) -> Path | None:
    """Grafica comparativa de todos los entrenamientos (mAP50 por epoca y mejor mAP50)."""
    con_datos = [e for e in entrenamientos if e["map50_por_epoca"]]
    if not con_datos:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fondo, texto, rejilla = (C["tarjeta"], C["texto"], C["borde"]) if oscuro else ("#ffffff", "#1f2933", "#d9dde3")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    fig.patch.set_facecolor(fondo)
    for eje in (a1, a2):
        eje.set_facecolor(fondo)
        eje.tick_params(colors=texto, labelsize=8)
        for lado in eje.spines.values():
            lado.set_color(rejilla)
    for e in con_datos:
        a1.plot(range(1, e["epocas"] + 1), e["map50_por_epoca"], "o-", label=etiqueta_corta(e))
    a1.set_title("mAP50 por época en cada entrenamiento", color=texto)
    a1.set_xlabel("Época", color=texto)
    a1.set_ylabel("mAP50 (validación)", color=texto)
    a1.grid(alpha=0.4, color=rejilla)
    leyenda = a1.legend(fontsize=8, facecolor=fondo, edgecolor=rejilla)
    for t in leyenda.get_texts():
        t.set_color(texto)
    nombres = [etiqueta_corta(e) for e in con_datos]
    valores = [e["mejor_map50"] for e in con_datos]
    barras = a2.barh(range(len(con_datos)), valores, color=C["acento"] if oscuro else "#f28c28")
    a2.set_yticks(range(len(con_datos)))
    a2.set_yticklabels(nombres, fontsize=8, color=texto)
    for barra, e in zip(barras, con_datos):
        a2.text(barra.get_width() + 0.005, barra.get_y() + barra.get_height() / 2,
                f"{e['mejor_map50']:.3f} · {formato_tiempo(e['tiempo_s'])}", va="center", fontsize=8, color=texto)
    a2.set_xlim(0, max(valores) * 1.45 if max(valores) > 0 else 1)
    a2.set_title("Mejor mAP50 y tiempo de entrenamiento", color=texto)
    a2.set_xlabel("Mejor mAP50", color=texto)
    fig.tight_layout()
    destino.parent.mkdir(exist_ok=True)
    fig.savefig(destino, dpi=130, facecolor=fondo)
    plt.close(fig)
    return destino


def listar_modelos() -> list:
    """[(texto para el menu, ruta)] con el modelo actual y el best.pt de cada entrenamiento."""
    modelos = []
    if RUTA_MODELO_ACTUAL.is_file():
        modelos.append(("Modelo actual (modelos/best.pt)", RUTA_MODELO_ACTUAL))
    for e in listar_entrenamientos():
        if e["modelo"].is_file():
            extra = f" · mAP50 {e['mejor_map50']:.3f}" if e["mejor_map50"] is not None else ""
            modelos.append((f"{etiqueta_corta(e)}{extra}", e["modelo"]))
    return modelos


# =============================================================================
# 3. DIBUJO SOBRE EL VIDEO  (cajas redondeadas, textos en espanol; solo letras sin tilde)
# =============================================================================
def caja_redondeada(img, p1, p2, color, grosor=2, radio=12, relleno=False) -> None:
    x1, y1 = p1
    x2, y2 = p2
    r = max(0, min(radio, (x2 - x1) // 2, (y2 - y1) // 2))
    if r <= 1:
        cv2.rectangle(img, p1, p2, color, -1 if relleno else grosor, cv2.LINE_AA)
        return
    if relleno:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        grosor_arco = -1
    else:
        for a, b in (((x1 + r, y1), (x2 - r, y1)), ((x1 + r, y2), (x2 - r, y2)),
                     ((x1, y1 + r), (x1, y2 - r)), ((x2, y1 + r), (x2, y2 - r))):
            cv2.line(img, a, b, color, grosor, cv2.LINE_AA)
        grosor_arco = grosor
    for cx, cy, ang in ((x1 + r, y1 + r, 180), (x2 - r, y1 + r, 270), (x2 - r, y2 - r, 0), (x1 + r, y2 - r, 90)):
        cv2.ellipse(img, (cx, cy), (r, r), ang, 0, 90, color, grosor_arco, cv2.LINE_AA)


def dibujar_detecciones_es(fotograma, detecciones) -> None:
    """Dibuja cajas redondeadas: verde = Casco, rojo = Sin casco, con el porcentaje de confianza."""
    escala = max(0.5, min(1.0, fotograma.shape[1] / 900))
    for det in detecciones:
        x1, y1, x2, y2 = det["caja"]
        color = camara.color_de(det["clase"])
        caja_redondeada(fotograma, (x1, y1), (x2, y2), color, grosor=max(2, int(3 * escala)), radio=int(16 * escala))
        texto = f"{ETIQUETAS_ES.get(det['clase'], det['clase'])} {det['confianza'] * 100:.0f}%"
        (ancho, alto), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * escala + 0.1, 2)
        alto_et = alto + base + 8
        arriba = y1 - alto_et - 2 if y1 - alto_et - 2 > 0 else y1 + 2
        caja_redondeada(fotograma, (x1, arriba), (x1 + ancho + 16, arriba + alto_et), color, radio=alto_et // 2, relleno=True)
        cv2.putText(fotograma, texto, (x1 + 8, arriba + alto + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * escala + 0.1,
                    (255, 255, 255), 2, cv2.LINE_AA)


# =============================================================================
# 4. HILO DE DETECCION  (camara + modelo + alertas; no toca la ventana directamente)
# =============================================================================
@dataclass
class Parametros:
    """Valores que la ventana puede cambiar mientras el hilo esta corriendo."""
    fuente: object = 0          # numero de camara, o ruta de un video o imagen
    modelo: Path = RUTA_MODELO_ACTUAL
    confianza: float = CONFIANZA_INICIAL
    imgsz: int = IMGSZ_AUTO
    sonido: bool = True
    evidencia: bool = True


class FuenteImagen:
    """Hace que una imagen fija se comporte como una camara (para probar el modelo con fotos del dataset)."""

    def __init__(self, ruta: Path):
        data = np.fromfile(str(ruta), dtype=np.uint8)
        self.imagen = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

    def isOpened(self) -> bool:
        return self.imagen is not None

    def read(self):
        return True, self.imagen.copy()

    def get(self, _prop) -> float:
        return 0.0

    def release(self) -> None:
        pass


EXT_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class HiloDeteccion(threading.Thread):
    def __init__(self, params: Parametros, salida: queue.Queue):
        super().__init__(daemon=True)
        self.p = params
        self.salida = salida
        self.detener = threading.Event()

    # -- comunicacion con la ventana (cola; la ventana solo conserva el mensaje mas reciente)
    def _enviar(self, mensaje: dict) -> None:
        try:
            self.salida.put_nowait(mensaje)
        except queue.Full:
            try:
                self.salida.get_nowait()
            except queue.Empty:
                pass
            try:
                self.salida.put_nowait(mensaje)
            except queue.Full:
                pass

    def _cargar_modelo(self):
        ruta = Path(self.p.modelo)
        if not ruta.is_file():
            raise RuntimeError(f"No se encontró el modelo:\n{ruta}\n\nEntrena con: python entrenar.py")
        from ultralytics import YOLO
        modelo = YOLO(str(ruta))
        por_nombre = {nombre: idx for idx, nombre in modelo.names.items()}
        faltan = [c for c in (camara.CLASE_CASCO, camara.CLASE_SIN_CASCO) if c not in por_nombre]
        if faltan:
            raise RuntimeError(f"El modelo no tiene las clases {faltan}.\nUsa un modelo entrenado con Construction-PPE.")
        return modelo, [por_nombre[camara.CLASE_CASCO], por_nombre[camara.CLASE_SIN_CASCO]]

    def _tamano_modelo(self, modelo) -> int:
        """Tamano de imagen: el elegido, o (automatico) el que se uso al entrenar este modelo."""
        if int(self.p.imgsz) > 0:
            return int(self.p.imgsz)
        try:
            entrenado = int((getattr(modelo, "overrides", {}) or {}).get("imgsz", 0))
        except (TypeError, ValueError):
            entrenado = 0
        return entrenado if entrenado >= 32 else 416

    def _abrir_fuente(self):
        """Devuelve (captura, es_archivo, fps_de_reproduccion)."""
        fuente = self.p.fuente
        if isinstance(fuente, int):
            intentos = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
            for backend in intentos:
                cap = cv2.VideoCapture(fuente, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camara.ANCHO)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camara.ALTO)
                    return cap, False, 0.0
                cap.release()
            raise RuntimeError(f"No se pudo abrir la cámara {fuente}.\n\nCierra Teams/Zoom u otra app que la use, "
                               "o prueba otro número de cámara.")
        ruta = Path(fuente)
        if not ruta.is_file():
            raise RuntimeError(f"No existe el archivo:\n{ruta}")
        if ruta.suffix.lower() in EXT_IMAGEN:
            img = FuenteImagen(ruta)
            if not img.isOpened():
                raise RuntimeError(f"No se pudo leer la imagen:\n{ruta}")
            return img, True, 6.0          # imagen fija: se vuelve a analizar 6 veces por segundo (asi los cambios de confianza se ven)
        cap = cv2.VideoCapture(str(ruta))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV no pudo abrir el video:\n{ruta}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return cap, True, (fps if fps and fps > 1 else 30.0)

    def _sonar(self) -> None:
        if sys.platform != "win32":
            return

        def pitido():
            try:
                import winsound
                winsound.Beep(1200, 250)
                winsound.Beep(900, 250)
            except Exception:
                pass
        threading.Thread(target=pitido, daemon=True).start()

    def _guardar_evidencia(self, fotograma) -> None:
        try:
            CARPETA_CAPTURAS.mkdir(exist_ok=True)
            ruta = CARPETA_CAPTURAS / f"alerta_{datetime.now():%Y%m%d_%H%M%S}.png"
            cv2.imencode(".png", fotograma)[1].tofile(str(ruta))
        except Exception:
            pass

    def run(self) -> None:
        try:
            self._enviar({"estado": "Cargando modelo…"})
            modelo, ids = self._cargar_modelo()
            try:
                import torch
                dispositivo = "GPU" if torch.cuda.is_available() else "CPU"
            except Exception:
                dispositivo = "CPU"
            cap, es_archivo, fps_archivo = self._abrir_fuente()
        except Exception as error:
            self._enviar({"error": str(error), "fin": True})
            return

        tamano = self._tamano_modelo(modelo)
        self._enviar({"estado": "En ejecución", "dispositivo": dispositivo, "imgsz": tamano, "auto": int(self.p.imgsz) <= 0})
        inicio = time.perf_counter()
        n_alertas, seguidos_con, seguidos_sin, alerta_activa = 0, 0, 0, False
        ultima_alerta = -1e9
        fps, fallos = 0.0, 0
        try:
            while not self.detener.is_set():
                t0 = time.perf_counter()
                ok, fotograma = cap.read()
                if not ok:
                    if es_archivo:
                        break
                    fallos += 1
                    if fallos >= 30:
                        self._enviar({"error": "La cámara dejó de enviar imagen. Revisa que siga conectada."})
                        break
                    time.sleep(0.03)
                    continue
                fallos = 0

                umbral = float(self.p.confianza)
                tamano = self._tamano_modelo(modelo)
                # se busca con un umbral bajo y luego se filtra: asi se puede avisar "habia algo, pero con poca confianza"
                todas, ms = camara.detectar(modelo, fotograma, ids, tamano, min(umbral, UMBRAL_DIAGNOSTICO))
                detecciones = [d for d in todas if d["confianza"] >= umbral]
                debiles = [d for d in todas if d["confianza"] < umbral]
                mejor_debil = max(debiles, key=lambda d: d["confianza"]) if debiles else None
                n_casco = sum(d["clase"] == camara.CLASE_CASCO for d in detecciones)
                n_sin = sum(d["clase"] == camara.CLASE_SIN_CASCO for d in detecciones)
                dibujar_detecciones_es(fotograma, detecciones)

                # --- confirmacion de alerta (varios cuadros seguidos, para no reaccionar a una deteccion aislada)
                if n_sin > 0:
                    seguidos_con, seguidos_sin = seguidos_con + 1, 0
                else:
                    seguidos_sin, seguidos_con = seguidos_sin + 1, 0
                ahora = time.perf_counter()
                if not alerta_activa and seguidos_con >= FRAMES_PARA_ALERTA:
                    alerta_activa = True
                    if ahora - ultima_alerta >= ENFRIAMIENTO_ALERTA_S:
                        ultima_alerta = ahora
                        n_alertas += 1
                        if self.p.sonido:
                            self._sonar()
                        if self.p.evidencia:
                            self._guardar_evidencia(fotograma)
                elif alerta_activa and seguidos_sin >= FRAMES_PARA_LIMPIAR:
                    alerta_activa = False

                instante = 1.0 / max(time.perf_counter() - t0, 1e-6)
                fps = instante if fps == 0 else 0.9 * fps + 0.1 * instante
                self._enviar({"fotograma": fotograma, "casco": n_casco, "sin_casco": n_sin, "fps": fps, "ms": ms,
                              "alerta": alerta_activa, "n_alertas": n_alertas, "transcurrido": ahora - inicio,
                              "imgsz": tamano, "umbral": umbral,
                              "debil": (ETIQUETAS_ES.get(mejor_debil["clase"], mejor_debil["clase"]), mejor_debil["confianza"])
                              if mejor_debil else None})

                if es_archivo:  # reproduce el video a su velocidad normal
                    espera = 1.0 / fps_archivo - (time.perf_counter() - t0)
                    if espera > 0:
                        time.sleep(espera)
        except Exception as error:  # cualquier fallo inesperado se muestra, no cierra la app
            self._enviar({"error": f"Error durante la detección: {error}"})
        finally:
            cap.release()
            self._enviar({"fin": True})


# =============================================================================
# 5. WIDGETS PROPIOS  (bordes redondeados; todos leen los colores de C, asi funcionan en modo claro y oscuro)
# =============================================================================
def poligono_redondeado(canvas: tk.Canvas, x1, y1, x2, y2, r, **kw):
    r = max(0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
           x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, splinesteps=14, **kw)


class Tarjeta(tk.Canvas):
    """Panel con esquinas redondeadas. Los widgets se agregan en `tarjeta.interior`."""
    PAD = 8

    def __init__(self, master, titulo: str | None = None, radio: int = RADIO):
        super().__init__(master, highlightthickness=0, bd=0, bg=master.cget("bg"))
        self.radio = radio
        self.interior = tk.Frame(self, bg=C["tarjeta"])
        self._ventana = self.create_window(self.PAD, self.PAD, window=self.interior, anchor="nw")
        self._forma = None
        if titulo:
            tk.Label(self.interior, text=titulo, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 9, "bold")).pack(anchor="w", padx=8, pady=(6, 2))
        self.bind("<Configure>", self._ajustar)
        self.interior.bind("<Configure>", self._pedir_tamano)

    def _ajustar(self, e) -> None:
        self.itemconfigure(self._ventana, width=max(1, e.width - 2 * self.PAD), height=max(1, e.height - 2 * self.PAD))
        self._dibujar(e.width, e.height)

    def _dibujar(self, w: int, h: int) -> None:
        if self._forma:
            self.delete(self._forma)
        self._forma = poligono_redondeado(self, 1, 1, w - 1, h - 1, self.radio, fill=C["tarjeta"], outline=C["borde"])
        self.tag_lower(self._forma)

    def _pedir_tamano(self, _e) -> None:
        self.configure(height=self.interior.winfo_reqheight() + 2 * self.PAD, width=self.interior.winfo_reqwidth() + 2 * self.PAD)

    def repintar(self) -> None:
        self.interior.configure(bg=C["tarjeta"])
        if self.winfo_width() > 1:
            self._dibujar(self.winfo_width(), self.winfo_height())


class Boton(tk.Canvas):
    """Boton redondeado. tipo: primario | peligro | secundario | pestana."""

    def __init__(self, master, texto: str, comando, tipo: str = "secundario", alto: int = 40, radio: int = 11,
                 negrita: bool = False, ancho_min: int = 60):
        self._fuente = tkfont.Font(family=FUENTE, size=10, weight="bold" if (negrita or tipo in ("primario", "peligro")) else "normal")
        super().__init__(master, height=alto, width=max(ancho_min, self._fuente.measure(texto) + 36),
                         highlightthickness=0, bd=0, bg=master.cget("bg"), cursor="hand2")
        self.texto, self.comando, self.tipo, self.radio = texto, comando, tipo, radio
        self.habilitado, self.sobre, self.activo = True, False, False
        self.bind("<Configure>", lambda _e: self.repintar())
        self.bind("<Enter>", lambda _e: self._hover(True))
        self.bind("<Leave>", lambda _e: self._hover(False))
        self.bind("<ButtonRelease-1>", self._soltar)

    def _hover(self, valor: bool) -> None:
        self.sobre = valor
        self.repintar()

    def _soltar(self, e) -> None:
        if self.habilitado and 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self.comando()

    def habilitar(self, valor: bool) -> None:
        self.habilitado = valor
        self.configure(cursor="hand2" if valor else "arrow")
        self.repintar()

    def poner_texto(self, texto: str) -> None:
        self.texto = texto
        self.configure(width=max(60, self._fuente.measure(texto) + 36))
        self.repintar()

    def seleccionar(self, valor: bool) -> None:       # solo para pestanas
        self.activo = valor
        self.repintar()

    def _colores(self) -> tuple:
        t, hab = self.tipo, self.habilitado
        if t in ("primario", "peligro"):
            base = C["acento"] if t == "primario" else C["rojo"]
            if not hab:
                return mezclar(base, C["fondo"], 0.6), "#ffffff", None
            return (mezclar(base, "#000000", 0.12) if self.sobre else base), "#ffffff", None
        if t == "pestana":
            if self.activo:
                return C["acento"], "#ffffff", None
            return (C["borde"] if self.sobre else C["fondo"]), C["suave"], None
        # secundario
        if not hab:
            return C["campo"], C["suave"], C["borde"]
        return (C["borde"] if self.sobre else C["campo"]), C["texto"], C["borde"]

    def repintar(self) -> None:
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4:
            return
        relleno, color_texto, contorno = self._colores()
        poligono_redondeado(self, 1, 1, w - 1, h - 1, self.radio, fill=relleno, outline=contorno or relleno)
        self.create_text(w / 2, h / 2, text=self.texto, fill=color_texto, font=self._fuente)


class Banner(tk.Canvas):
    """Franja de estado grande con esquinas redondeadas (verde / roja / gris)."""

    def __init__(self, master, alto: int = 46):
        super().__init__(master, height=alto, highlightthickness=0, bd=0, bg=master.cget("bg"))
        self.texto, self.clave = "SISTEMA DETENIDO", "gris"
        self._fuente = (FUENTE, 14, "bold")
        self.bind("<Configure>", lambda _e: self.repintar())

    def poner(self, texto: str, clave: str) -> None:
        self.texto, self.clave = texto, clave
        self.repintar()

    def repintar(self) -> None:
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4:
            return
        poligono_redondeado(self, 1, 1, w - 1, h - 1, 12, fill=C[self.clave], outline=C[self.clave])
        self.create_text(w / 2, h / 2, text=self.texto, fill="#ffffff", font=self._fuente)


class Deslizador(tk.Canvas):
    """Control deslizante redondeado (reemplaza al ttk.Scale)."""

    def __init__(self, master, desde: float, hasta: float, valor: float, comando=None):
        super().__init__(master, height=26, highlightthickness=0, bd=0, bg=master.cget("bg"), cursor="hand2")
        self.desde, self.hasta, self.valor, self.comando = desde, hasta, valor, comando
        self.bind("<Configure>", lambda _e: self.repintar())
        self.bind("<Button-1>", self._mover)
        self.bind("<B1-Motion>", self._mover)

    def _mover(self, e) -> None:
        w = max(1, self.winfo_width() - 20)
        t = min(1.0, max(0.0, (e.x - 10) / w))
        self.poner(round(self.desde + t * (self.hasta - self.desde), 2))

    def poner(self, valor: float) -> None:
        self.valor = valor
        self.repintar()
        if self.comando:
            self.comando(valor)

    def repintar(self) -> None:
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 30:
            return
        t = (self.valor - self.desde) / (self.hasta - self.desde)
        x = 10 + t * (w - 20)
        self.create_line(10, h / 2, w - 10, h / 2, fill=C["borde"], width=6, capstyle="round")
        self.create_line(10, h / 2, x, h / 2, fill=C["acento"], width=6, capstyle="round")
        self.create_oval(x - 9, h / 2 - 9, x + 9, h / 2 + 9, fill="#ffffff", outline=C["acento"], width=2)


class Interruptor(tk.Frame):
    """Interruptor (on/off) con texto."""

    def __init__(self, master, texto: str, variable: tk.BooleanVar, comando=None):
        super().__init__(master, bg=master.cget("bg"))
        self.variable, self.comando = variable, comando
        self.lienzo = tk.Canvas(self, width=40, height=22, highlightthickness=0, bd=0, bg=master.cget("bg"), cursor="hand2")
        self.lienzo.pack(side="left")
        self.etiqueta = tk.Label(self, text=texto, bg=master.cget("bg"), fg=C["texto"], font=(FUENTE, 10), cursor="hand2")
        self.etiqueta.pack(side="left", padx=(8, 0))
        for w in (self.lienzo, self.etiqueta):
            w.bind("<Button-1>", self._alternar)
        self.repintar()

    def _alternar(self, _e=None) -> None:
        self.variable.set(not self.variable.get())
        self.repintar()
        if self.comando:
            self.comando()

    def repintar(self) -> None:
        c = self.lienzo
        c.delete("all")
        on = self.variable.get()
        poligono_redondeado(c, 1, 1, 39, 21, 10, fill=C["acento"] if on else C["gris"], outline="")
        x = 29 if on else 11
        c.create_oval(x - 8, 3, x + 8, 19, fill="#ffffff", outline="")


class Pestanas(tk.Frame):
    """Pestanas en forma de botones redondeados (reemplaza al ttk.Notebook)."""

    def __init__(self, master, compacta: bool = False):
        super().__init__(master, bg=master.cget("bg"))
        self.compacta = compacta
        self.barra = tk.Frame(self, bg=master.cget("bg"))
        self.barra.grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.contenido = tk.Frame(self, bg=master.cget("bg"))
        self.contenido.grid(row=1, column=0, sticky="nsew")
        self.contenido.rowconfigure(0, weight=1)
        self.contenido.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.paginas: list = []
        self.botones: list = []
        self.actual = -1

    def agregar(self, pagina: tk.Widget, texto: str) -> None:
        i = len(self.paginas)
        boton = Boton(self.barra, texto, lambda i=i: self.seleccionar(i), tipo="pestana",
                      alto=34 if self.compacta else 40, radio=15 if self.compacta else 17, negrita=True)
        boton.pack(side="left", padx=(0, 6))
        self.paginas.append(pagina)
        self.botones.append(boton)
        pagina.grid(row=0, column=0, sticky="nsew")
        pagina.grid_remove()
        if self.actual < 0:
            self.seleccionar(0)

    def seleccionar(self, destino) -> None:
        i = destino if isinstance(destino, int) else self.paginas.index(destino)
        if i == self.actual:
            return
        if self.actual >= 0:
            self.paginas[self.actual].grid_remove()
            self.botones[self.actual].seleccionar(False)
        self.paginas[i].grid()
        self.botones[i].seleccionar(True)
        self.actual = i


class VisorImagen(tk.Frame):
    """Muestra una imagen ajustada al espacio disponible, con esquinas redondeadas."""

    def __init__(self, master, clave_marco: str = "fondo", clave_visor: str = "tarjeta", texto: str = "", rapido: bool = False, radio: int = RADIO):
        super().__init__(master, bg=C[clave_marco])
        self.clave_marco, self.clave_visor, self.radio = clave_marco, clave_visor, radio
        self.texto = texto
        self.llenar = False   # True = la imagen cubre todo el marco (recorta lo que sobra)
        self._etiqueta = tk.Label(self, bg=C[clave_visor], fg=C["suave"], font=(FUENTE, 11), justify="center", bd=0, compound="center")
        self._etiqueta.place(x=0, y=0, relwidth=1, relheight=1)   # place: la imagen no cambia el tamano del marco
        self._pil: Image.Image | None = None
        self._tk = None
        self._filtro = BILINEAR if rapido else LANCZOS
        self.bind("<Configure>", lambda _e: self._dibujar())

    def mostrar(self, imagen: Image.Image | None, texto: str = "") -> None:
        self._pil = imagen
        if imagen is None:
            self.texto = texto or self.texto
        self._dibujar()

    def repintar(self) -> None:
        self.configure(bg=C[self.clave_marco])
        self._etiqueta.configure(bg=C[self.clave_visor], fg=C["suave"])
        self._dibujar()

    def _dibujar(self) -> None:
        w, h = self.winfo_width(), self.winfo_height()
        if w < 20 or h < 20:
            return
        base = Image.new("RGB", (w, h), C[self.clave_marco])
        dibujo = ImageDraw.Draw(base)
        try:
            dibujo.rounded_rectangle((0, 0, w - 1, h - 1), radius=self.radio, fill=C[self.clave_visor])
        except AttributeError:   # Pillow muy antiguo: sin esquinas redondeadas
            dibujo.rectangle((0, 0, w - 1, h - 1), fill=C[self.clave_visor])
        if self._pil is not None:
            if self.llenar:   # cubre todo el marco y recorta el sobrante (centrado)
                escala = max(w / self._pil.width, h / self._pil.height)
                nuevo = self._pil.resize((max(w, math.ceil(self._pil.width * escala)), max(h, math.ceil(self._pil.height * escala))), self._filtro)
                izq, arriba = (nuevo.width - w) // 2, (nuevo.height - h) // 2
                nuevo = nuevo.crop((izq, arriba, izq + w, arriba + h))
            else:             # se ve completa, con franjas oscuras a los lados
                escala = min(w / self._pil.width, h / self._pil.height)
                nuevo = self._pil.resize((max(1, int(self._pil.width * escala)), max(1, int(self._pil.height * escala))), self._filtro)
            mascara = Image.new("L", nuevo.size, 0)
            try:
                ImageDraw.Draw(mascara).rounded_rectangle((0, 0, nuevo.width - 1, nuevo.height - 1), radius=self.radio, fill=255)
            except AttributeError:
                mascara = Image.new("L", nuevo.size, 255)
            base.paste(nuevo, ((w - nuevo.width) // 2, (h - nuevo.height) // 2), mascara)
            self._etiqueta.configure(text="")
        else:
            self._etiqueta.configure(text=self.texto)
        self._tk = ImageTk.PhotoImage(base)
        self._etiqueta.configure(image=self._tk)


def abrir_carpeta(ruta: Path) -> None:
    if sys.platform == "win32":
        os.startfile(ruta)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        os.system(f'open "{ruta}"')
    else:
        os.system(f'xdg-open "{ruta}" >/dev/null 2>&1 &')


# =============================================================================
# 6. VENTANA PRINCIPAL
# =============================================================================
OPCIONES_COLOR = ("bg", "fg", "highlightbackground", "highlightcolor", "activebackground", "activeforeground", "insertbackground")


class App(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        preferencias = cargar_preferencias()
        self.tema = args.tema or preferencias.get("tema") or tema_del_sistema()
        if self.tema not in PALETAS:
            self.tema = "claro"
        C.clear()
        C.update(PALETAS[self.tema])

        self.title(f"{NOMBRE_APP} · {UNIVERSIDAD}")
        ancho = min(1280, self.winfo_screenwidth() - 40)
        alto = min(790, self.winfo_screenheight() - 90)
        self.geometry(f"{ancho}x{alto}+10+10")
        self.minsize(min(1000, ancho), min(600, alto))
        self.configure(bg=C["fondo"])
        self._estilos()

        self.cola: queue.Queue = queue.Queue(maxsize=2)
        self.hilo: HiloDeteccion | None = None
        self.params = Parametros()
        self.ruta_fuente: Path | None = None
        self.entrenamientos: list = []
        self._parpadeo = False
        self._alerta = False
        self._ultimo_fotograma = None
        self._modelos: list = []
        self._comparativa_visible = False

        self._cabecera()
        self._barra_estado()          # se crea antes que las pestanas para que nunca quede tapada
        self.pestanas = Pestanas(self)
        self.pestanas.pack(fill="both", expand=True, padx=14, pady=(10, 6))
        self._pestana_deteccion()
        self._pestana_entrenamientos()
        self._pestana_acerca()

        self.bind("<F11>", lambda _e: self.attributes("-fullscreen", not self.attributes("-fullscreen")))
        self.bind("<Escape>", lambda _e: self.attributes("-fullscreen", False))
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

        self.refrescar_modelos()
        self.refrescar_entrenamientos()
        self._barra_titulo()
        self.after(30, self._sondear_cola)
        self.after(450, self._parpadear)
        self._modo_automatico()

    # ---------------------------------------------------------- estilos / tema
    def _estilos(self) -> None:
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", font=(FUENTE, 10), background=C["tarjeta"], foreground=C["texto"])
        s.configure("TCombobox", fieldbackground=C["campo"], background=C["campo"], foreground=C["texto"], arrowcolor=C["suave"],
                    bordercolor=C["borde"], lightcolor=C["campo"], darkcolor=C["campo"], arrowsize=14, padding=6)
        s.map("TCombobox", fieldbackground=[("readonly", C["campo"]), ("disabled", C["campo"])],
              foreground=[("readonly", C["texto"]), ("disabled", C["suave"])],
              background=[("active", C["borde"]), ("readonly", C["campo"])],
              selectbackground=[("readonly", C["campo"])], selectforeground=[("readonly", C["texto"])])
        self.option_add("*TCombobox*Listbox.background", C["campo"])
        self.option_add("*TCombobox*Listbox.foreground", C["texto"])
        self.option_add("*TCombobox*Listbox.selectBackground", C["acento"])
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        s.configure("Treeview", rowheight=30, font=(FUENTE, 10), background=C["tarjeta"], fieldbackground=C["tarjeta"],
                    foreground=C["texto"], borderwidth=0, relief="flat", bordercolor=C["tarjeta"],
                    lightcolor=C["tarjeta"], darkcolor=C["tarjeta"])
        s.configure("Treeview.Heading", font=(FUENTE, 10, "bold"), background=C["campo"], foreground=C["suave"],
                    relief="flat", borderwidth=0, padding=6)
        s.map("Treeview", background=[("selected", mezclar(C["acento"], C["tarjeta"], 0.7))], foreground=[("selected", C["texto"])])
        s.map("Treeview.Heading", background=[("active", C["borde"])])
        s.configure("Vertical.TScrollbar", background=C["borde"], troughcolor=C["tarjeta"], bordercolor=C["tarjeta"],
                    arrowcolor=C["suave"], relief="flat")

    def alternar_tema(self) -> None:
        self.aplicar_tema("oscuro" if self.tema == "claro" else "claro")

    def aplicar_tema(self, nuevo: str) -> None:
        """Cambia de claro a oscuro (y al reves) recoloreando todos los widgets ya creados."""
        mapa = {PALETAS[self.tema][k].lower(): PALETAS[nuevo][k] for k in PALETAS[nuevo]}
        self.tema = nuevo
        C.clear()
        C.update(PALETAS[nuevo])
        self.configure(bg=C["fondo"])
        self._estilos()
        self._recolorear(self, mapa)
        self.boton_tema.poner_texto("Modo claro" if nuevo == "oscuro" else "Modo oscuro")
        self._cargar_logo()
        self._barra_titulo()
        self._colores_listas_combobox()
        if self._comparativa_visible:
            self.comparar(silencioso=True)
        self._poner_banner(self.banner.texto, self.banner.clave)
        guardar_preferencias({"tema": nuevo})

    def _recolorear(self, widget: tk.Misc, mapa: dict) -> None:
        for hijo in widget.winfo_children():
            if isinstance(hijo, (tk.Frame, tk.Canvas, tk.Label)):
                for opcion in OPCIONES_COLOR:
                    try:
                        actual = str(hijo.cget(opcion)).lower()
                    except tk.TclError:
                        continue
                    if actual in mapa:
                        try:
                            hijo.configure(**{opcion: mapa[actual]})
                        except tk.TclError:
                            pass
            if hasattr(hijo, "repintar"):
                hijo.repintar()
            self._recolorear(hijo, mapa)

    def _colores_listas_combobox(self) -> None:
        for combo in (self.cb_fuente, self.cb_modelo, self.cb_imgsz):
            try:
                emergente = self.tk.call("ttk::combobox::PopdownWindow", str(combo))
                self.nametowidget(f"{emergente}.f.l").configure(background=C["campo"], foreground=C["texto"],
                                                                selectbackground=C["acento"], selectforeground="#ffffff")
            except Exception:
                pass

    def _barra_titulo(self) -> None:
        """Windows 10/11: barra de titulo oscura cuando el tema es oscuro."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            self.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            valor = ctypes.c_int(1 if self.tema == "oscuro" else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(valor), ctypes.sizeof(valor))
        except Exception:
            pass

    # ---------------------------------------------------------------- cabecera
    def _cargar_logo(self) -> None:
        """Logo con fondo transparente y marco fino redondeado."""
        for hijo in self.marco_logo.winfo_children():
            hijo.destroy()
        self.marco_logo.configure(bg=C["tarjeta"])
        self._logo_tk = None
        ruta = RUTA_LOGO_OSCURO if (self.tema == "oscuro" and RUTA_LOGO_OSCURO.is_file()) else RUTA_LOGO
        try:
            if ruta.is_file():
                logo = Image.open(ruta).convert("RGBA")
                if self.tema == "oscuro" and LOGO_ADAPTAR_OSCURO and ruta == RUTA_LOGO:
                    logo = adaptar_logo_oscuro(logo)
                alto = 54
                logo = logo.resize((max(1, int(logo.width * alto / logo.height)), alto), LANCZOS)
                margen, esc = 10, 3
                ancho_t, alto_t = logo.width + 2 * margen, logo.height + 2 * margen
                lienzo = Image.new("RGBA", (ancho_t * esc, alto_t * esc), C["tarjeta"])
                try:
                    ImageDraw.Draw(lienzo).rounded_rectangle((1, 1, ancho_t * esc - 2, alto_t * esc - 2), radius=14 * esc,
                                                             outline=mezclar(C["borde"], C["suave"], 0.4), width=esc)
                except AttributeError:
                    pass
                lienzo = lienzo.resize((ancho_t, alto_t), LANCZOS)
                lienzo.alpha_composite(logo, (margen, margen))
                self._logo_tk = ImageTk.PhotoImage(lienzo.convert("RGB"))
        except Exception:
            self._logo_tk = None
        if self._logo_tk:
            tk.Label(self.marco_logo, image=self._logo_tk, bg=C["tarjeta"], bd=0).pack()
        else:
            tk.Label(self.marco_logo, text="LOGO\nuniversidad", bg=C["tarjeta"], fg=C["acento"],
                     font=(FUENTE, 10, "bold"), justify="left").pack()

    def _cabecera(self) -> None:
        cab = tk.Frame(self, bg=C["tarjeta"])
        cab.pack(fill="x")
        interior = tk.Frame(cab, bg=C["tarjeta"])
        interior.pack(fill="x", padx=18, pady=12)

        self.marco_logo = tk.Frame(interior, bg=C["tarjeta"])
        self.marco_logo.pack(side="left", padx=(0, 18))
        self._cargar_logo()

        textos = tk.Frame(interior, bg=C["tarjeta"])
        textos.pack(side="left")
        tk.Label(textos, text=UNIVERSIDAD, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 15, "bold")).pack(anchor="w")
        tk.Label(textos, text=FACULTAD, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 10)).pack(anchor="w")

        marca = tk.Frame(interior, bg=C["tarjeta"])
        marca.pack(side="right")
        tk.Label(marca, text=NOMBRE_APP, bg=C["tarjeta"], fg=C["acento"], font=(FUENTE, 22, "bold")).pack(anchor="e")
        tk.Label(marca, text=LEMA, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 9)).pack(anchor="e")
        self.boton_tema = Boton(interior, "Modo claro" if self.tema == "oscuro" else "Modo oscuro", self.alternar_tema,
                                alto=36, radio=18, ancho_min=130)
        self.boton_tema.pack(side="right", padx=(0, 24))
        tk.Frame(self, bg=C["acento"], height=3).pack(fill="x")

    def _barra_estado(self) -> None:
        barra = tk.Frame(self, bg=C["oscuro"])
        barra.pack(fill="x", side="bottom")
        self.var_estado = tk.StringVar(value="Listo")
        self.var_dispositivo = tk.StringVar(value="")
        tk.Label(barra, textvariable=self.var_estado, bg=C["oscuro"], fg="#e6e9ee", font=(FUENTE, 9), anchor="w").pack(side="left", padx=14, pady=5)
        tk.Label(barra, textvariable=self.var_dispositivo, bg=C["oscuro"], fg="#c9d1d9", font=(FUENTE, 9)).pack(side="right", padx=14)
        tk.Label(barra, text="Herramienta de apoyo: muestra detecciones del modelo, no identifica personas · F11 pantalla completa",
                 bg=C["oscuro"], fg="#9aa4b2", font=(FUENTE, 9)).pack(side="right", padx=12)

    # ----------------------------------------------------- pestana: deteccion
    def _pagina(self) -> tk.Frame:
        return tk.Frame(self.pestanas.contenido, bg=C["fondo"])

    def _etiqueta(self, padre, texto: str, **kw) -> tk.Label:
        opciones = dict(text=texto, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 9))
        opciones.update(kw)
        return tk.Label(padre, **opciones)

    def _pestana_deteccion(self) -> None:
        pagina = self._pagina()
        self.pestanas.agregar(pagina, "Detección en vivo")
        pagina.columnconfigure(0, weight=1)
        pagina.rowconfigure(0, weight=1)

        # ---- columna izquierda: banner + video + diagnostico + controles
        izq = tk.Frame(pagina, bg=C["fondo"])
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        izq.rowconfigure(1, weight=1)
        izq.columnconfigure(0, weight=1)
        self.banner = Banner(izq)
        self.banner.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.visor = VisorImagen(izq, "fondo", "video", "Pulsa «Iniciar detección» para abrir la cámara", rapido=True)
        self.visor.grid(row=1, column=0, sticky="nsew")
        self.v_diag = tk.StringVar(value="")
        tk.Label(izq, textvariable=self.v_diag, bg=C["fondo"], fg=C["suave"], font=(FUENTE, 9), anchor="w").grid(row=2, column=0, sticky="ew", pady=(6, 4))

        ctl = Tarjeta(izq)
        ctl.grid(row=3, column=0, sticky="ew")
        self.ctl = ctl                 # tarjeta de ajustes: empieza oculta para que el video ocupe todo el alto
        self._ajustes_visibles = False
        ctl.grid_remove()
        cuerpo = tk.Frame(ctl.interior, bg=C["tarjeta"])
        cuerpo.pack(fill="x", padx=8, pady=8)
        for c in (0, 1):
            cuerpo.columnconfigure(c, weight=1, uniform="ctl")

        self._etiqueta(cuerpo, "Fuente").grid(row=0, column=0, sticky="w")
        self.cb_fuente = ttk.Combobox(cuerpo, state="readonly", values=["Cámara 0", "Cámara 1", "Cámara 2", "Cámara 3", "Imagen…", "Video…"])
        self.cb_fuente.current(0)
        self.cb_fuente.grid(row=1, column=0, sticky="ew", padx=(0, 10))
        self.cb_fuente.bind("<<ComboboxSelected>>", self._al_cambiar_fuente)

        self._etiqueta(cuerpo, "Modelo").grid(row=0, column=1, sticky="w")
        self.cb_modelo = ttk.Combobox(cuerpo, state="readonly")
        self.cb_modelo.grid(row=1, column=1, sticky="ew")

        self._etiqueta(cuerpo, "Confianza mínima (más baja = más detecciones)").grid(row=2, column=0, sticky="w", pady=(10, 0))
        fila_conf = tk.Frame(cuerpo, bg=C["tarjeta"])
        fila_conf.grid(row=3, column=0, sticky="ew", padx=(0, 10))
        fila_conf.columnconfigure(0, weight=1)
        self.desliz = Deslizador(fila_conf, 0.05, 0.90, CONFIANZA_INICIAL, self._al_cambiar_conf)
        self.desliz.grid(row=0, column=0, sticky="ew")
        self.l_conf = tk.Label(fila_conf, text=f"{CONFIANZA_INICIAL:.2f}", width=5, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 10, "bold"))
        self.l_conf.grid(row=0, column=1, padx=(6, 0))

        self._etiqueta(cuerpo, "Tamaño de imagen (más bajo = más rápido)").grid(row=2, column=1, sticky="w", pady=(10, 0))
        self.cb_imgsz = ttk.Combobox(cuerpo, state="readonly", values=["Automático", "320", "416", "640"])
        self.cb_imgsz.current(0)
        self.cb_imgsz.grid(row=3, column=1, sticky="ew")
        self.cb_imgsz.bind("<<ComboboxSelected>>", self._al_cambiar_imgsz)

        self.v_sonido, self.v_evidencia = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        Interruptor(cuerpo, "Sonido de alerta", self.v_sonido, self._sincronizar_opciones).grid(row=4, column=0, sticky="w", pady=(12, 0))
        Interruptor(cuerpo, "Foto de evidencia en cada alerta", self.v_evidencia, self._sincronizar_opciones).grid(row=4, column=1, sticky="w", pady=(12, 0))

        self.v_llenar = tk.BooleanVar(value=False)
        Interruptor(cuerpo, "Llenar todo el marco del video (recorta los bordes)", self.v_llenar, self._al_cambiar_llenado).grid(row=5, column=0, columnspan=2, sticky="w", pady=(10, 0))

        # ---- columna derecha: botones + contadores
        der = tk.Frame(pagina, bg=C["fondo"], width=290)
        der.grid(row=0, column=1, sticky="ns")
        der.grid_propagate(False)

        botones = tk.Frame(der, bg=C["fondo"])
        botones.pack(fill="x", pady=(0, 8))
        botones.columnconfigure((0, 1), weight=1)
        self.b_iniciar = Boton(botones, "Iniciar", self.iniciar, tipo="primario", alto=42)
        self.b_iniciar.grid(row=0, column=0, columnspan=2, sticky="ew" )
        self.b_detener = Boton(botones, "Detener", self.detener, tipo="peligro", alto=42)
        self.b_detener.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.b_detener.habilitar(False)
        Boton(botones, "Capturar imagen", self.capturar, alto=34).grid(row=2, column=0, sticky="ew", padx=(0, 4), pady=(6, 0))
        Boton(botones, "Abrir capturas", lambda: (CARPETA_CAPTURAS.mkdir(exist_ok=True), abrir_carpeta(CARPETA_CAPTURAS)), alto=34).grid(row=2, column=1, sticky="ew", padx=(4, 0), pady=(6, 0))
        self.b_ajustes = Boton(botones, "Mostrar ajustes", self._alternar_ajustes, alto=34)
        self.b_ajustes.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        t = Tarjeta(der, "EN ESTE CUADRO")
        t.pack(fill="x", pady=(0, 8))
        fila = tk.Frame(t.interior, bg=C["tarjeta"])
        fila.pack(fill="x", padx=8, pady=(0, 6))
        self.v_casco, self.v_sin = tk.StringVar(value="0"), tk.StringVar(value="0")
        for col, (nombre, var, clave) in enumerate((("Con casco", self.v_casco, "verde"), ("Sin casco", self.v_sin, "rojo"))):
            bloque = tk.Frame(fila, bg=C["tarjeta"])
            bloque.grid(row=0, column=col, sticky="w", padx=(0, 30))
            tk.Label(bloque, textvariable=var, bg=C["tarjeta"], fg=C[clave], font=(FUENTE, 24, "bold")).pack(anchor="w")
            self._etiqueta(bloque, nombre).pack(anchor="w")

        t2 = Tarjeta(der, "SESIÓN")
        t2.pack(fill="x")
        grid = tk.Frame(t2.interior, bg=C["tarjeta"])
        grid.pack(fill="x", padx=8, pady=(0, 6))
        self.v_alertas, self.v_tiempo = tk.StringVar(value="0"), tk.StringVar(value="00:00")
        self.v_fps, self.v_ms = tk.StringVar(value="--"), tk.StringVar(value="--")
        datos = (("Alertas confirmadas", self.v_alertas, 0, 0), ("Tiempo", self.v_tiempo, 0, 1),
                 ("FPS", self.v_fps, 1, 0), ("Inferencia (ms)", self.v_ms, 1, 1))
        for nombre, var, r, c in datos:
            b = tk.Frame(grid, bg=C["tarjeta"])
            b.grid(row=r, column=c, sticky="w", padx=(0, 16), pady=(2, 0))
            tk.Label(b, textvariable=var, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 16, "bold")).pack(anchor="w")
            self._etiqueta(b, nombre).pack(anchor="w")

    # ----------------------------------------------- pestana: entrenamientos
    def _pestana_entrenamientos(self) -> None:
        pagina = self._pagina()
        self.pestanas.agregar(pagina, "Entrenamientos")
        pagina.columnconfigure(0, weight=1, minsize=400)
        pagina.columnconfigure(1, weight=4)
        pagina.rowconfigure(0, weight=1)

        izq = tk.Frame(pagina, bg=C["fondo"])
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        izq.rowconfigure(2, weight=1)
        izq.columnconfigure(0, weight=1)
        self.v_conteo = tk.StringVar(value="Entrenamientos realizados: 0")
        tk.Label(izq, textvariable=self.v_conteo, bg=C["fondo"], fg=C["texto"], font=(FUENTE, 14, "bold")).grid(row=0, column=0, sticky="w")
        tk.Label(izq, text="Selecciona uno para ver sus gráficas y métricas.", bg=C["fondo"], fg=C["suave"], font=(FUENTE, 9)).grid(row=1, column=0, sticky="w", pady=(0, 8))

        marco = Tarjeta(izq)
        marco.grid(row=2, column=0, sticky="nsew")
        self.arbol = ttk.Treeview(marco.interior, columns=("fecha", "epocas", "mejor", "tiempo"), show="headings", selectmode="browse")
        for col, texto, ancho in (("fecha", "Entrenamiento", 130), ("epocas", "Épocas", 60), ("mejor", "Mejor mAP50", 110), ("tiempo", "Duración", 100)):
            self.arbol.heading(col, text=texto)
            self.arbol.column(col, width=ancho, anchor="center" if col != "fecha" else "w")
        self.arbol.pack(fill="both", expand=True, padx=6, pady=6)
        self.arbol.bind("<<TreeviewSelect>>", self._al_elegir_entrenamiento)

        bot = tk.Frame(izq, bg=C["fondo"])
        bot.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        bot.columnconfigure((0, 1), weight=1)
        Boton(bot, "Comparar entrenamientos", self.comparar, tipo="primario", alto=40).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.b_usar = Boton(bot, "Usar en la cámara", self.usar_modelo, alto=38)
        self.b_usar.grid(row=1, column=0, sticky="ew", padx=(0, 4))
        self.b_carpeta = Boton(bot, "Abrir carpeta", self.abrir_entrenamiento, alto=38)
        self.b_carpeta.grid(row=1, column=1, sticky="ew", padx=(4, 0))
        Boton(bot, "Actualizar lista", self.refrescar_entrenamientos, alto=38).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        der = tk.Frame(pagina, bg=C["fondo"])
        der.grid(row=0, column=1, sticky="nsew")
        der.rowconfigure(0, weight=1)
        der.columnconfigure(0, weight=1)
        self.sub = Pestanas(der, compacta=True)
        self.sub.grid(row=0, column=0, sticky="nsew")
        self.visores = {}
        for clave, titulo in (("perdidas", "Pérdidas"), ("metricas", "Métricas"), ("matriz", "Matriz de confusión"), ("comparativa", "Comparativa")):
            visor = VisorImagen(self.sub.contenido, "fondo", "tarjeta", "Selecciona un entrenamiento")
            self.sub.agregar(visor, titulo)
            self.visores[clave] = visor
        resumen = Tarjeta(der)
        resumen.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.v_resumen = tk.StringVar(value="")
        tk.Label(resumen.interior, textvariable=self.v_resumen, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 10), justify="left",
                 anchor="w", wraplength=660).pack(fill="x", padx=10, pady=8)

    # ------------------------------------------------------- pestana: acerca
    def _pestana_acerca(self) -> None:
        pagina = self._pagina()
        self.pestanas.agregar(pagina, "Acerca de")
        pagina.columnconfigure(0, weight=1)
        pagina.rowconfigure(0, weight=1)
        tarjeta = Tarjeta(pagina)
        tarjeta.grid(row=0, column=0, sticky="nsew")
        cuerpo = tk.Frame(tarjeta.interior, bg=C["tarjeta"])
        cuerpo.pack(fill="both", expand=True, padx=26, pady=20)

        def titulo(t): tk.Label(cuerpo, text=t, bg=C["tarjeta"], fg=C["acento"], font=(FUENTE, 12, "bold")).pack(anchor="w", pady=(14, 2))
        def texto(t): tk.Label(cuerpo, text=t, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 10), justify="left", wraplength=980).pack(anchor="w")

        tk.Label(cuerpo, text=NOMBRE_APP, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 22, "bold")).pack(anchor="w")
        tk.Label(cuerpo, text=LEMA, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 11)).pack(anchor="w")
        titulo("¿Qué hace?")
        texto("Analiza la imagen de una cámara, un video o una foto con un modelo YOLO entrenado con el conjunto Construction-PPE. "
              "Marca en verde los cascos y en rojo la ausencia de casco. Cuando una detección sin casco se mantiene varios cuadros "
              "seguidos, muestra una alerta, puede sonar y guarda una foto de evidencia.")
        titulo("Alcance y límites")
        texto("Es una herramienta de apoyo a la supervisión: muestra detecciones del modelo, no identifica personas ni rostros y no "
              "sustituye al supervisor. Es un prototipo: sus métricas provienen de un conjunto de datos público y no fue validado en una obra real. "
              "El modelo está entrenado con escenas de obra (personas completas a cierta distancia), por lo que una cámara muy cerca del rostro "
              "puede no producir detecciones. No usa reconocimiento facial ni guarda datos personales.")
        titulo("Equipo")
        texto("  *  ".join(INTEGRANTES) + f"\nAsesor: {ASESOR}\n{UNIVERSIDAD} · {FACULTAD}")
        titulo("Licencias")
        texto("Ultralytics YOLO: AGPL-3.0. Conjunto de datos Ultralytics Construction-PPE (Ultralytics team, 2026): CC BY 4.0.")
        titulo("Personalización")
        texto(f"Logo de la universidad: guarda un PNG en {RUTA_LOGO} (opcional: {RUTA_LOGO_OSCURO.name} para el modo oscuro).")

    def _al_cambiar_llenado(self) -> None:
        self.visor.llenar = self.v_llenar.get()
        self.visor._dibujar()

    def _alternar_ajustes(self) -> None:
        """Muestra u oculta fuente, modelo, confianza, etc. (oculto = el video se ve mas grande)."""
        self._ajustes_visibles = not self._ajustes_visibles
        if self._ajustes_visibles:
            self.ctl.grid()
            self.b_ajustes.poner_texto("Ocultar ajustes")
        else:
            self.ctl.grid_remove()
            self.b_ajustes.poner_texto("Mostrar ajustes")
    # ============================================================ acciones: deteccion
    def _al_cambiar_fuente(self, _e=None) -> None:
        texto = self.cb_fuente.get()
        if texto in ("Imagen…", "Video…"):
            es_imagen = texto.startswith("Imagen")
            tipos = [("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")] if es_imagen else [("Videos", "*.mp4 *.avi *.mov *.mkv")]
            inicio = CARPETA_DATASET_VAL if (es_imagen and CARPETA_DATASET_VAL.is_dir()) else BASE
            ruta = filedialog.askopenfilename(title="Elige un archivo", initialdir=str(inicio), filetypes=tipos + [("Todos", "*.*")])
            if ruta:
                self.ruta_fuente = Path(ruta)
                self.cb_fuente.set(f"{'Imagen' if es_imagen else 'Video'}: {self.ruta_fuente.name}")
            else:
                self.cb_fuente.current(0)

    def _fuente_elegida(self):
        texto = self.cb_fuente.get()
        if texto.startswith(("Imagen:", "Video:")) and self.ruta_fuente:
            return self.ruta_fuente
        if texto.startswith("Cámara"):
            return int(texto.split()[-1])
        return 0

    def _al_cambiar_conf(self, valor=None) -> None:
        v = round(float(self.desliz.valor if valor is None else valor), 2)
        self.l_conf.config(text=f"{v:.2f}")
        self.params.confianza = v

    def _al_cambiar_imgsz(self, _e=None) -> None:
        elegido = self.cb_imgsz.get()
        self.params.imgsz = IMGSZ_AUTO if elegido == "Automático" else int(elegido)

    def _sincronizar_opciones(self) -> None:
        self.params.sonido = self.v_sonido.get()
        self.params.evidencia = self.v_evidencia.get()

    def refrescar_modelos(self) -> None:
        self._modelos = listar_modelos()
        self.cb_modelo["values"] = [m[0] for m in self._modelos] or ["(no hay modelos: ejecuta entrenar.py)"]
        self.cb_modelo.current(0)

    def _modelo_elegido(self) -> Path | None:
        i = self.cb_modelo.current()
        return self._modelos[i][1] if self._modelos and 0 <= i < len(self._modelos) else None

    def iniciar(self) -> None:
        if self.hilo and self.hilo.is_alive():
            return
        modelo = self._modelo_elegido()
        if modelo is None:
            messagebox.showwarning(NOMBRE_APP, "No hay ningún modelo entrenado.\n\nEjecuta primero:  python entrenar.py")
            return
        self._al_cambiar_conf()
        self._al_cambiar_imgsz()
        self.params.fuente = self._fuente_elegida()
        self.params.modelo = modelo
        self._sincronizar_opciones()
        while not self.cola.empty():
            self.cola.get_nowait()
        self.v_alertas.set("0")
        self.v_tiempo.set("00:00")
        self.v_diag.set("")
        self.hilo = HiloDeteccion(self.params, self.cola)
        self.hilo.start()
        self.b_iniciar.habilitar(False)
        self.b_detener.habilitar(True)
        self.cb_fuente.config(state="disabled")
        self.cb_modelo.config(state="disabled")
        self.var_estado.set("Iniciando…")
        self._poner_banner("INICIANDO…", "gris")

    def detener(self) -> None:
        if self.hilo:
            self.hilo.detener.set()
        self.b_detener.habilitar(False)
        self.var_estado.set("Deteniendo…")

    def _al_terminar(self) -> None:
        self.hilo = None
        self._alerta = False
        self.b_iniciar.habilitar(True)
        self.b_detener.habilitar(False)
        self.cb_fuente.config(state="readonly")
        self.cb_modelo.config(state="readonly")
        self.var_estado.set("Detenido")
        self._poner_banner("SISTEMA DETENIDO", "gris")
        self.v_casco.set("0")
        self.v_sin.set("0")

    def capturar(self) -> None:
        if self._ultimo_fotograma is None:
            messagebox.showinfo(NOMBRE_APP, "Inicia la detección para poder capturar una imagen.")
            return
        CARPETA_CAPTURAS.mkdir(exist_ok=True)
        ruta = CARPETA_CAPTURAS / f"captura_{datetime.now():%Y%m%d_%H%M%S}.png"
        cv2.imencode(".png", self._ultimo_fotograma)[1].tofile(str(ruta))
        self.var_estado.set(f"Captura guardada: {ruta.name}")

    def _poner_banner(self, texto: str, clave: str) -> None:
        self.banner.poner(texto, clave)

    def _sondear_cola(self) -> None:
        """Toma el mensaje mas reciente del hilo y actualiza la ventana (siempre en el hilo principal)."""
        ultimo, fin = None, False
        try:
            while True:
                m = self.cola.get_nowait()
                if "error" in m:
                    messagebox.showerror(NOMBRE_APP, m["error"])
                if "estado" in m:
                    self.var_estado.set(m["estado"])
                if "dispositivo" in m:
                    self.var_dispositivo.set(f"Dispositivo: {m['dispositivo']} · Tamaño de imagen: {m['imgsz']}"
                                             + (" (automático)" if m.get("auto") else ""))
                if m.get("fin"):
                    fin = True
                if "fotograma" in m:
                    ultimo = m
        except queue.Empty:
            pass
        if ultimo is not None:
            self._mostrar_fotograma(ultimo)
        if fin:
            self._al_terminar()
        self.after(15, self._sondear_cola)

    def _mostrar_fotograma(self, m: dict) -> None:
        self._ultimo_fotograma = m["fotograma"]
        self.visor.mostrar(Image.fromarray(cv2.cvtColor(m["fotograma"], cv2.COLOR_BGR2RGB)))
        self.v_casco.set(str(m["casco"]))
        self.v_sin.set(str(m["sin_casco"]))
        self.v_fps.set(f"{m['fps']:.1f}")
        self.v_ms.set(f"{m['ms']:.0f}")
        self.v_alertas.set(str(m["n_alertas"]))
        seg = int(m["transcurrido"])
        self.v_tiempo.set(f"{seg // 60:02d}:{seg % 60:02d}")
        if m["casco"] + m["sin_casco"] == 0:
            if m["debil"]:
                nombre, conf = m["debil"]
                self.v_diag.set(f"Sin detecciones sobre el umbral. Candidato más fuerte: {nombre} con {conf * 100:.0f} % "
                                f"(umbral {m['umbral'] * 100:.0f} %). Baja la confianza o acércate a una escena de obra.")
            else:
                self.v_diag.set("El modelo no ve ningún casco ni persona sin casco en esta imagen. "
                                "Prueba con una persona de cuerpo entero a 1-3 m, buena luz y un casco visible.")
        else:
            self.v_diag.set("")
        if m["alerta"]:
            self._alerta = True
        else:
            self._alerta = False
            self._poner_banner("TODO EN ORDEN", "verde")

    def _parpadear(self) -> None:
        """Banner rojo intermitente mientras hay una alerta confirmada."""
        if self._alerta and self.hilo:
            self._parpadeo = not self._parpadeo
            self._poner_banner("ALERTA: SIN CASCO DETECTADO", "rojo" if self._parpadeo else "rojo_oscuro")
        self.after(450, self._parpadear)

    # ======================================================== acciones: entrenamientos
    def refrescar_entrenamientos(self) -> None:
        self.entrenamientos = listar_entrenamientos()
        for fila in self.arbol.get_children():
            self.arbol.delete(fila)
        for i, e in enumerate(self.entrenamientos):
            fecha = e["fecha"].strftime("%d/%m/%Y %H:%M") if e["fecha"] else e["nombre"]
            mejor = f"{e['mejor_map50']:.3f}" if e["mejor_map50"] is not None else "—"
            self.arbol.insert("", "end", iid=str(i), values=(fecha, e["epocas"], mejor, formato_tiempo(e["tiempo_s"])))
        n = len(self.entrenamientos)
        self.v_conteo.set(f"Entrenamientos realizados: {n}")
        self.b_usar.habilitar(False)
        self.b_carpeta.habilitar(False)
        if n:
            self.arbol.selection_set("0")
        else:
            for visor in self.visores.values():
                visor.mostrar(None, "Aún no hay entrenamientos.\nEjecuta:  python entrenar.py")
            self.v_resumen.set("")
        self.refrescar_modelos()

    def _entrenamiento_elegido(self) -> dict | None:
        sel = self.arbol.selection()
        return self.entrenamientos[int(sel[0])] if sel else None

    def _al_elegir_entrenamiento(self, _e=None) -> None:
        e = self._entrenamiento_elegido()
        if e is None:
            return
        self.b_carpeta.habilitar(True)
        self.b_usar.habilitar(e["modelo"].is_file())
        for clave in ("perdidas", "metricas", "matriz"):
            ruta = e["graficas"][clave]
            if ruta.is_file():
                try:
                    self.visores[clave].mostrar(Image.open(ruta).convert("RGB"))
                    continue
                except Exception:
                    pass
            self.visores[clave].mostrar(None, "Este entrenamiento no tiene esta gráfica.\n"
                                              f"Genérala con:  python entrenar.py --solo-graficas resultados/{e['nombre']}")
        self.v_resumen.set(self._texto_resumen(e))

    def _texto_resumen(self, e: dict) -> str:
        cfg = e["config"] or {}
        partes = []
        if cfg:
            partes.append(f"Configuración: épocas pedidas={cfg.get('epochs', '?')} · imgsz={cfg.get('imgsz', '?')} · "
                          f"batch={cfg.get('batch', '?')} · fracción={cfg.get('fraction', '?')}")
        partes.append(f"Épocas ejecutadas: {e['epocas']} · Duración: {formato_tiempo(e['tiempo_s'])}")
        r = e["resumen"]
        if r:
            g = r.get("global", {})
            partes.append(f"Global: precisión {g.get('precision', '?')} · recall {g.get('recall', '?')} · "
                          f"mAP50 {g.get('mAP50', '?')} · mAP50-95 {g.get('mAP50-95', '?')}")
            nombres = {"helmet": "Casco", "no_helmet": "Sin casco"}
            for clase, m in (r.get("helmet_y_no_helmet") or {}).items():
                if m:
                    partes.append(f"{nombres.get(clase, clase)}: AP50 {m['mAP50']} · precisión {m['precision']} · recall {m['recall']}")
        else:
            partes.append("Sin resumen de métricas (genera las gráficas con entrenar.py --solo-graficas).")
        return "\n".join(partes)

    def comparar(self, silencioso: bool = False) -> None:
        if not self.entrenamientos:
            if not silencioso:
                messagebox.showinfo(NOMBRE_APP, "Aún no hay entrenamientos para comparar.")
            return
        try:
            ruta = generar_comparativa(self.entrenamientos, CARPETA_RESULTADOS / "comparativa_entrenamientos.png", self.tema == "oscuro")
        except Exception as error:
            messagebox.showerror(NOMBRE_APP, f"No se pudo generar la comparativa: {error}")
            return
        if ruta is None:
            if not silencioso:
                messagebox.showinfo(NOMBRE_APP, "Los entrenamientos no tienen datos de métricas (results.csv).")
            return
        self.visores["comparativa"].mostrar(Image.open(ruta).convert("RGB"))
        self._comparativa_visible = True
        if not silencioso:
            self.sub.seleccionar(self.visores["comparativa"])
            self.var_estado.set(f"Comparativa guardada en {ruta.name}")

    def usar_modelo(self) -> None:
        e = self._entrenamiento_elegido()
        if e is None or not e["modelo"].is_file():
            return
        for i, (_texto, ruta) in enumerate(self._modelos):
            if Path(ruta) == e["modelo"]:
                self.cb_modelo.current(i)
                break
        self.pestanas.seleccionar(0)
        self.var_estado.set(f"Modelo seleccionado: {e['nombre']}")

    def abrir_entrenamiento(self) -> None:
        e = self._entrenamiento_elegido()
        if e:
            abrir_carpeta(e["carpeta"])

    # ============================================================== utilidades
    def _modo_automatico(self) -> None:
        """Opciones para pruebas automaticas (no se usan en el uso normal)."""
        a = self.args
        if a.fuente:
            self.ruta_fuente = Path(a.fuente)
            etiqueta = "Imagen" if self.ruta_fuente.suffix.lower() in EXT_IMAGEN else "Video"
            self.cb_fuente.set(f"{etiqueta}: {self.ruta_fuente.name}")
        if a.pestana is not None:
            self.pestanas.seleccionar(a.pestana)
        if a.comparar:
            self.after(300, self.comparar)
        if a.confianza:
            self.desliz.poner(a.confianza)
        if a.autoiniciar:
            self.after(700, self.iniciar)
        if a.cerrar_tras:
            self.after(int(a.cerrar_tras * 1000), self._captura_y_cierre)

    def _captura_y_cierre(self) -> None:
        if self.args.captura_ventana:
            try:
                from PIL import ImageGrab
                self.update_idletasks()
                x, y, w, h = self.winfo_rootx(), self.winfo_rooty(), self.winfo_width(), self.winfo_height()
                ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(self.args.captura_ventana)
            except Exception as error:
                print("No se pudo capturar la ventana:", error)
        self._cerrar()

    def _cerrar(self) -> None:
        if self.hilo and self.hilo.is_alive():
            self.hilo.detener.set()
            self.hilo.join(timeout=3)
        self.destroy()


# =============================================================================
# 7. PROGRAMA PRINCIPAL
# =============================================================================
def leer_argumentos():
    p = argparse.ArgumentParser(description=f"{NOMBRE_APP} - interfaz grafica")
    p.add_argument("--tema", choices=["claro", "oscuro"], default=None, help="Tema inicial (por defecto: el último usado o el del sistema).")
    # opciones solo para pruebas automaticas
    p.add_argument("--fuente", default=None, help=argparse.SUPPRESS)
    p.add_argument("--confianza", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--autoiniciar", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--pestana", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--comparar", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--cerrar-tras", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--captura-ventana", default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    if sys.platform == "win32":
        try:  # evita que Windows escale la ventana y se vea borrosa
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App(leer_argumentos()).mainloop()


if __name__ == "__main__":
    main()

# =============================================================================
# PARA CONVERTIR A .EXE (mas adelante), en la terminal con el entorno activado:
#   pip install pyinstaller
#   pyinstaller --noconfirm --onedir --windowed --name SafeBuildAI --collect-all ultralytics app.py
# El programa queda en dist\SafeBuildAI\SafeBuildAI.exe. Copia junto al .exe las carpetas
# modelos\, resultados\ y assets\ (el .exe lee los archivos de su propia carpeta; ver BASE arriba).
# La primera vez prueba sin --windowed para ver los mensajes de error en la consola.
# =============================================================================
