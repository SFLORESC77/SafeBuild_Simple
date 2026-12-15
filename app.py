"""
app.py - SafeBuild AI: interfaz grafica (deteccion de casco en vivo + historial de entrenamientos).

USO (con el entorno activado, en la misma carpeta que camara.py):
    python app.py

NO entrena nada: usa los modelos y los resultados que ya generaste con entrenar.py
    modelos/best.pt                           -> modelo actual
    resultados/entrenamiento_*/               -> cada entrenamiento (graficas, metricas)
    assets/logo.png                           -> logo de la universidad (opcional, PNG)

ESTRUCTURA DEL ARCHIVO (para encontrar y cambiar cosas facilmente):
    1. CONFIGURACION            -> nombre de la universidad, logo, colores, reglas de alerta
    2. ENTRENAMIENTOS           -> lee la carpeta resultados/ (para la pestana Entrenamientos)
    3. HILO DE DETECCION        -> camara + modelo + alertas (corre aparte para no congelar la ventana)
    4. WIDGETS AUXILIARES       -> visor de imagenes que se ajusta al tamano
    5. VENTANA PRINCIPAL        -> cabecera, pestanas Deteccion / Entrenamientos / Acerca de
    6. PROGRAMA PRINCIPAL

PARA CONVERTIR A .EXE (mas adelante): ver el final de este archivo.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

_RES = getattr(Image, "Resampling", Image)   # compatible con versiones nuevas y antiguas de Pillow
LANCZOS, BILINEAR = _RES.LANCZOS, _RES.BILINEAR

# =============================================================================
# 1. CONFIGURACION  (edita aqui)
# =============================================================================
FROZEN = getattr(sys, "frozen", False)                                   # True cuando ya es un .exe
BASE = Path(sys.executable).parent if FROZEN else Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))                                         # para importar camara.py

import camara  # noqa: E402  (reutiliza detectar() y dibujar_detecciones() de camara.py)

UNIVERSIDAD = "Universidad Autónoma del Perú"
FACULTAD = "Facultad de Ingeniería y Arquitectura"
NOMBRE_APP = "SafeBuild AI"
LEMA = "Detección de casco de seguridad con visión artificial"
INTEGRANTES = ["[Samuel Flores · Ingeniería Industrial]", "[Denilson Mallqui · Arquitectura]"]
ASESOR = "[Italo tresierra]"

RUTA_LOGO = BASE / "assets" / "logo.png"             # coloca aqui el logo (PNG, fondo transparente o blanco)
RUTA_MODELO_ACTUAL = BASE / "modelos" / "best.pt"
CARPETA_RESULTADOS = BASE / "resultados"
CARPETA_CAPTURAS = BASE / "capturas"

# Reglas de alerta: una "alerta" es una deteccion CONFIRMADA del modelo, no una infraccion de una persona concreta
FRAMES_PARA_ALERTA = 5        # cuadros seguidos con no_helmet para confirmar
FRAMES_PARA_LIMPIAR = 10      # cuadros seguidos sin no_helmet para quitar la alerta
ENFRIAMIENTO_ALERTA_S = 5.0   # segundos minimos entre dos alertas contadas / con sonido

CONFIANZA_INICIAL = 0.35
IMGSZ_INICIAL = 320

C = {  # colores de la interfaz
    "fondo": "#f3f4f6", "tarjeta": "#ffffff", "texto": "#1f2933", "suave": "#6b7280",
    "acento": "#f28c28", "oscuro": "#22272e", "verde": "#2ea043", "rojo": "#d93036",
    "rojo_oscuro": "#8f1d21", "gris": "#9aa0a6", "video": "#101418",
}
FUENTE = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"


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


def generar_comparativa(entrenamientos: list, destino: Path) -> Path | None:
    """Grafica comparativa de todos los entrenamientos (mAP50 por epoca y mejor mAP50)."""
    con_datos = [e for e in entrenamientos if e["map50_por_epoca"]]
    if not con_datos:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    for e in con_datos:
        a1.plot(range(1, e["epocas"] + 1), e["map50_por_epoca"], "o-", label=etiqueta_corta(e))
    a1.set_title("mAP50 por época en cada entrenamiento")
    a1.set_xlabel("Época")
    a1.set_ylabel("mAP50 (validación)")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    nombres = [etiqueta_corta(e) for e in con_datos]
    valores = [e["mejor_map50"] for e in con_datos]
    barras = a2.barh(range(len(con_datos)), valores, color="#f28c28")
    a2.set_yticks(range(len(con_datos)))
    a2.set_yticklabels(nombres, fontsize=8)
    for barra, e in zip(barras, con_datos):
        a2.text(barra.get_width() + 0.005, barra.get_y() + barra.get_height() / 2,
                f"{e['mejor_map50']:.3f} · {formato_tiempo(e['tiempo_s'])}", va="center", fontsize=8)
    a2.set_xlim(0, max(valores) * 1.45 if max(valores) > 0 else 1)
    a2.set_title("Mejor mAP50 y tiempo de entrenamiento")
    a2.set_xlabel("Mejor mAP50")
    fig.tight_layout()
    destino.parent.mkdir(exist_ok=True)
    fig.savefig(destino, dpi=130)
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
# 3. HILO DE DETECCION  (camara + modelo + alertas; no toca la ventana directamente)
# =============================================================================
@dataclass
class Parametros:
    """Valores que la ventana puede cambiar mientras el hilo esta corriendo."""
    fuente: object = 0          # numero de camara o ruta de un video
    modelo: Path = RUTA_MODELO_ACTUAL
    confianza: float = CONFIANZA_INICIAL
    imgsz: int = IMGSZ_INICIAL
    sonido: bool = True
    evidencia: bool = True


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

    def _abrir_fuente(self):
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
        if not Path(fuente).is_file():
            raise RuntimeError(f"No existe el video:\n{fuente}")
        cap = cv2.VideoCapture(str(fuente))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV no pudo abrir el video:\n{fuente}")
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
            cap, es_video, fps_video = self._abrir_fuente()
        except Exception as error:
            self._enviar({"error": str(error), "fin": True})
            return

        self._enviar({"estado": "En ejecución", "dispositivo": dispositivo})
        inicio = time.perf_counter()
        n_alertas, seguidos_con, seguidos_sin, alerta_activa = 0, 0, 0, False
        ultima_alerta = -1e9
        fps, fallos = 0.0, 0
        try:
            while not self.detener.is_set():
                t0 = time.perf_counter()
                ok, fotograma = cap.read()
                if not ok:
                    if es_video:
                        break
                    fallos += 1
                    if fallos >= 30:
                        self._enviar({"error": "La cámara dejó de enviar imagen. Revisa que siga conectada."})
                        break
                    time.sleep(0.03)
                    continue
                fallos = 0

                detecciones, ms = camara.detectar(modelo, fotograma, ids, int(self.p.imgsz), float(self.p.confianza))
                n_casco = sum(d["clase"] == camara.CLASE_CASCO for d in detecciones)
                n_sin = sum(d["clase"] == camara.CLASE_SIN_CASCO for d in detecciones)
                camara.dibujar_detecciones(fotograma, detecciones)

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
                              "alerta": alerta_activa, "n_alertas": n_alertas, "transcurrido": ahora - inicio})

                if es_video:  # reproduce el video a su velocidad normal
                    espera = 1.0 / fps_video - (time.perf_counter() - t0)
                    if espera > 0:
                        time.sleep(espera)
        except Exception as error:  # cualquier fallo inesperado se muestra, no cierra la app
            self._enviar({"error": f"Error durante la detección: {error}"})
        finally:
            cap.release()
            self._enviar({"fin": True})


# =============================================================================
# 4. WIDGETS AUXILIARES
# =============================================================================
class VisorImagen(tk.Frame):
    """Muestra una imagen ajustada al espacio disponible (sin deformarla)."""

    def __init__(self, master, fondo=C["tarjeta"], texto="", rapido=False):
        super().__init__(master, bg=fondo)
        self._etiqueta = tk.Label(self, bg=fondo, fg=C["suave"], text=texto, font=(FUENTE, 11), justify="center")
        self._etiqueta.place(x=0, y=0, relwidth=1, relheight=1)   # place: evita que la imagen cambie el tamano del marco
        self._pil: Image.Image | None = None
        self._tk = None
        self._filtro = BILINEAR if rapido else LANCZOS
        self.bind("<Configure>", lambda _e: self._dibujar())

    def mostrar(self, imagen: Image.Image | None, texto: str = "") -> None:
        self._pil = imagen
        if imagen is None:
            self._tk = None
            self._etiqueta.config(image="", text=texto)
        else:
            self._dibujar()

    def _dibujar(self) -> None:
        if self._pil is None:
            return
        w, h = self.winfo_width(), self.winfo_height()
        if w < 20 or h < 20:
            return
        escala = min(w / self._pil.width, h / self._pil.height)
        nuevo = self._pil.resize((max(1, int(self._pil.width * escala)), max(1, int(self._pil.height * escala))), self._filtro)
        self._tk = ImageTk.PhotoImage(nuevo)
        self._etiqueta.config(image=self._tk, text="")


def abrir_carpeta(ruta: Path) -> None:
    if sys.platform == "win32":
        os.startfile(ruta)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        os.system(f'open "{ruta}"')
    else:
        os.system(f'xdg-open "{ruta}" >/dev/null 2>&1 &')


# =============================================================================
# 5. VENTANA PRINCIPAL
# =============================================================================
class App(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.title(f"{NOMBRE_APP} · {UNIVERSIDAD}")
        ancho = min(1280, self.winfo_screenwidth() - 40)
        alto = min(780, self.winfo_screenheight() - 90)
        self.geometry(f"{ancho}x{alto}+10+10")
        self.minsize(min(1000, ancho), min(600, alto))
        self.configure(bg=C["fondo"])
        self._estilos()

        self.cola: queue.Queue = queue.Queue(maxsize=2)
        self.hilo: HiloDeteccion | None = None
        self.params = Parametros()
        self.ruta_video: Path | None = None
        self.entrenamientos: list = []
        self._parpadeo = False
        self._ultimo_fotograma = None
        self._modelos: list = []

        self._cabecera()
        self._barra_estado()          # se crea antes que las pestanas para que nunca quede tapada
        self.pestanas = ttk.Notebook(self)
        self.pestanas.pack(fill="both", expand=True, padx=12, pady=(8, 4))
        self._pestana_deteccion()
        self._pestana_entrenamientos()
        self._pestana_acerca()

        self.bind("<F11>", lambda _e: self.attributes("-fullscreen", not self.attributes("-fullscreen")))
        self.bind("<Escape>", lambda _e: self.attributes("-fullscreen", False))
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

        self.refrescar_modelos()
        self.refrescar_entrenamientos()
        self.after(30, self._sondear_cola)
        self.after(500, self._parpadear)
        self._modo_automatico()

    # ------------------------------------------------------------------ estilos
    def _estilos(self) -> None:
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", font=(FUENTE, 10), background=C["fondo"], foreground=C["texto"])
        s.configure("TNotebook", background=C["fondo"], borderwidth=0)
        s.configure("TNotebook.Tab", padding=(18, 8), font=(FUENTE, 10, "bold"), background="#e5e7eb", foreground=C["suave"])
        s.map("TNotebook.Tab", background=[("selected", C["tarjeta"])], foreground=[("selected", C["acento"])])
        s.configure("Tarjeta.TFrame", background=C["tarjeta"])
        s.configure("Fondo.TFrame", background=C["fondo"])
        s.configure("Principal.TButton", font=(FUENTE, 11, "bold"), padding=(10, 9), background=C["acento"], foreground="white")
        s.map("Principal.TButton", background=[("active", "#d97a1c"), ("disabled", "#e5c9a8")])
        s.configure("Detener.TButton", font=(FUENTE, 11, "bold"), padding=(10, 9), background=C["rojo"], foreground="white")
        s.map("Detener.TButton", background=[("active", C["rojo_oscuro"]), ("disabled", "#e8b8ba")])
        s.configure("Sec.TButton", padding=(8, 6))
        s.configure("Treeview", rowheight=28, font=(FUENTE, 10), background="white", fieldbackground="white")
        s.configure("Treeview.Heading", font=(FUENTE, 10, "bold"), background="#e5e7eb")
        s.map("Treeview", background=[("selected", "#fde7cc")], foreground=[("selected", C["texto"])])
        s.configure("TLabel", background=C["tarjeta"])
        s.configure("TCheckbutton", background=C["tarjeta"])
        s.configure("Horizontal.TScale", background=C["tarjeta"])

    # ---------------------------------------------------------------- cabecera
    def _cabecera(self) -> None:
        cab = tk.Frame(self, bg="white")
        cab.pack(fill="x")
        interior = tk.Frame(cab, bg="white")
        interior.pack(fill="x", padx=16, pady=10)

        self._logo_tk = None
        try:
            if RUTA_LOGO.is_file():
                logo = Image.open(RUTA_LOGO).convert("RGBA")
                alto = 58
                logo = logo.resize((max(1, int(logo.width * alto / logo.height)), alto), LANCZOS)
                self._logo_tk = ImageTk.PhotoImage(logo)
        except Exception:
            self._logo_tk = None
        if self._logo_tk:
            tk.Label(interior, image=self._logo_tk, bg="white").pack(side="left", padx=(0, 16))
        else:
            caja = tk.Label(interior, text="LOGO\nuniversidad", bg="#fdf3e6", fg=C["acento"], font=(FUENTE, 9, "bold"),
                            width=14, height=3, relief="solid", bd=1)
            caja.pack(side="left", padx=(0, 16))

        textos = tk.Frame(interior, bg="white")
        textos.pack(side="left")
        tk.Label(textos, text=UNIVERSIDAD, bg="white", fg=C["texto"], font=(FUENTE, 15, "bold")).pack(anchor="w")
        tk.Label(textos, text=FACULTAD, bg="white", fg=C["suave"], font=(FUENTE, 10)).pack(anchor="w")

        marca = tk.Frame(interior, bg="white")
        marca.pack(side="right")
        tk.Label(marca, text=NOMBRE_APP, bg="white", fg=C["acento"], font=(FUENTE, 22, "bold")).pack(anchor="e")
        tk.Label(marca, text=LEMA, bg="white", fg=C["suave"], font=(FUENTE, 9)).pack(anchor="e")
        tk.Frame(self, bg=C["acento"], height=3).pack(fill="x")

    def _barra_estado(self) -> None:
        barra = tk.Frame(self, bg=C["oscuro"])
        barra.pack(fill="x", side="bottom")
        self.var_estado = tk.StringVar(value="Listo")
        self.var_dispositivo = tk.StringVar(value="")
        tk.Label(barra, textvariable=self.var_estado, bg=C["oscuro"], fg="white", font=(FUENTE, 9), anchor="w").pack(side="left", padx=12, pady=4)
        tk.Label(barra, textvariable=self.var_dispositivo, bg=C["oscuro"], fg="#c9d1d9", font=(FUENTE, 9)).pack(side="right", padx=12)
        tk.Label(barra, text="Herramienta de apoyo: muestra detecciones del modelo, no identifica personas · F11 pantalla completa",
                 bg=C["oscuro"], fg="#9aa4b2", font=(FUENTE, 9)).pack(side="right", padx=12)

    # ------------------------------------------------------------- pestana 1
    def _tarjeta(self, padre, titulo: str | None = None) -> tk.Frame:
        marco = tk.Frame(padre, bg=C["tarjeta"], highlightbackground="#e5e7eb", highlightthickness=1)
        if titulo:
            tk.Label(marco, text=titulo, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 9, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        return marco

    def _pestana_deteccion(self) -> None:
        pagina = ttk.Frame(self.pestanas, style="Fondo.TFrame")
        self.pestanas.add(pagina, text="  Detección en vivo  ")
        pagina.columnconfigure(0, weight=1)
        pagina.columnconfigure(1, weight=0)
        pagina.rowconfigure(0, weight=1)

        # ---- columna izquierda: banner + video + franja de controles
        izq = tk.Frame(pagina, bg=C["fondo"])
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=10)
        izq.rowconfigure(1, weight=1)
        izq.columnconfigure(0, weight=1)
        self.banner = tk.Label(izq, text="SISTEMA DETENIDO", bg=C["gris"], fg="white", font=(FUENTE, 15, "bold"), pady=8)
        self.banner.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.visor = VisorImagen(izq, fondo=C["video"], texto="Pulsa «Iniciar detección» para abrir la cámara", rapido=True)
        self.visor._etiqueta.config(fg="#9aa4b2")
        self.visor.grid(row=1, column=0, sticky="nsew")

        ctl = self._tarjeta(izq)
        ctl.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        cuerpo = tk.Frame(ctl, bg=C["tarjeta"])
        cuerpo.pack(fill="x", padx=12, pady=8)
        for c in (0, 1):
            cuerpo.columnconfigure(c, weight=1, uniform="ctl")

        ttk.Label(cuerpo, text="Fuente").grid(row=0, column=0, sticky="w")
        self.cb_fuente = ttk.Combobox(cuerpo, state="readonly",
                                      values=["Cámara 0", "Cámara 1", "Cámara 2", "Cámara 3", "Archivo de video…"])
        self.cb_fuente.current(0)
        self.cb_fuente.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        self.cb_fuente.bind("<<ComboboxSelected>>", self._al_cambiar_fuente)

        ttk.Label(cuerpo, text="Modelo").grid(row=0, column=1, sticky="w")
        self.cb_modelo = ttk.Combobox(cuerpo, state="readonly")
        self.cb_modelo.grid(row=1, column=1, sticky="ew")

        ttk.Label(cuerpo, text="Confianza mínima").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.v_conf = tk.DoubleVar(value=CONFIANZA_INICIAL)
        fila_conf = tk.Frame(cuerpo, bg=C["tarjeta"])
        fila_conf.grid(row=3, column=0, sticky="ew", padx=(0, 8))
        fila_conf.columnconfigure(0, weight=1)
        ttk.Scale(fila_conf, from_=0.05, to=0.90, variable=self.v_conf, command=self._al_cambiar_conf).grid(row=0, column=0, sticky="ew")
        self.l_conf = ttk.Label(fila_conf, text=f"{CONFIANZA_INICIAL:.2f}", width=5)
        self.l_conf.grid(row=0, column=1, padx=(6, 0))

        ttk.Label(cuerpo, text="Tamaño de imagen (más bajo = más rápido)").grid(row=2, column=1, sticky="w", pady=(8, 0))
        self.cb_imgsz = ttk.Combobox(cuerpo, state="readonly", values=["320", "416", "640"])
        self.cb_imgsz.set(str(IMGSZ_INICIAL))
        self.cb_imgsz.grid(row=3, column=1, sticky="ew")
        self.cb_imgsz.bind("<<ComboboxSelected>>", self._al_cambiar_imgsz)

        self.v_sonido, self.v_evidencia = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        ttk.Checkbutton(cuerpo, text="Sonido de alerta", variable=self.v_sonido, command=self._sincronizar_opciones).grid(row=4, column=0, sticky="w", pady=(8, 0))
        ttk.Checkbutton(cuerpo, text="Guardar foto de evidencia en cada alerta", variable=self.v_evidencia, command=self._sincronizar_opciones).grid(row=4, column=1, sticky="w", pady=(8, 0))

        # ---- columna derecha: botones + contadores
        der = tk.Frame(pagina, bg=C["fondo"], width=300)
        der.grid(row=0, column=1, sticky="ns", pady=10)
        der.grid_propagate(False)

        botones = tk.Frame(der, bg=C["fondo"])
        botones.pack(fill="x", pady=(0, 8))
        botones.columnconfigure((0, 1), weight=1)
        self.b_iniciar = ttk.Button(botones, text="Iniciar detección", style="Principal.TButton", command=self.iniciar)
        self.b_iniciar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.b_detener = ttk.Button(botones, text="Detener", style="Detener.TButton", command=self.detener, state="disabled")
        self.b_detener.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Button(botones, text="Capturar imagen", style="Sec.TButton", command=self.capturar).grid(row=2, column=0, sticky="ew", padx=(0, 3))
        ttk.Button(botones, text="Abrir capturas", style="Sec.TButton", command=lambda: (CARPETA_CAPTURAS.mkdir(exist_ok=True), abrir_carpeta(CARPETA_CAPTURAS))).grid(row=2, column=1, sticky="ew", padx=(3, 0))

        t = self._tarjeta(der, "EN ESTE CUADRO")
        t.pack(fill="x", pady=(0, 8))
        fila = tk.Frame(t, bg=C["tarjeta"])
        fila.pack(fill="x", padx=12, pady=(0, 10))
        self.v_casco, self.v_sin = tk.StringVar(value="0"), tk.StringVar(value="0")
        for col, (nombre, var, color) in enumerate((("helmet", self.v_casco, C["verde"]), ("no_helmet", self.v_sin, C["rojo"]))):
            bloque = tk.Frame(fila, bg=C["tarjeta"])
            bloque.grid(row=0, column=col, sticky="w", padx=(0, 30))
            tk.Label(bloque, textvariable=var, bg=C["tarjeta"], fg=color, font=(FUENTE, 28, "bold")).pack(anchor="w")
            tk.Label(bloque, text=nombre, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 9)).pack(anchor="w")

        t2 = self._tarjeta(der, "SESIÓN")
        t2.pack(fill="x")
        grid = tk.Frame(t2, bg=C["tarjeta"])
        grid.pack(fill="x", padx=12, pady=(0, 10))
        self.v_alertas, self.v_tiempo = tk.StringVar(value="0"), tk.StringVar(value="00:00")
        self.v_fps, self.v_ms = tk.StringVar(value="--"), tk.StringVar(value="--")
        datos = (("Alertas confirmadas", self.v_alertas, 0, 0), ("Tiempo", self.v_tiempo, 0, 1),
                 ("FPS", self.v_fps, 1, 0), ("Inferencia (ms)", self.v_ms, 1, 1))
        for nombre, var, r, c in datos:
            b = tk.Frame(grid, bg=C["tarjeta"])
            b.grid(row=r, column=c, sticky="w", padx=(0, 16), pady=(4, 0))
            tk.Label(b, textvariable=var, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 16, "bold")).pack(anchor="w")
            tk.Label(b, text=nombre, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 9)).pack(anchor="w")

    # ------------------------------------------------------------- pestana 2
    def _pestana_entrenamientos(self) -> None:
        pagina = ttk.Frame(self.pestanas, style="Fondo.TFrame")
        self.pestanas.add(pagina, text="  Entrenamientos  ")
        pagina.columnconfigure(0, weight=1, minsize=400)
        pagina.columnconfigure(1, weight=4)
        pagina.rowconfigure(0, weight=1)

        izq = tk.Frame(pagina, bg=C["fondo"])
        izq.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=10)
        izq.rowconfigure(2, weight=1)
        izq.columnconfigure(0, weight=1)
        self.v_conteo = tk.StringVar(value="Entrenamientos realizados: 0")
        tk.Label(izq, textvariable=self.v_conteo, bg=C["fondo"], fg=C["texto"], font=(FUENTE, 14, "bold")).grid(row=0, column=0, sticky="w")
        tk.Label(izq, text="Selecciona uno para ver sus gráficas y métricas.", bg=C["fondo"], fg=C["suave"], font=(FUENTE, 9)).grid(row=1, column=0, sticky="w", pady=(0, 6))

        cols = ("fecha", "epocas", "mejor", "tiempo")
        self.arbol = ttk.Treeview(izq, columns=cols, show="headings", selectmode="browse")
        for col, texto, ancho in (("fecha", "Entrenamiento", 130), ("epocas", "Épocas", 60), ("mejor", "Mejor mAP50", 90), ("tiempo", "Duración", 100)):
            self.arbol.heading(col, text=texto)
            self.arbol.column(col, width=ancho, anchor="center" if col != "fecha" else "w")
        self.arbol.grid(row=2, column=0, sticky="nsew")
        self.arbol.bind("<<TreeviewSelect>>", self._al_elegir_entrenamiento)

        bot = tk.Frame(izq, bg=C["fondo"])
        bot.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        bot.columnconfigure((0, 1), weight=1)
        ttk.Button(bot, text="Comparar entrenamientos", style="Sec.TButton", command=self.comparar).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        self.b_usar = ttk.Button(bot, text="Usar este modelo en la cámara", style="Sec.TButton", command=self.usar_modelo, state="disabled")
        self.b_usar.grid(row=1, column=0, sticky="ew", padx=(0, 3))
        self.b_carpeta = ttk.Button(bot, text="Abrir carpeta", style="Sec.TButton", command=self.abrir_entrenamiento, state="disabled")
        self.b_carpeta.grid(row=1, column=1, sticky="ew", padx=(3, 0))
        ttk.Button(bot, text="Actualizar lista", style="Sec.TButton", command=self.refrescar_entrenamientos).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        der = tk.Frame(pagina, bg=C["fondo"])
        der.grid(row=0, column=1, sticky="nsew", pady=10)
        der.rowconfigure(0, weight=1)
        der.columnconfigure(0, weight=1)
        self.sub = ttk.Notebook(der)
        self.sub.grid(row=0, column=0, sticky="nsew")
        self.visores = {}
        for clave, titulo in (("perdidas", "Pérdidas"), ("metricas", "Métricas"), ("matriz", "Matriz de confusión"), ("comparativa", "Comparativa")):
            visor = VisorImagen(self.sub, texto="Selecciona un entrenamiento")
            self.sub.add(visor, text=f"  {titulo}  ")
            self.visores[clave] = visor
        self.v_resumen = tk.StringVar(value="")
        tk.Label(der, textvariable=self.v_resumen, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 10), justify="left", anchor="w",
                 padx=12, pady=8, highlightbackground="#e5e7eb", highlightthickness=1, wraplength=640).grid(row=1, column=0, sticky="ew", pady=(8, 0))

    # ------------------------------------------------------------- pestana 3
    def _pestana_acerca(self) -> None:
        pagina = ttk.Frame(self.pestanas, style="Fondo.TFrame")
        self.pestanas.add(pagina, text="  Acerca de  ")
        tarjeta = self._tarjeta(pagina)
        tarjeta.pack(fill="both", expand=True, pady=10)
        cuerpo = tk.Frame(tarjeta, bg=C["tarjeta"])
        cuerpo.pack(fill="both", expand=True, padx=28, pady=22)

        def titulo(t): tk.Label(cuerpo, text=t, bg=C["tarjeta"], fg=C["acento"], font=(FUENTE, 12, "bold")).pack(anchor="w", pady=(14, 2))
        def texto(t): tk.Label(cuerpo, text=t, bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 10), justify="left", wraplength=1000).pack(anchor="w")

        tk.Label(cuerpo, text=f"{NOMBRE_APP}", bg=C["tarjeta"], fg=C["texto"], font=(FUENTE, 22, "bold")).pack(anchor="w")
        tk.Label(cuerpo, text=LEMA, bg=C["tarjeta"], fg=C["suave"], font=(FUENTE, 11)).pack(anchor="w")
        titulo("¿Qué hace?")
        texto("Analiza la imagen de una cámara (o un video) con un modelo YOLO entrenado con el conjunto Construction-PPE y marca "
              "con verde los cascos (helmet) y con rojo la ausencia de casco (no_helmet). Cuando una detección sin casco se mantiene "
              "varios cuadros seguidos, muestra una alerta, puede sonar y guarda una foto de evidencia.")
        titulo("Alcance y límites")
        texto("Es una herramienta de apoyo a la supervisión: muestra detecciones del modelo, no identifica personas ni sustituye al supervisor. "
              "Es un prototipo; sus métricas provienen de un conjunto de datos público y no fue validado en una obra real. "
              "No usa reconocimiento facial ni guarda datos personales.")
        titulo("Equipo")
        texto("  ·  ".join(INTEGRANTES) + f"\nAsesor: {ASESOR}\n{UNIVERSIDAD} · {FACULTAD}")
        titulo("Licencias")
        texto("Ultralytics YOLO: AGPL-3.0. Conjunto de datos Ultralytics Construction-PPE (Ultralytics team, 2026): CC BY 4.0.")
        titulo("Logo")
        texto(f"Para mostrar el logo de la universidad, guarda un archivo PNG en:  {RUTA_LOGO}")

    # ============================================================ acciones: deteccion
    def _al_cambiar_fuente(self, _e=None) -> None:
        if self.cb_fuente.get().startswith("Archivo"):
            ruta = filedialog.askopenfilename(title="Elige un video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")])
            if ruta:
                self.ruta_video = Path(ruta)
                self.cb_fuente.set(f"Video: {self.ruta_video.name}")
            else:
                self.cb_fuente.current(0)

    def _fuente_elegida(self):
        texto = self.cb_fuente.get()
        if texto.startswith("Video:") and self.ruta_video:
            return self.ruta_video
        if texto.startswith("Cámara"):
            return int(texto.split()[-1])
        return 0

    def _al_cambiar_conf(self, _v=None) -> None:
        self.l_conf.config(text=f"{self.v_conf.get():.2f}")
        self.params.confianza = round(float(self.v_conf.get()), 2)

    def _al_cambiar_imgsz(self, _e=None) -> None:
        self.params.imgsz = int(self.cb_imgsz.get())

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
        self.params.fuente = self._fuente_elegida()
        self.params.modelo = modelo
        self.params.imgsz = int(self.cb_imgsz.get())
        self._sincronizar_opciones()
        while not self.cola.empty():
            self.cola.get_nowait()
        self.v_alertas.set("0")
        self.v_tiempo.set("00:00")
        self.hilo = HiloDeteccion(self.params, self.cola)
        self.hilo.start()
        self.b_iniciar.config(state="disabled")
        self.b_detener.config(state="normal")
        self.cb_fuente.config(state="disabled")
        self.cb_modelo.config(state="disabled")
        self.var_estado.set("Iniciando…")
        self._poner_banner("INICIANDO…", C["gris"])

    def detener(self) -> None:
        if self.hilo:
            self.hilo.detener.set()
        self.b_detener.config(state="disabled")
        self.var_estado.set("Deteniendo…")

    def _al_terminar(self) -> None:
        self.hilo = None
        self.b_iniciar.config(state="normal")
        self.b_detener.config(state="disabled")
        self.cb_fuente.config(state="readonly")
        self.cb_modelo.config(state="readonly")
        self.var_estado.set("Detenido")
        self._poner_banner("SISTEMA DETENIDO", C["gris"])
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

    def _poner_banner(self, texto: str, color: str) -> None:
        self.banner.config(text=texto, bg=color)

    def _sondear_cola(self) -> None:
        """Toma el mensaje mas reciente del hilo y actualiza la ventana (siempre en el hilo principal)."""
        ultimo = None
        fin = False
        try:
            while True:
                m = self.cola.get_nowait()
                if "error" in m:
                    messagebox.showerror(NOMBRE_APP, m["error"])
                if "estado" in m:
                    self.var_estado.set(m["estado"])
                if "dispositivo" in m:
                    self.var_dispositivo.set(f"Dispositivo: {m['dispositivo']}")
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
        rgb = cv2.cvtColor(m["fotograma"], cv2.COLOR_BGR2RGB)
        self.visor.mostrar(Image.fromarray(rgb))
        self.v_casco.set(str(m["casco"]))
        self.v_sin.set(str(m["sin_casco"]))
        self.v_fps.set(f"{m['fps']:.1f}")
        self.v_ms.set(f"{m['ms']:.0f}")
        self.v_alertas.set(str(m["n_alertas"]))
        seg = int(m["transcurrido"])
        self.v_tiempo.set(f"{seg // 60:02d}:{seg % 60:02d}")
        if m["alerta"]:
            self._alerta = True
        else:
            self._alerta = False
            self._poner_banner("TODO EN ORDEN", C["verde"])

    def _parpadear(self) -> None:
        """Banner rojo intermitente mientras hay una alerta confirmada."""
        if getattr(self, "_alerta", False) and self.hilo:
            self._parpadeo = not self._parpadeo
            self._poner_banner("ALERTA: DETECCIÓN SIN CASCO", C["rojo"] if self._parpadeo else C["rojo_oscuro"])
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
        self.b_usar.config(state="disabled")
        self.b_carpeta.config(state="disabled")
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
        self.b_carpeta.config(state="normal")
        self.b_usar.config(state="normal" if e["modelo"].is_file() else "disabled")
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
            for clase, m in (r.get("helmet_y_no_helmet") or {}).items():
                if m:
                    partes.append(f"{clase}: AP50 {m['mAP50']} · precisión {m['precision']} · recall {m['recall']}")
        else:
            partes.append("Sin resumen de métricas (genera las gráficas con entrenar.py --solo-graficas).")
        return "\n".join(partes)

    def comparar(self) -> None:
        if not self.entrenamientos:
            messagebox.showinfo(NOMBRE_APP, "Aún no hay entrenamientos para comparar.")
            return
        try:
            ruta = generar_comparativa(self.entrenamientos, CARPETA_RESULTADOS / "comparativa_entrenamientos.png")
        except Exception as error:
            messagebox.showerror(NOMBRE_APP, f"No se pudo generar la comparativa: {error}")
            return
        if ruta is None:
            messagebox.showinfo(NOMBRE_APP, "Los entrenamientos no tienen datos de métricas (results.csv).")
            return
        self.visores["comparativa"].mostrar(Image.open(ruta).convert("RGB"))
        self.sub.select(self.visores["comparativa"])
        self.var_estado.set(f"Comparativa guardada en {ruta.name}")

    def usar_modelo(self) -> None:
        e = self._entrenamiento_elegido()
        if e is None or not e["modelo"].is_file():
            return
        for i, (_texto, ruta) in enumerate(self._modelos):
            if Path(ruta) == e["modelo"]:
                self.cb_modelo.current(i)
                break
        self.pestanas.select(0)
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
            self.ruta_video = Path(a.fuente)
            self.cb_fuente.set(f"Video: {self.ruta_video.name}")
        if a.pestana is not None:
            self.pestanas.select(a.pestana)
        if a.comparar:
            self.after(300, self.comparar)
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
# 6. PROGRAMA PRINCIPAL
# =============================================================================
def leer_argumentos():
    p = argparse.ArgumentParser(description=f"{NOMBRE_APP} - interfaz grafica")
    # opciones solo para pruebas automaticas
    p.add_argument("--fuente", default=None, help=argparse.SUPPRESS)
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
