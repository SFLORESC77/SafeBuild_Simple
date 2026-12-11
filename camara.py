"""
camara.py - Detecta casco (helmet) y sin casco (no_helmet) en vivo con la camara de la laptop.

USO (desde la terminal de VS Code, con el entorno activado):
    python camara.py                       # camara 0 (la integrada casi siempre es la 0)
    python camara.py --camara 1            # otra camara
    python camara.py --fuente video.mp4    # probar con un video en vez de la camara
    python camara.py --imgsz 320           # mas rapido si va lento (320, 416, 640)

TECLAS:  Q = salir     S = guardar captura en la carpeta capturas/

ESTRUCTURA DEL ARCHIVO (para encontrar y cambiar cosas facilmente):
    1. CONFIGURACION       -> numeros, colores y rutas que puedes cambiar
    2. MODELO              -> carga los pesos y busca las clases por NOMBRE
    3. FUENTE DE VIDEO     -> abre la camara (o un video)
    4. DETECCION           -> pasa un fotograma por YOLO y devuelve una lista de detecciones
    5. DIBUJO              -> cajas, textos y panel de informacion
    6. PROGRAMA PRINCIPAL  -> el bucle: leer -> detectar -> dibujar -> mostrar
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

# =============================================================================
# 1. CONFIGURACION  (edita aqui)
# =============================================================================
CARPETA = Path(__file__).resolve().parent
RUTA_MODELO = CARPETA / "modelos" / "best.pt"   # se crea con: python entrenar.py
CARPETA_CAPTURAS = CARPETA / "capturas"

CAMARA = 0              # 0 = camara integrada; prueba 1 o 2 si tienes otras
ANCHO, ALTO = 640, 480  # resolucion pedida a la camara
IMGSZ = 320             # tamano de inferencia: menor = mas FPS, mayor = mas preciso (320, 416, 640)
CONFIANZA = 0.35        # solo muestra detecciones con al menos este valor (0 a 1)

CLASE_CASCO = "helmet"          # nombres EXACTOS de las clases del modelo
CLASE_SIN_CASCO = "no_helmet"
COLOR_CASCO = (60, 200, 60)      # verde (formato BGR de OpenCV)
COLOR_SIN_CASCO = (50, 50, 235)  # rojo
COLOR_PANEL = (40, 36, 32)
NOMBRE_VENTANA = "SafeBuild AI - Deteccion de casco"


# =============================================================================
# 2. MODELO
# =============================================================================
def cargar_modelo(ruta: Path):
    """Carga YOLO y devuelve (modelo, ids_de_clases_a_detectar). Las clases se buscan por nombre."""
    if not ruta.is_file():
        sys.exit(f"\nERROR: no se encontro el modelo: {ruta}\n"
                 "  -> Primero entrena: python entrenar.py\n"
                 "  -> O copia tu archivo best.pt dentro de la carpeta modelos/")
    from ultralytics import YOLO
    modelo = YOLO(str(ruta))
    por_nombre = {nombre: idx for idx, nombre in modelo.names.items()}
    faltan = [c for c in (CLASE_CASCO, CLASE_SIN_CASCO) if c not in por_nombre]
    if faltan:
        sys.exit(f"\nERROR: el modelo no tiene las clases {faltan}.\n"
                 f"  El modelo tiene {len(por_nombre)} clases, por ejemplo: {sorted(por_nombre)[:8]}\n"
                 "  -> Usa un modelo entrenado con el dataset Construction-PPE (python entrenar.py).")
    return modelo, [por_nombre[CLASE_CASCO], por_nombre[CLASE_SIN_CASCO]]


# =============================================================================
# 3. FUENTE DE VIDEO
# =============================================================================
def abrir_fuente(fuente):
    """Abre la camara (numero) o un video (ruta). Devuelve un cv2.VideoCapture o termina con un mensaje claro."""
    if isinstance(fuente, int):
        # En Windows, CAP_DSHOW suele abrir mas rapido; si falla se prueba el metodo por defecto
        intentos = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in intentos:
            cap = cv2.VideoCapture(fuente, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO)
                return cap
            cap.release()
        sys.exit(f"\nERROR: no se pudo abrir la camara {fuente}.\n"
                 "  -> Cierra Teams, Zoom u otra app que use la camara.\n"
                 "  -> Prueba otro numero:  python camara.py --camara 1\n"
                 "  -> Windows: Configuracion > Privacidad > Camara > permitir aplicaciones de escritorio.")
    if not Path(fuente).is_file():
        sys.exit(f"\nERROR: no existe el video: {fuente}")
    cap = cv2.VideoCapture(str(fuente))
    if not cap.isOpened():
        sys.exit(f"\nERROR: OpenCV no pudo abrir el video: {fuente} (prueba con un MP4).")
    return cap


# =============================================================================
# 4. DETECCION
# =============================================================================
def detectar(modelo, fotograma, ids_clases, imgsz, confianza):
    """Devuelve (lista_de_detecciones, milisegundos_de_inferencia).
    Cada deteccion es un diccionario: {"clase", "confianza", "caja": (x1, y1, x2, y2)}.
    Aqui puedes agregar logica extra (por ejemplo contar, filtrar por tamano, guardar en un archivo...)."""
    resultado = modelo.predict(fotograma, imgsz=imgsz, conf=confianza, classes=ids_clases, verbose=False)[0]
    detecciones = []
    for caja in resultado.boxes:
        x1, y1, x2, y2 = (int(v) for v in caja.xyxy[0].tolist())
        detecciones.append({"clase": modelo.names[int(caja.cls[0])],
                            "confianza": float(caja.conf[0]),
                            "caja": (x1, y1, x2, y2)})
    return detecciones, float(resultado.speed.get("inference", 0.0))


# =============================================================================
# 5. DIBUJO  (cv2.putText solo dibuja letras sin tilde)
# =============================================================================
def color_de(clase: str):
    return COLOR_CASCO if clase == CLASE_CASCO else COLOR_SIN_CASCO


def dibujar_detecciones(fotograma, detecciones) -> None:
    """Dibuja una caja por deteccion: verde = helmet, rojo = no_helmet, con clase y porcentaje."""
    for det in detecciones:
        x1, y1, x2, y2 = det["caja"]
        color = color_de(det["clase"])
        cv2.rectangle(fotograma, (x1, y1), (x2, y2), color, 2)
        texto = f"{det['clase']} {det['confianza'] * 100:.0f}%"
        (ancho, alto), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        arriba = max(0, y1 - alto - base - 4)
        cv2.rectangle(fotograma, (x1, arriba), (x1 + ancho + 6, arriba + alto + base + 4), color, -1)
        cv2.putText(fotograma, texto, (x1 + 3, arriba + alto + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)


def dibujar_panel(fotograma, n_casco, n_sin_casco, fps, ms) -> None:
    """Barra superior con los conteos del fotograma actual, FPS y tiempo de inferencia."""
    ancho = fotograma.shape[1]
    cv2.rectangle(fotograma, (0, 0), (ancho, 30), COLOR_PANEL, -1)
    partes = [(f"{CLASE_CASCO}: {n_casco}", COLOR_CASCO), (f"{CLASE_SIN_CASCO}: {n_sin_casco}", COLOR_SIN_CASCO),
              (f"FPS: {fps:.1f}", (235, 235, 235)), (f"Inferencia: {ms:.0f} ms", (235, 235, 235))]
    x = 10
    for texto, color in partes:
        cv2.putText(fotograma, texto, (x, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        x += cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 22
    cv2.putText(fotograma, "Q: salir  S: captura", (10, fotograma.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)


def guardar_captura(fotograma) -> Path:
    CARPETA_CAPTURAS.mkdir(exist_ok=True)
    ruta = CARPETA_CAPTURAS / f"captura_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imencode(".png", fotograma)[1].tofile(str(ruta))  # funciona aunque la ruta tenga tildes
    return ruta


# =============================================================================
# 6. PROGRAMA PRINCIPAL
# =============================================================================
def leer_argumentos():
    p = argparse.ArgumentParser(description="Deteccion de casco en vivo con YOLO.")
    p.add_argument("--camara", type=int, default=CAMARA, help="Numero de camara (0, 1, 2...).")
    p.add_argument("--fuente", default=None, help="Ruta de un video (en vez de la camara).")
    p.add_argument("--modelo", default=str(RUTA_MODELO), help="Ruta del archivo .pt.")
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--conf", type=float, default=CONFIANZA)
    p.add_argument("--sin-ventana", action="store_true", help="No abre ventana (solo para pruebas).")
    p.add_argument("--max-frames", type=int, default=None, help="Termina tras N fotogramas (solo para pruebas).")
    return p.parse_args()


def main() -> None:
    args = leer_argumentos()
    modelo, ids_clases = cargar_modelo(Path(args.modelo))
    fuente = args.fuente if args.fuente else args.camara
    cap = abrir_fuente(fuente)
    mostrar = not args.sin_ventana
    print(f"Fuente: {'video ' + str(fuente) if args.fuente else 'camara ' + str(fuente)} | imgsz={args.imgsz} | "
          f"confianza={args.conf} | {'Q para salir' if mostrar else 'Ctrl+C para salir'}")

    fps, n_fotogramas, fallos = 0.0, 0, 0
    try:
        while True:
            t0 = time.perf_counter()
            ok, fotograma = cap.read()
            if not ok:
                if args.fuente:      # el video termino
                    break
                fallos += 1          # la camara dejo de responder (desconectada u ocupada)
                if fallos >= 30:
                    print("\nERROR: la camara dejo de enviar imagen. Revisa que siga conectada.")
                    break
                time.sleep(0.03)
                continue
            fallos = 0

            detecciones, ms = detectar(modelo, fotograma, ids_clases, args.imgsz, args.conf)
            n_casco = sum(d["clase"] == CLASE_CASCO for d in detecciones)
            n_sin_casco = sum(d["clase"] == CLASE_SIN_CASCO for d in detecciones)
            dibujar_detecciones(fotograma, detecciones)
            dibujar_panel(fotograma, n_casco, n_sin_casco, fps, ms)

            if mostrar:
                cv2.imshow(NOMBRE_VENTANA, fotograma)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if tecla in (ord("s"), ord("S")):
                    print(f"Captura guardada: {guardar_captura(fotograma)}")

            n_fotogramas += 1
            instante = 1.0 / max(time.perf_counter() - t0, 1e-6)
            fps = instante if fps == 0 else 0.9 * fps + 0.1 * instante   # FPS suavizado
            if args.max_frames and n_fotogramas >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    finally:
        cap.release()
        if mostrar:
            cv2.destroyAllWindows()
    print(f"Terminado. Fotogramas procesados: {n_fotogramas} | FPS promedio final: {fps:.1f}")


if __name__ == "__main__":
    main()
