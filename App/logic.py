import cv2 as cv
import os
import imutils

import cv2 as cv
import os
import imutils
import numpy as np

base_dir = os.path.dirname(__file__)
entrenamiento_dir = os.path.abspath(os.path.join(base_dir))
haarcascades_dir = os.path.join(entrenamiento_dir, "data", "haarcascades")

clasificadores_frontal = {
    "frontal":     cv.CascadeClassifier(os.path.join(haarcascades_dir, "haarcascade_frontalface_default.xml")),
    "frontal_alt": cv.CascadeClassifier(os.path.join(haarcascades_dir, "haarcascade_frontalface_alt2.xml")),
}
clasificador_perfil = cv.CascadeClassifier(os.path.join(haarcascades_dir, "haarcascade_profileface.xml"))

SESIONES = [
    {
        "nombre":      "Frontal sin accesorios",
        "instruccion": "Retira lentes, audifonos y gorras. Mira directo a la camara.",
        "fotos":       150,
        "modo":        "frontal",
        "accesorios":  True
    },
    {
        "nombre":      "Frontal con accesorios",
        "instruccion": "Si usas lentes o audifonos, ponlos ahora. Mira directo a la camara.",
        "fotos":       100,
        "modo":        "frontal",
        "accesorios":  False
    },
    {
        "nombre":      "Semicara izquierda",
        "instruccion": "Gira la cabeza 15-30 grados a la IZQUIERDA. Movimiento suave.",
        "fotos":       100,
        "modo":        "semi",
        "accesorios":  False
    },
    {
        "nombre":      "Semicara derecha",
        "instruccion": "Gira la cabeza 15-30 grados a la DERECHA. Movimiento suave.",
        "fotos":       100,
        "modo":        "semi",
        "accesorios":  False
    },
    {
        "nombre":      "Perfil izquierdo",
        "instruccion": "Gira la cabeza 90 grados a la IZQUIERDA. Muevete despacio.",
        "fotos":       80,
        "modo":        "perfil_izq",
        "accesorios":  False
    },
    {
        "nombre":      "Perfil derecho",
        "instruccion": "Gira la cabeza 90 grados a la DERECHA. Muevete despacio.",
        "fotos":       80,
        "modo":        "perfil_der",
        "accesorios":  False
    },
    {
        "nombre":      "Barbilla arriba",
        "instruccion": "Inclina la barbilla hacia ARRIBA.",
        "fotos":       80,
        "modo":        "frontal",
        "accesorios":  False
    },
    {
        "nombre":      "Barbilla abajo",
        "instruccion": "Inclina la barbilla hacia ABAJO.",
        "fotos":       80,
        "modo":        "frontal",
        "accesorios":  False
    },
    {
        "nombre":      "Variacion luz",
        "instruccion": "Frontal - muevete o cambia la iluminacion.",
        "fotos":       80,
        "modo":        "frontal",
        "accesorios":  False
    },
]

def detectar_caras(grises, modo):
    """Usa distintos clasificadores y parámetros según el ángulo de la pose"""
    todas = []

    if modo == "frontal":
        # Frontal estándar - parámetros normales
        for clf in clasificadores_frontal.values():
            caras = clf.detectMultiScale(grises, 1.3, 5, minSize=(60, 60))
            if len(caras) > 0:
                todas.extend(caras)

    elif modo == "semi":
        # Semicara - más tolerante para detectar giros leves
        for clf in clasificadores_frontal.values():
            caras = clf.detectMultiScale(grises, 1.1, 3, minSize=(50, 50))
            if len(caras) > 0:
                todas.extend(caras)
        # También apoya con perfil por si el giro es mayor
        caras = clasificador_perfil.detectMultiScale(grises, 1.1, 3, minSize=(50, 50))
        if len(caras) > 0:
            todas.extend(caras)

    elif modo == "perfil_izq":
        # Perfil izquierdo - solo clasificador de perfil
        caras = clasificador_perfil.detectMultiScale(grises, 1.1, 3, minSize=(40, 40))
        if len(caras) > 0:
            todas.extend(caras)

    elif modo == "perfil_der":
        # Perfil derecho - espejamos la imagen para que el clasificador lo detecte
        grises_espejo = cv.flip(grises, 1)
        caras = clasificador_perfil.detectMultiScale(grises_espejo, 1.1, 3, minSize=(40, 40))
        if len(caras) > 0:
            # Revertimos coordenadas x al espacio original
            h, w = grises.shape
            caras_revertidas = []
            for (x, y, z1, z2) in caras:
                x_orig = w - x - z1
                caras_revertidas.append((x_orig, y, z1, z2))
            todas.extend(caras_revertidas)

    return todas

def pantalla_bienvenida():
    """Pantalla inicial con instrucciones generales sobre accesorios"""
    pantalla = 255 * np.ones((480, 640, 3), dtype=np.uint8)

    cv.putText(pantalla, "ANTES DE COMENZAR",
               (140, 60), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 200), 3, cv.LINE_AA)

    instrucciones = [
        "Se capturaran 9 sesiones de poses.",
        "",
        "La primera sesion sera SIN accesorios:",
        "  - Retira tus lentes",
        "  - Retira audifonos o diademas",
        "  - Retira gorras o sombreros",
        "",
        "La segunda sesion sera CON accesorios",
        "si los usas normalmente.",
    ]

    y = 120
    for linea in instrucciones:
        cv.putText(pantalla, linea, (40, y), cv.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv.LINE_AA)
        y += 35

    cv.putText(pantalla, "Presiona ESPACIO para comenzar",
               (100, 450), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2, cv.LINE_AA)
    cv.imshow("Captura de fotos", pantalla)

    while True:
        if cv.waitKey(0) == ord(" "):
            return

def pantalla_instruccion(sesion, total_sesiones, numero_sesion):
    pantalla = 255 * np.ones((480, 640, 3), dtype=np.uint8)

    cv.putText(pantalla, "SESION {}/{}".format(numero_sesion, total_sesiones),
               (180, 70), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 120, 255), 3, cv.LINE_AA)
    cv.putText(pantalla, sesion["nombre"],
               (50, 150), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv.LINE_AA)

    # Aviso de accesorios
    if sesion["accesorios"]:
        cv.putText(pantalla, "!! Retira lentes, audifonos y gorras !!",
                   (50, 200), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2, cv.LINE_AA)

    # Instrucción dividida en líneas
    palabras = sesion["instruccion"].split(" ")
    linea = ""
    y = 260
    for palabra in palabras:
        if len(linea + palabra) > 38:
            cv.putText(pantalla, linea, (50, y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv.LINE_AA)
            y += 35
            linea = palabra + " "
        else:
            linea += palabra + " "
    cv.putText(pantalla, linea, (50, y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv.LINE_AA)

    cv.putText(pantalla, "Fotos a capturar: {}".format(sesion["fotos"]),
               (50, 370), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 150, 0), 2, cv.LINE_AA)
    cv.putText(pantalla, "ESPACIO para iniciar  |  Q para saltar sesion",
               (30, 440), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2, cv.LINE_AA)
    cv.imshow("Captura de fotos", pantalla)

    while True:
        tecla = cv.waitKey(0)
        if tecla == ord(" "):
            return True
        if tecla == ord("q"):
            return False

def pantalla_fin_captura(id_global, ruta_persona):
    """Pantalla de resumen al terminar"""
    pantalla = 255 * np.ones((480, 640, 3), dtype=np.uint8)
    cv.putText(pantalla, "CAPTURA FINALIZADA",
               (120, 100), cv.FONT_HERSHEY_SIMPLEX, 1.1, (0, 150, 0), 3, cv.LINE_AA)
    cv.putText(pantalla, "Total de imagenes: {}".format(id_global),
               (150, 200), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv.LINE_AA)
    cv.putText(pantalla, "Carpeta:",
               (150, 260), cv.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 1, cv.LINE_AA)
    cv.putText(pantalla, os.path.basename(ruta_persona),
               (150, 300), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 200), 2, cv.LINE_AA)
    cv.putText(pantalla, "Presiona ESPACIO para entrenar el modelo",
               (50, 400), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2, cv.LINE_AA)
    cv.imshow("Captura de fotos", pantalla)

    while True:
        if cv.waitKey(0) == ord(" "):
            return

def iniciar(nombre):
    ruta_persona = os.path.join(entrenamiento_dir, "data_photos", nombre)
    if not os.path.exists(ruta_persona):
        os.makedirs(ruta_persona)

    pantalla_bienvenida()

    camara = cv.VideoCapture(0)
    id_global = 0

    for i, sesion in enumerate(SESIONES):
        continuar = pantalla_instruccion(sesion, len(SESIONES), i + 1)
        if not continuar:
            print("Sesion {} omitida.".format(sesion["nombre"]))
            continue  # salta la sesión pero NO termina el programa

        id_sesion = 0
        print("\nIniciando sesion: {} ({} fotos)".format(sesion["nombre"], sesion["fotos"]))

        while id_sesion < sesion["fotos"]:
            respuesta, captura = camara.read()
            if not respuesta:
                break

            captura = imutils.resize(captura, width=640)
            grises = cv.cvtColor(captura, cv.COLOR_BGR2GRAY)
            id_captura = grises.copy()

            cara = detectar_caras(grises, sesion["modo"])

            for (x, y, z1, z2) in cara:
                cv.rectangle(captura, (x, y), (x+z1, y+z2), (255, 0, 0), 2)
                rostro = id_captura[y:y+z2, x:x+z1]
                if rostro.size == 0:
                    continue
                rostro = cv.resize(rostro, (160, 160), interpolation=cv.INTER_CUBIC)

                cv.imwrite(os.path.join(ruta_persona, "img_{}.jpg".format(id_global)), rostro)
                id_global += 1
                id_sesion += 1
                cv.imwrite(os.path.join(ruta_persona, "img_{}.jpg".format(id_global)), cv.equalizeHist(rostro))
                id_global += 1
                cv.imwrite(os.path.join(ruta_persona, "img_{}.jpg".format(id_global)), cv.flip(rostro, 1))
                id_global += 1

            cv.putText(captura, sesion["nombre"], (10, 25), 1, 1.2, (0, 255, 255), 2, cv.LINE_AA)
            cv.putText(captura, "Fotos: {}/{}".format(id_sesion, sesion["fotos"]),
                       (10, 55), 1, 1.2, (0, 255, 0), 2, cv.LINE_AA)
            cv.putText(captura, "Q para saltar sesion",
                       (10, captura.shape[0] - 10), 1, 1.0, (0, 0, 255), 2, cv.LINE_AA)
            cv.imshow("Captura de fotos", captura)

            if cv.waitKey(1) == ord("q"):
                print("Sesion {} omitida.".format(sesion["nombre"]))
                break

        print("Sesion {} completada. Fotos totales: {}".format(sesion["nombre"], id_global))

    camara.release()

    # Pantalla de resumen antes de entrenar
    pantalla_fin_captura(id_global, ruta_persona)
    cv.destroyAllWindows()

    print("\nCaptura finalizada. Total: {}".format(id_global))

    # ── Continúa automáticamente al entrenamiento ──
    print("\nIniciando entrenamiento automaticamente...")
    from Entrenamiento import training
    training.iniciar()

    # ── Continúa automáticamente al reconocimiento ──
    print("\nIniciando reconocimiento en vivo...")
    from App import logic
    logic.iniciar()

if __name__ == "__main__":
    nombre = input("Ingresa el nombre de la persona: ").strip() or "persona_sin_nombre"
    iniciar(nombre)