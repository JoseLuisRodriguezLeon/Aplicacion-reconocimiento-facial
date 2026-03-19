import cv2 as cv
import os
import imutils
import numpy as np

base_dir = os.path.dirname(__file__)
entrenamiento_dir = os.path.abspath(os.path.join(base_dir))
haarcascades_dir = os.path.join(entrenamiento_dir, "data", "haarcascades")

clasificadores = {
    "frontal":     cv.CascadeClassifier(os.path.join(haarcascades_dir, "haarcascade_frontalface_default.xml")),
    "perfil":      cv.CascadeClassifier(os.path.join(haarcascades_dir, "haarcascade_profileface.xml")),
    "frontal_alt": cv.CascadeClassifier(os.path.join(haarcascades_dir, "haarcascade_frontalface_alt2.xml")),
}

SESIONES = [
    {"nombre": "Frontal",            "instruccion": "Mira directo a la camara",                   "fotos": 150},
    {"nombre": "Semicara izquierda", "instruccion": "Gira la cabeza 15-30 grados a la IZQUIERDA", "fotos": 100},
    {"nombre": "Semicara derecha",   "instruccion": "Gira la cabeza 15-30 grados a la DERECHA",   "fotos": 100},
    {"nombre": "Perfil izquierdo",   "instruccion": "Gira la cabeza 90 grados a la IZQUIERDA",    "fotos": 80},
    {"nombre": "Perfil derecho",     "instruccion": "Gira la cabeza 90 grados a la DERECHA",      "fotos": 80},
    {"nombre": "Barbilla arriba",    "instruccion": "Inclina la barbilla hacia ARRIBA",            "fotos": 80},
    {"nombre": "Barbilla abajo",     "instruccion": "Inclina la barbilla hacia ABAJO",             "fotos": 80},
    {"nombre": "Variacion luz",      "instruccion": "Frontal - muevete o cambia la iluminacion",  "fotos": 80},
]

def detectar_caras(grises):
    todas_las_caras = []
    for clasificador in clasificadores.values():
        caras = clasificador.detectMultiScale(grises, 1.3, 5)
        if len(caras) > 0:
            todas_las_caras.extend(caras)
    return todas_las_caras

def pantalla_instruccion(sesion, total_sesiones, numero_sesion):
    pantalla = 255 * np.ones((480, 640, 3), dtype=np.uint8)
    cv.putText(pantalla, "SESION {}/{}".format(numero_sesion, total_sesiones),
               (180, 80), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 120, 255), 3, cv.LINE_AA)
    cv.putText(pantalla, sesion["nombre"],
               (50, 170), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv.LINE_AA)

    palabras = sesion["instruccion"].split(" ")
    linea = ""
    y = 250
    for palabra in palabras:
        if len(linea + palabra) > 35:
            cv.putText(pantalla, linea, (50, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2, cv.LINE_AA)
            y += 40
            linea = palabra + " "
        else:
            linea += palabra + " "
    cv.putText(pantalla, linea, (50, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2, cv.LINE_AA)
    cv.putText(pantalla, "Fotos a capturar: {}".format(sesion["fotos"]),
               (50, 380), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 150, 0), 2, cv.LINE_AA)
    cv.putText(pantalla, "Presiona ESPACIO para iniciar o Q para salir",
               (30, 440), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2, cv.LINE_AA)
    cv.imshow("Captura de fotos", pantalla)

    while True:
        tecla = cv.waitKey(0)
        if tecla == ord(" "):
            return True
        if tecla == ord("q"):
            return False

def iniciar(nombre):
    ruta_persona = os.path.join(entrenamiento_dir, "data_photos", nombre)
    if not os.path.exists(ruta_persona):
        os.makedirs(ruta_persona)

    camara = cv.VideoCapture(0)
    id_global = 0

    for i, sesion in enumerate(SESIONES):
        continuar = pantalla_instruccion(sesion, len(SESIONES), i + 1)
        if not continuar:
            print("Captura cancelada por el usuario.")
            break

        id_sesion = 0
        print("\nIniciando sesion: {} ({} fotos)".format(sesion["nombre"], sesion["fotos"]))

        while id_sesion < sesion["fotos"]:
            respuesta, captura = camara.read()
            if not respuesta:
                break

            captura = imutils.resize(captura, width=640)
            grises = cv.cvtColor(captura, cv.COLOR_BGR2GRAY)
            id_captura = grises.copy()
            cara = detectar_caras(grises)

            for (x, y, z1, z2) in cara:
                cv.rectangle(captura, (x, y), (x+z1, y+z2), (255, 0, 0), 2)
                rostro = id_captura[y:y+z2, x:x+z1]
                rostro = cv.resize(rostro, (160, 160), interpolation=cv.INTER_CUBIC)

                cv.imwrite(os.path.join(ruta_persona, "img_{}.jpg".format(id_global)), rostro)
                id_global += 1
                id_sesion += 1
                cv.imwrite(os.path.join(ruta_persona, "img_{}.jpg".format(id_global)), cv.equalizeHist(rostro))
                id_global += 1
                cv.imwrite(os.path.join(ruta_persona, "img_{}.jpg".format(id_global)), cv.flip(rostro, 1))
                id_global += 1

            cv.putText(captura, sesion["nombre"], (10, 25), 1, 1.3, (0, 255, 255), 2, cv.LINE_AA)
            cv.putText(captura, "Fotos: {}/{}".format(id_sesion, sesion["fotos"]),
                       (10, 55), 1, 1.3, (0, 255, 0), 2, cv.LINE_AA)
            cv.putText(captura, "Q para saltar sesion",
                       (10, captura.shape[0] - 10), 1, 1.1, (0, 0, 255), 2, cv.LINE_AA)
            cv.imshow("Captura de fotos", captura)

            if cv.waitKey(1) == ord("q"):
                print("Sesion {} omitida.".format(sesion["nombre"]))
                break

        print("Sesion {} completada. Fotos totales: {}".format(sesion["nombre"], id_global))

    camara.release()
    cv.destroyAllWindows()
    print("\nCaptura finalizada. Total de imagenes guardadas: {}".format(id_global))
    print("Carpeta: {}".format(ruta_persona))

if __name__ == "__main__":
    nombre = input("Ingresa el nombre de la persona: ").strip() or "persona_sin_nombre"
    iniciar(nombre)