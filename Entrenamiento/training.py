import cv2 as cv
import os
import numpy as np
import time

base_dir = os.path.dirname(__file__)
ruta = base_dir + "/data_photos/"
listaData = os.listdir(ruta)

labels = []
rostros = []
id = 0
tiempo_i = time.time()

for fila in listaData:
    ruta_completa = ruta + "/" + fila
    for archivo in os.listdir(ruta_completa):
        print("Imagen en entrenamiento: ", fila + "/" + archivo)

        imagen = cv.imread(ruta_completa + "/" + archivo, 0)

        # Ecualizar histograma para normalizar iluminación
        imagen = cv.equalizeHist(imagen)

        rostros.append(imagen)
        labels.append(id)

    id += 1
    print("\nTiempo de lectura: ", time.time() - tiempo_i, "segundos")

# LBPH es más robusto que EigenFaces para variaciones de luz y ángulo
entrenamieno_modelo = cv.face.LBPHFaceRecognizer_create()
print("Entrenamiento iniciado. . . Por favor espere. . .")
entrenamieno_modelo.train(rostros, np.array(labels))

tiempo_final = time.time()
print("Tiempo de entrenamiento: ", tiempo_final - tiempo_i, "segundos")

entrenamieno_modelo.write(os.path.join(base_dir, "Entrenamiento_LBPH.xml"))
print("Entrenamiento finalizado. Modelo guardado como Entrenamiento_LBPH.xml")