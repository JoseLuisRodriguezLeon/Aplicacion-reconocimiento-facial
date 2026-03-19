from App import view as vw

print("Archivo cargado:", vw.__file__)
print("Contenido del módulo:", dir(vw))

def main():
    vw.main()

main()