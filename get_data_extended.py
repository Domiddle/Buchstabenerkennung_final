import os                      # Modul für Dateisystem-Zugriffe (Ordner, Dateien)
import cv2                     # OpenCV für Bildverarbeitung
import numpy as np             # NumPy für Arrays und mathematische Operationen

DATA_PATH = ".venv/Buchstabenerkennung" # Hauptordner mit A-Z Unterordnern
IMG_SIZE = 32                  # Zielgröße der Bilder (32x32 Pixel)

images = []                    # Liste zur Speicherung aller Bilddaten
labels = []                    # Liste zur Speicherung der zugehörigen Labels

# Alphabet-Ordner laden (A-Z)
alphabet = sorted(os.listdir(DATA_PATH))  # Liest alle Unterordner im Dataset und sortiert sie alphabetisch

for label_index, letter in enumerate(alphabet):  # Jeder Buchstabe bekommt automatisch eine Zahl (0–25)
    folder = os.path.join(DATA_PATH, letter)     # Pfad zum jeweiligen Buchstaben-Ordner erzeugen

    # Sicherstellen, dass es ein Ordner ist
    if not os.path.isdir(folder):                # Falls es keine Ordner sind (z. B. versteckte Dateien)
        continue                                 # überspringen

    for filename in os.listdir(folder):          # Alle Dateien im Buchstaben-Ordner durchgehen

        # Nur Bilddateien zulassen
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue                              # Nicht-Bilddateien überspringen

        filepath = os.path.join(folder, filename) # Vollständigen Pfad zur Bilddatei erzeugen

        image = cv2.imread(filepath)              # Bild einlesen (standardmäßig als Farbbild)

        if image is None:                         # Falls das Bild nicht geladen werden konnte
            print("Fehler beim Laden:", filepath)
            continue

        # Falls Farbbild → Graustufen
        if len(image.shape) == 3:                 # Wenn Bild 3 Dimensionen hat (RGB)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Umwandlung in Graustufen

        # Falls Größe nicht exakt 32x32 → korrigieren
        if image.shape != (IMG_SIZE, IMG_SIZE):   # Falls Bild nicht exakt 32x32 ist
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))  # Skalieren auf 32x32

        # Normieren auf 0–1
        image = image / 255.0                     # Pixelwerte von 0–255 auf 0–1 skalieren

        images.append(image)                      # Bild zum Datensatz hinzufügen
        labels.append(label_index)                # Entsprechendes numerisches Label speichern

# In NumPy-Arrays umwandeln
X = np.array(images, dtype=np.float32)            # Bildliste in 3D-Array (N,32,32) umwandeln
y = np.array(labels, dtype=np.int32)              # Label-Liste in 1D-Array (N,) umwandeln

# Speichern
np.save("X_data.npy", X)                          # Bilddaten als NumPy-Datei speichern
np.save("Y_data.npy", y)                          # Labels als NumPy-Datei speichern

print("Datensatz erfolgreich gespeichert.")       # Bestätigung ausgeben
print("Shape X:", X.shape)                        # Dimension des Bildarrays anzeigen
print("Shape y:", y.shape)                        # Dimension des Labelarrays anzeigen
print("Min/Max Werte:", X.min(), X.max())         # Kontrolle, ob Normierung korrekt ist (0–1)