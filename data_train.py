import numpy as np                      # NumPy für numerische Berechnungen und Arrays
import tensorflow as tf                 # TensorFlow für Machine Learning
import matplotlib.pyplot as plt         # Matplotlib zum Plotten von Graphen

# =============================
# 1. Daten laden
# =============================
x = np.load("X_data.npy")               # Lädt die Eingabedaten (Bilder) aus einer .npy Datei
y = np.load("Y_data.npy")               # Lädt die zugehörigen Labels (Buchstaben-Klassen)

print("Original Shape:", x.shape)       # Gibt die ursprüngliche Form der Bilddaten aus

# Flatten
x = x.reshape(-1, 32, 32, 1).astype("float32") # Wandelt jedes 32x32 Bild in ein 4D-Array um (N,32,32,1) für CNNs und setzt Datentyp auf float32

# Sicherheit: nochmal normalisieren (falls nötig)
x = x / np.max(x)                       # Skaliert alle Pixelwerte auf den Bereich 0–1

# Zufällig mischen
indices = np.random.permutation(len(x)) # Erstellt zufällige Index-Reihenfolge
x = x[indices]                          # Mischt die Eingabedaten
y = y[indices]                          # Mischt die Labels in derselben Reihenfolge

# 90 / 10 Split
split_index = int(len(x) * 0.9)          # Berechnet die Grenze für 90% Trainingsdaten

x_train = x[:split_index]               # Erste 90% als Trainingsdaten
x_test = x[split_index:]                # Letzte 10% als Testdaten

y_train = y[:split_index]               # Trainings-Labels
y_test = y[split_index:]                # Test-Labels

print("Trainingsdaten:", x_train.shape) # Gibt Shape der Trainingsdaten aus
print("Testdaten:", x_test.shape)       # Gibt Shape der Testdaten aus

# =============================
# 2. Modell (stärkeres Feedforward)
# =============================
model = tf.keras.Sequential([ 

    tf.keras.layers.Input(shape=(32, 32, 1)), # Eingabe-Schicht für 32x32 Graustufenbilder

    # Block 1
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'), # Erste Convolutional-Schicht mit 32 Filtern, 3x3 Kernel, ReLU-Aktivierung, Padding 'same' für gleiche Ausgabegröße
    tf.keras.layers.BatchNormalization(), # Normalisiert die Ausgaben der vorherigen Schicht → stabileres Training
    tf.keras.layers.MaxPooling2D((2,2)), # Max-Pooling-Schicht mit 2x2 Pooling-Fenster → reduziert die räumlichen Dimensionen um die Hälfte

    # Block 2
    tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'), # Zweite Convolutional-Schicht mit 64 Filtern
    tf.keras.layers.BatchNormalization(), # Wieder Normalisierung
    tf.keras.layers.MaxPooling2D((2,2)), # Wieder Max-Pooling

    # Block 3
    tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'), # Dritte Convolutional-Schicht mit 128 Filtern
    tf.keras.layers.BatchNormalization(), # Wieder Normalisierung
    tf.keras.layers.MaxPooling2D((2,2)), # Wieder Max-Pooling

    # Übergang zu Dense
    tf.keras.layers.Flatten(), # Flacht die 3D-Ausgabe der Convolutional-Schichten in einen 1D-Vektor um

    tf.keras.layers.Dense(128, activation='relu'), # Erste Dense-Schicht mit 128 Neuronen und ReLU-Aktivierung
    tf.keras.layers.Dropout(0.4),     # Deaktiviert zufällig 40% der Neuronen → reduziert Overfitting

    tf.keras.layers.Dense(26, activation='softmax') # Output-Schicht mit 26 Neuronen (für 26 Buchstaben), Softmax für Wahrscheinlichkeiten
])

# =============================
# 3. Kompilieren
# =============================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),  
    # Adam-Optimierer mit Lernrate 0.0005 (etwas niedriger für CNNs)

    loss='sparse_categorical_crossentropy',  
    # Verlustfunktion für Mehrklassen-Klassifikation mit Integer-Labels

    metrics=['accuracy']                
    # Bewertungsmetrik: Genauigkeit
)

# =============================
# 4. Training
# =============================
history = model.fit(
    x_train,                            # Trainings-Eingabedaten
    y_train,                            # Trainings-Labels
    epochs=10,                          # 40 Trainingsdurchläufe
    batch_size=64,                     # 64 Samples pro Trainingsschritt
    validation_data=(x_test, y_test)    # Testdaten zur Validierung nach jeder Epoche
)

# =============================
# 5. Testen
# =============================
test_loss, test_acc = model.evaluate(x_test, y_test)  
# Bewertet das fertige Modell auf den Testdaten

print("\nTest Accuracy:", test_acc)     # Gibt die finale Test-Genauigkeit aus

# =============================
# 6. Speichern
# =============================
model.save("buchstaben_model.keras")    # Speichert das trainierte Modell als Datei
print("Modell gespeichert.")            # Bestätigungsmeldung

# =============================
# 7. Plot
# =============================
plt.plot(history.history['accuracy'])       # Plottet Trainings-Accuracy
plt.plot(history.history['val_accuracy'])   # Plottet Validierungs-Accuracy
plt.xlabel('Epoch')                         # Beschriftung X-Achse
plt.ylabel('Accuracy')                      # Beschriftung Y-Achse
plt.legend(['Train', 'Test'])               # Legende hinzufügen
plt.show()                                  # Zeigt den Plot an