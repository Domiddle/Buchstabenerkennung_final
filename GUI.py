import tkinter as tk
from tkinter import messagebox
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Konstanten
CANVAS_SIZE = 280          # Grösse der Zeichenfläche (Pixel)
BRUSH_SIZE = 12            # Dicke des Pinsels
IMG_SIZE = 32              # Eingabegrösse des Modells
CLASSES = [chr(i) for i in range(65, 91)]  # A–Z

class DrawingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Buchstabenerkennung – Zeichne einen Buchstaben")

        # Modell laden
        try:
            self.model = tf.keras.models.load_model("buchstaben_model.keras")
            print("Modell erfolgreich geladen.")
            
            # Modell-Zusammenfassung anzeigen, um die Eingabeform zu sehen
            self.model.summary()
            
        except Exception as e:
            messagebox.showerror("Fehler", f"Modell konnte nicht geladen werden:\n{e}")
            self.root.destroy()
            return

        # PIL‑Bild (wird parallel zum Canvas geführt)
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)  # weisser Hintergrund
        self.draw = ImageDraw.Draw(self.image)

        # GUI‐Aufbau
        self.setup_ui()

        # Maus‐Event‐Variablen
        self.last_x = None
        self.last_y = None

    def setup_ui(self):
        # Hauptcontainer
        main_frame = tk.Frame(self.root)
        main_frame.pack(side=tk.LEFT, padx=10, pady=10)

        # Zeichenbereich
        draw_frame = tk.Frame(main_frame)
        draw_frame.pack(side=tk.TOP)

        self.canvas = tk.Canvas(draw_frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg='white', cursor='pencil')
        self.canvas.pack()

        # Maus‐Events
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        # Buttons
        btn_frame = tk.Frame(main_frame)
        btn_frame.pack(side=tk.TOP, pady=5)

        self.clear_btn = tk.Button(btn_frame, text="Löschen", command=self.clear_canvas)
        self.clear_btn.pack(side=tk.LEFT, padx=5)

        self.predict_btn = tk.Button(btn_frame, text="Vorhersage", command=self.predict)
        self.predict_btn.pack(side=tk.LEFT, padx=5)

        # Ergebnis‐Text
        self.result_label = tk.Label(main_frame, text="", font=("Arial", 14))
        self.result_label.pack(side=tk.TOP, pady=5)

        # Matplotlib‐Figure für Wahrscheinlichkeiten
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.bar_container = self.ax.bar(CLASSES, np.zeros(len(CLASSES)), color='skyblue')
        self.ax.set_ylim(0, 1)
        self.ax.set_ylabel("Wahrscheinlichkeit")
        self.ax.set_title("Klassenwahrscheinlichkeiten")
        self.ax.set_xlabel("Buchstabe")

        # Canvas für Matplotlib in Tkinter einbetten
        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas_fig.draw()
        self.canvas_fig.get_tk_widget().pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.BOTH, expand=True)

    # ---------- Maus‐Events ----------
    def on_press(self, event):
        x = max(0, min(event.x, CANVAS_SIZE - 1))
        y = max(0, min(event.y, CANVAS_SIZE - 1))
        self.last_x = x
        self.last_y = y
        self.draw_on_canvas_and_image(x, y, x, y)

    def on_move(self, event):
        if self.last_x is None or self.last_y is None:
            return
        x = max(0, min(event.x, CANVAS_SIZE - 1))
        y = max(0, min(event.y, CANVAS_SIZE - 1))
        self.draw_on_canvas_and_image(self.last_x, self.last_y, x, y)
        self.last_x = x
        self.last_y = y

    def on_release(self, event):
        self.last_x = None
        self.last_y = None

    def draw_on_canvas_and_image(self, x1, y1, x2, y2):
        # Auf Tkinter‐Canvas zeichnen
        self.canvas.create_line(x1, y1, x2, y2,
                                width=BRUSH_SIZE,
                                fill='black',
                                capstyle=tk.ROUND,
                                joinstyle=tk.ROUND)

        # Auf PIL‐Image zeichnen
        self.draw.line([x1, y1, x2, y2],
                       fill=0,
                       width=BRUSH_SIZE)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="")
        self.update_plot(np.zeros(len(CLASSES)))

    def predict(self):
        # Bild vorbereiten - WICHTIG: Anpassung an das trainierte Modell
        img_resized = self.image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
        
        # Debug: Zeige das verkleinerte Bild
        img_resized.save("temp_preview.png")
        print(f"Bildgrösse nach Resize: {img_resized.size}")
        
        img_array = np.array(img_resized, dtype=np.float32)
        
        # Normalisierung (wie im Training)
        img_array = img_array / 255.0
        
        # Überprüfe, ob das Modell flache Eingaben oder 4D-Eingaben erwartet
        # Probiere beide Formate aus
        try:
            # Versuche zuerst mit 4D-Format (für CNN)
            img_input = img_array.reshape(1, IMG_SIZE, IMG_SIZE, 1)
            print(f"Eingabeform für CNN: {img_input.shape}")
            predictions = self.model.predict(img_input, verbose=0)[0]
        except:
            try:
                # Falls das nicht klappt, versuche mit flachem Format
                img_input = img_array.reshape(1, IMG_SIZE * IMG_SIZE)
                print(f"Eingabeform für Dense: {img_input.shape}")
                predictions = self.model.predict(img_input, verbose=0)[0]
            except Exception as e:
                print(f"Fehler bei der Vorhersage: {e}")
                self.result_label.config(text="Fehler bei der Vorhersage")
                return

        # Ergebnis anzeigen
        pred_class = np.argmax(predictions)
        confidence = predictions[pred_class]
        self.result_label.config(text=f"Erkannter Buchstabe: {CLASSES[pred_class]} ({confidence:.2%})")

        # Balkendiagramm aktualisieren
        self.update_plot(predictions)

    def update_plot(self, probs):
        self.ax.clear()
        bars = self.ax.bar(CLASSES, probs, color='skyblue')
        
        # Farbe des höchsten Balkens ändern
        max_idx = np.argmax(probs)
        bars[max_idx].set_color('red')
        
        self.ax.set_ylim(0, 1)
        self.ax.set_ylabel("Wahrscheinlichkeit")
        self.ax.set_title("Klassenwahrscheinlichkeiten")
        self.ax.set_xlabel("Buchstabe")
        
        # Prozentwerte über den Balken anzeigen
        for i, (bar, prob) in enumerate(zip(bars, probs)):
            if prob > 0.01:  # Nur anzeigen wenn >1%
                self.ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                           f'{prob:.1%}', ha='center', va='bottom', fontsize=8)
        
        self.canvas_fig.draw()

# Hauptprogramm
if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1200x600")  # Grösseres Fenster für bessere Darstellung
    app = DrawingApp(root)
    root.mainloop()