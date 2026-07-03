import cv2
import numpy as np
from PIL import Image, ImageTk
from tkinter import Button, Label, Tk, filedialog

from model_utils import CLASS_NAMES, IMG_SIZE, load_eye_model, prepare_image_from_bgr


model = load_eye_model()


def detect_eye_region(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))

    if len(eyes) == 0:
        return None

    x_min = min(x for (x, _, _, _) in eyes)
    y_min = min(y for (_, y, _, _) in eyes)
    x_max = max(x + w for (x, _, w, _) in eyes)
    y_max = max(y + h for (_, y, _, h) in eyes)

    height, width, _ = image_bgr.shape
    margin_x = int(0.1 * (x_max - x_min))
    margin_y = int(0.1 * (y_max - y_min))
    x_min = max(0, x_min - margin_x)
    y_min = max(0, y_min - margin_y)
    x_max = min(width, x_max + margin_x)
    y_max = min(height, y_max + margin_y)
    return x_min, y_min, x_max, y_max


class GozTestApp:
    def __init__(self, master):
        self.master = master
        master.title("Goz Acik/Kapali Test")

        self.image_label = Label(master)
        self.image_label.pack(padx=10, pady=10)

        self.pred_label = Label(master, text="Tahmin: -", font=("Helvetica", 14, "bold"))
        self.pred_label.pack(pady=5)

        self.select_button = Button(master, text="Resim Sec ve Test Et", command=self.select_image)
        self.select_button.pack(padx=10, pady=10)

        self.quit_button = Button(master, text="Cikis", command=self.master.destroy)
        self.quit_button.pack(padx=10, pady=5)

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Resim Sec",
            filetypes=[("Resim Dosyalari", "*.jpg;*.jpeg;*.png;*.bmp")],
        )
        if not file_path:
            return

        image_bgr = cv2.imread(file_path)
        if image_bgr is None:
            self.pred_label.config(text="Resim acilamadi.", fg="red")
            return

        eye_box = detect_eye_region(image_bgr)
        if eye_box is None:
            self.pred_label.config(text="Goz bolgesi bulunamadi.", fg="red")
            self.show_image(image_bgr)
            return

        x_min, y_min, x_max, y_max = eye_box
        eye_crop = image_bgr[y_min:y_max, x_min:x_max]
        model_input = prepare_image_from_bgr(eye_crop, image_size=IMG_SIZE)
        open_probability = float(model.predict(model_input, verbose=0)[0][0])

        if open_probability >= 0.5:
            text = f"Tahmin: {CLASS_NAMES[1]} ({open_probability * 100:.1f}%)"
            color = "green"
        else:
            text = f"Tahmin: {CLASS_NAMES[0]} ({(1.0 - open_probability) * 100:.1f}%)"
            color = "red"

        self.pred_label.config(text=text, fg=color)
        boxed = image_bgr.copy()
        cv2.rectangle(boxed, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        self.show_image(boxed)

    def show_image(self, image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width, _ = image_rgb.shape
        max_width = 500
        if width > max_width:
            scale = max_width / float(width)
            image_rgb = cv2.resize(image_rgb, (int(width * scale), int(height * scale)))

        image = Image.fromarray(np.asarray(image_rgb))
        tk_image = ImageTk.PhotoImage(image=image)
        self.image_label.imgtk = tk_image
        self.image_label.configure(image=tk_image)


if __name__ == "__main__":
    root = Tk()
    app = GozTestApp(root)
    root.mainloop()
