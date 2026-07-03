import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import DepthwiseConv2D as KDepthwiseConv2D

IMG_SIZE = 224
OPEN_LABEL = 1
CLOSED_LABEL = 0
CLASS_NAMES = ["Goz Kapali", "Goz Acik"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


class FixedDepthwiseConv2D(KDepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("groups", None)
        return super().from_config(config)


def project_root():
    return os.path.dirname(os.path.abspath(__file__))


def default_model_candidates(root_dir=None):
    root_dir = root_dir or project_root()
    return [
        os.path.join(root_dir, "goz_model_mobilenetv2_final.keras"),
        os.path.join(root_dir, "goz_model_mobilenetv2_native.h5"),
        os.path.join(root_dir, "goz_model_mobilenetv2_fixed.h5"),
        os.path.join(root_dir, "goz_model_mobilenetv2_final_fixed.h5"),
        os.path.join(root_dir, "goz_model_mobilenetv2_final.h5"),
    ]


def load_eye_model(model_path=None):
    candidates = [model_path] if model_path else default_model_candidates()
    attempted = []

    for candidate in candidates:
        if not candidate or not os.path.exists(candidate):
            attempted.append(f"{candidate} (missing)")
            continue
        try:
            return tf.keras.models.load_model(candidate, compile=False)
        except Exception as exc:
            attempted.append(f"{candidate} ({exc})")
        try:
            return tf.keras.models.load_model(
                candidate,
                custom_objects={"FixedDepthwiseConv2D": FixedDepthwiseConv2D},
                compile=False,
            )
        except Exception as exc:
            attempted.append(f"{candidate} with custom objects ({exc})")

    raise RuntimeError("Model yuklenemedi. Denenen yollar:\n- " + "\n- ".join(attempted))


def prepare_image_from_bgr(image_bgr, image_size=IMG_SIZE):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (image_size, image_size))
    image_arr = image_rgb.astype(np.float32)
    image_arr = np.expand_dims(image_arr, axis=0)
    image_arr = preprocess_input(image_arr)
    return image_arr


def load_image_for_model(image_path, image_size=IMG_SIZE):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Resim acilamadi: {image_path}")
    return prepare_image_from_bgr(image, image_size=image_size)


def predict_open_probability(model, image_path):
    model_input = load_image_for_model(image_path)
    prediction = float(model.predict(model_input, verbose=0)[0][0])
    return prediction


def iter_labeled_images(data_dir):
    class_map = [("gozukapali_goz", CLOSED_LABEL), ("gozuacik_goz", OPEN_LABEL)]
    dataset = []
    for class_name, label in class_map:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Klasor bulunamadi: {class_dir}")
        file_names = sorted(
            name for name in os.listdir(class_dir) if name.lower().endswith(IMAGE_EXTENSIONS)
        )
        for file_name in file_names:
            dataset.append(
                {
                    "path": os.path.join(class_dir, file_name),
                    "label": label,
                    "class_name": class_name,
                    "file_name": file_name,
                }
            )
    if not dataset:
        raise RuntimeError("Veri klasorunde hic gorsel bulunamadi.")
    return dataset
