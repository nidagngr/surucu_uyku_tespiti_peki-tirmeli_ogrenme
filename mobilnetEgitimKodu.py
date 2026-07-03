import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt

# =========================
# 1) GENEL AYARLAR
# =========================

root_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(root_dir, "veriseti")  # gozuacik_goz ve gozukapali_goz bunun içinde
img_size = 224
batch_size = 32
seed = 42

# Sınıf isimleri (0 = kapalı, 1 = açık)
class_names = ["gozukapali_goz", "gozuacik_goz"]

# =========================
# 2) DATA GENERATOR (HAFİF AUGMENTATION)
# =========================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,  # MobileNetV2 için [-1,1] ölçek
    rotation_range=5,
    width_shift_range=0.03,
    height_shift_range=0.03,
    zoom_range=0.03,
    brightness_range=(0.9, 1.1),
    horizontal_flip=True,
    validation_split=0.2   # %80 train, %20 val
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

# TRAIN GENERATOR
train_gen = train_datagen.flow_from_directory(
    data_dir,
    target_size=(img_size, img_size),
    color_mode="rgb",          # gri dosyaları da 3 kanala çevirir
    classes=class_names,       # etiketi sabitlemek için
    class_mode="binary",
    batch_size=batch_size,
    subset="training",
    shuffle=True,
    seed=seed
)

# VALIDATION GENERATOR
val_gen = val_datagen.flow_from_directory(
    data_dir,
    target_size=(img_size, img_size),
    color_mode="rgb",
    classes=class_names,
    class_mode="binary",
    batch_size=batch_size,
    subset="validation",
    shuffle=False,
    seed=seed
)

print("Sınıf indeksleri:", train_gen.class_indices)  # {'gozukapali_goz': 0, 'gozuacik_goz': 1} bekliyoruz

# =========================
# 3) MODEL (MobileNetV2 + Üst Katmanlar)
# =========================

base_model = MobileNetV2(
    input_shape=(img_size, img_size, 3),
    include_top=False,
    weights="imagenet"
)

# İlk aşamada base_model'i donduruyoruz
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)           # overfitting'e karşı hafif dropout
output = Dense(1, activation="sigmoid")(x)  # binary çıkış

model = tf.keras.Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# 4) CALLBACKS
# =========================

checkpoint_path = os.path.join(root_dir, "goz_model_mobilenetv2_best.h5")

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=4,
        min_lr=1e-6,
        verbose=1
    ),
    ModelCheckpoint(
        checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# =========================
# 5) EĞİTİM
# =========================

epochs = 40

history = model.fit(
    train_gen,
    epochs=epochs,
    validation_data=val_gen,
    callbacks=callbacks
)

# En iyi ağı ayrıca .keras formatında da kaydedebilirsin
final_model_path = os.path.join(root_dir, "goz_model_mobilenetv2_final.keras")
model.save(final_model_path)

print("Eğitim bitti 🎉")
print("Model kaydedildi:", final_model_path)

# =========================
# 6) HISTORY ANAHTARLARINI KONTROL ET
# =========================

print("History keys:", history.history.keys())

acc_key = 'accuracy' if 'accuracy' in history.history else 'acc'
val_acc_key = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'

# =========================
# 7) EĞİTİM SONU GRAFİKLERİ
# =========================

# Accuracy Grafiği
plt.figure(figsize=(8, 5))
plt.plot(history.history[acc_key], label='Eğitim Doğruluğu')
plt.plot(history.history[val_acc_key], label='Doğrulama Doğruluğu')
plt.title('Eğitim ve Doğrulama Doğruluk Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
acc_plot_path = os.path.join(root_dir, "goz_egitim_accuracy_grafik.png")
plt.savefig(acc_plot_path)
plt.show()
print("Accuracy grafiği kaydedildi:", acc_plot_path)

# Loss Grafiği
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Eğitim Kayıp')
plt.plot(history.history['val_loss'], label='Doğrulama Kayıp')
plt.title('Eğitim ve Doğrulama Kayıp Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
loss_plot_path = os.path.join(root_dir, "goz_egitim_loss_grafik.png")
plt.savefig(loss_plot_path)
plt.show()
print("Loss grafiği kaydedildi:", loss_plot_path)

# =========================
# 8) FİNAL DOĞRULUK ORANINI YAZDIRMA
# =========================

final_train_acc = history.history[acc_key][-1]
final_val_acc = history.history[val_acc_key][-1]

print(f"\n📌 Son Eğitim Doğruluğu: {final_train_acc * 100:.2f}%")
print(f"📌 Son Doğrulama Doğruluğu: {final_val_acc * 100:.2f}%")
