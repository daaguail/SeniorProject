import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf

from config import *
from src.data_cleaning import clean_dataset
from src.transforms import normalize_and_resize
from src.model import build_efficientnet_cbam, predict_image

# ---------------------------
# Utility Functions
# ---------------------------
def plot_sample_images(dataset_dir, classes, img_size=(224,224), samples_per_class=5):
    """Plot random sample images per class to verify preprocessing"""
    plt.figure(figsize=(samples_per_class*2, len(classes)*2))
    for i, cls in enumerate(classes):
        cls_path = os.path.join(dataset_dir, cls)
        if not os.path.exists(cls_path):
            continue
        imgs = random.sample(os.listdir(cls_path), min(samples_per_class, len(os.listdir(cls_path))))
        for j, img_name in enumerate(imgs):
            img_path = os.path.join(cls_path, img_name)
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=img_size)
            plt.subplot(len(classes), samples_per_class, i*samples_per_class + j + 1)
            plt.imshow(img)
            plt.axis('off')
            if j == samples_per_class // 2:
                plt.title(cls)
    plt.suptitle("Sample Images per Class")
    plt.show()

def plot_training_curves(history):
    """Plot training and validation accuracy & loss curves"""
    plt.figure(figsize=(12,5))
    # Accuracy
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title('Accuracy over epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Loss
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Loss over epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def evaluate_model(model, data_generator):
    """Full evaluation: confusion matrix, per-class accuracy, classification report"""
    data_generator.reset()
    pred_probs = model.predict(data_generator, verbose=1)
    pred_classes = np.argmax(pred_probs, axis=1)
    true_classes = data_generator.classes
    class_labels = list(data_generator.class_indices.keys())

    # Confusion matrix
    cm = confusion_matrix(true_classes, pred_classes)
    print("\n📊 CONFUSION MATRIX:")
    print(cm)

    print("\n📌 CLASSIFICATION REPORT:")
    print(classification_report(true_classes, pred_classes, target_names=class_labels))

    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    for cls, acc in zip(class_labels, per_class_acc):
        print(f"{cls} accuracy: {acc:.2f}")

    # Normalized confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8,6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", xticklabels=class_labels, yticklabels=class_labels, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Normalized Confusion Matrix")
    plt.show()

def overlay_cbam_heatmap(img_path, model, layer_name='cbam_block', class_names=None):
    """Visualize CBAM attention overlay on a single image"""
    from tensorflow.keras.models import Model
    from PIL import Image

    if class_names is None:
        class_names = ["Bug", "Dubas", "Healthy", "Honey"]

    # Load and preprocess image
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize((224,224))
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

    # Create a model to extract CBAM output
    cbam_layer = model.get_layer(layer_name)
    heatmap_model = Model(inputs=model.inputs, outputs=cbam_layer.output)
    cbam_features = heatmap_model.predict(img_array)

    # Aggregate attention map
    att_map = np.mean(cbam_features[0], axis=-1)
    att_map = att_map / np.max(att_map)  # normalize

    # Overlay on original image
    plt.imshow(img_resized)
    plt.imshow(att_map, cmap='jet', alpha=0.4)
    plt.axis('off')
    plt.title("CBAM Attention Overlay")
    plt.show()

# ---------------------------
# Automatically detect dataset root
# ---------------------------
def find_class_root(dataset_dir, expected_classes):
    for root, dirs, files in os.walk(dataset_dir):
        if all(cls in dirs for cls in expected_classes):
            return root
    return dataset_dir  # fallback

# ---------------------------
# Main Pipeline
# ---------------------------
if __name__ == "__main__":
    print("🚀 Starting pipeline...")

    # Auto-adjust dataset path
    DATASET_DIR = find_class_root(DATASET_DIR, CLASSES)

    # Step 1: Clean dataset
    print("🧹 Cleaning dataset...")
    clean_dataset(DATASET_DIR, CLEAN_DATASET_DIR, CLASSES)
    print("✅ Dataset cleaned and verified!")

    # Step 2: Normalize + resize
    print("📏 Normalizing + resizing images...")
    FINAL_DATASET_DIR = CLEAN_DATASET_DIR + "_normalized"
    normalize_and_resize(CLEAN_DATASET_DIR, FINAL_DATASET_DIR, IMG_SIZE)
    print("✅ Normalization + resizing complete!")

    # Optional: plot sample images
    plot_sample_images(FINAL_DATASET_DIR, CLASSES, IMG_SIZE)

    # Step 3: Train / Validation / Test split
    print("📂 Preparing data generators...")
    datagen = ImageDataGenerator(rescale=1./255, validation_split=VAL_SPLIT)
    train_data = datagen.flow_from_directory(
        FINAL_DATASET_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, subset='training'
    )
    val_data = datagen.flow_from_directory(
        FINAL_DATASET_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, subset='validation'
    )

    # Step 4: Build model
    print("🧠 Building EfficientNet + CBAM model...")
    model = build_efficientnet_cbam((*IMG_SIZE,3), len(CLASSES))

    # Step 5: Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True, monitor="val_accuracy"),
        tf.keras.callbacks.TensorBoard(log_dir="logs")
    ]

    # Step 6: Train
    print("🏋️ Training model...")
    history = model.fit(train_data, validation_data=val_data, epochs=1, callbacks=callbacks)
    print("✅ Training complete!")

    # Step 7: Plot training curves
    plot_training_curves(history)

    # Step 8: Evaluate on validation set
    print("🔍 Evaluating on validation set...")
    evaluate_model(model, val_data)

    # Step 9: Optional: Test prediction & CBAM overlay
    sample_image_path = os.path.join(FINAL_DATASET_DIR, CLASSES[0], os.listdir(os.path.join(FINAL_DATASET_DIR, CLASSES[0]))[0])
    print("\n🔮 Single Image Prediction Example:")
    predict_image(sample_image_path, model)
    overlay_cbam_heatmap(sample_image_path, model)
  