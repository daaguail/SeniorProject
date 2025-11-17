import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Data Augmentation
# ---------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
    layers.RandomBrightness(0.1),
], name="data_augmentation")

# ---------------------------
# CBAM Attention Module
# ---------------------------
def cbam_block(inputs, ratio=8, name="cbam_block"):
    channel = inputs.shape[-1]

    # ---- Channel Attention ----
    avg_pool = layers.GlobalAveragePooling2D()(inputs)
    max_pool = layers.GlobalMaxPooling2D()(inputs)

    avg_pool = layers.Dense(channel // ratio, activation="relu")(avg_pool)
    avg_pool = layers.Dense(channel)(avg_pool)
    max_pool = layers.Dense(channel // ratio, activation="relu")(max_pool)
    max_pool = layers.Dense(channel)(max_pool)

    channel_attention = layers.Add()([avg_pool, max_pool])
    channel_attention = layers.Activation("sigmoid")(channel_attention)0
    channel_attention = layers.Reshape((1, 1, channel))(channel_attention)

    x = layers.Multiply()([inputs, channel_attention])

    # ---- Spatial Attention ----
    avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    spatial_attention = layers.Conv2D(
        filters=1, kernel_size=7, padding="same", activation="sigmoid"
    )(concat)

    x = layers.Multiply()([x, spatial_attention])
    x = layers.Lambda(lambda t: t, name=name)(x)  # Name this layer for extraction
    return x

# ---------------------------
# Build EfficientNetB0 + CBAM
# ---------------------------
def build_efficientnet_cbam(input_shape=(224,224,3), num_classes=4):
    # Base model
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )
    base_model.trainable = False  # Freeze base

    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = tf.keras.applications.efficientnet.preprocess_input(x)

    # Base CNN
    x = base_model(x, training=False)

    # CBAM attention (named)
    x = cbam_block(x, name="cbam_block")

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    # Build & compile
    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    print("✅ EfficientNetB0 + CBAM model built successfully!")
    return model

# ---------------------------
# Predict a single image
# ---------------------------
def predict_image(img_path, model, class_names=None, show_img=True):
    """
    Predict the class of a single image.
    Args:
        img_path (str): Path to image
        model: trained model
        class_names (list): list of class labels
        show_img (bool): whether to display the image
    """
    if class_names is None:
        class_names = ["Bug", "Dubas", "Healthy", "Honey"]

    # Load and preprocess
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize((224,224))
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array = tf.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

    # Predict
    pred_probs = model.predict(img_array)
    class_idx = np.argmax(pred_probs)
    class_label = class_names[class_idx]
 
    if show_img:
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Prediction: {class_label}")
        plt.show()
    else:
        print(f"Prediction: {class_label}")

    return class_label
