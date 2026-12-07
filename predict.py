import os
import json
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "character_model.keras"
)

LABEL_PATH = os.path.join(
    BASE_DIR, "models", "class_names.json"
)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load character labels
with open(LABEL_PATH, "r") as file:
    CHARACTERS = json.load(file)


def preprocess_image(image):

    image = image.convert("L")

    image = ImageOps.autocontrast(image)

    image = np.array(image)

    # Convert to black background
    if image.mean() > 127:
        image = 255 - image

    image = np.where(image > 35, image, 0).astype(np.uint8)

    ys, xs = np.where(image > 0)

    if len(xs) == 0:
        raise ValueError("No character detected. Please draw again.")

    cropped = Image.fromarray(image).crop((
        max(0, xs.min() - 2),
        max(0, ys.min() - 2),
        min(image.shape[1], xs.max() + 3),
        min(image.shape[0], ys.max() + 3)
    ))

    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), color=0)

    x = (28 - cropped.width) // 2
    y = (28 - cropped.height) // 2

    canvas.paste(cropped, (x, y))

    image_array = np.array(canvas, dtype=np.float32) / 255.0

    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array


def predict_character(image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    character = CHARACTERS[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    return character, round(confidence, 2)