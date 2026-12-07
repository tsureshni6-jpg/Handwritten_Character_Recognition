import tensorflow as tf
import tensorflow_datasets as tfds
import json
import os

# Project paths
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "character_model.keras")

os.makedirs(MODEL_DIR, exist_ok=True)

# Character classes: 0-9 and A-Z
CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

NUM_CLASSES = len(CHARACTERS)
BATCH_SIZE = 128
EPOCHS = 10

print("=" * 50)
print("HANDWRITTEN CHARACTER RECOGNITION")
print("=" * 50)

# Step 1: Load EMNIST dataset
print("\nLoading EMNIST ByClass dataset...")

train_data, validation_data, test_data = tfds.load(
    "emnist/byclass",
    split=[
        "train[:90%]",
        "train[90%:]",
        "test"
    ],
    as_supervised=True
)

# Step 2: Select digits and uppercase letters
# EMNIST labels:
# 0-9  = Digits
# 10-35 = Uppercase A-Z
# 36-61 = Lowercase a-z

def filter_characters(image, label):
    return label < 36


train_data = train_data.filter(filter_characters)
validation_data = validation_data.filter(filter_characters)
test_data = test_data.filter(filter_characters)


# Step 3: Preprocess images
def preprocess(image, label):

    # Correct EMNIST image orientation
    image = tf.transpose(image, perm=[1, 0, 2])

    # Normalize pixel values
    image = tf.cast(image, tf.float32) / 255.0

    label = tf.cast(label, tf.int32)

    return image, label


AUTOTUNE = tf.data.AUTOTUNE

train_data = (
    train_data
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .shuffle(50000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

validation_data = (
    validation_data
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

test_data = (
    test_data
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

print("\nDataset preprocessing completed!")


# Step 4: Build CNN model
print("\nBuilding CNN model...")

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128, activation="relu"
    ),

    tf.keras.layers.Dropout(0.3),

    # 36 output classes
    tf.keras.layers.Dense(
        NUM_CLASSES, activation="softmax"
    )

])


# Step 5: Compile model
model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()


# Step 6: Train model
print("\nStarting model training...")

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = model.fit(

    train_data,

    validation_data=validation_data,

    epochs=EPOCHS,

    callbacks=[early_stopping]

)


# Step 7: Evaluate model
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(test_data)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")


# Step 8: Save trained model
model.save(MODEL_PATH)

# Save character labels
with open(
    os.path.join(MODEL_DIR, "class_names.json"),
    "w"
) as file:

    json.dump(list(CHARACTERS), file)


print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED!")
print("=" * 50)

print("Total Classes:", NUM_CLASSES)
print("Characters:", CHARACTERS)
print("Model Saved:", MODEL_PATH)