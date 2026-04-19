import os
import tensorflow as tf
from tensorflow.keras import layers, Model

class Food11Trainer:
    def __init__(self, data_dir):
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Dataset not found at {data_dir}")
        self.data_dir = data_dir

    def load(self, split):
        return tf.keras.preprocessing.image_dataset_from_directory(
            os.path.join(self.data_dir, split),
            image_size=(224, 224),
            batch_size=32,
            label_mode='int'
        )

    def get_augmentation_model(self):
        # Adds variety to your images to prevent "undertraining" on small samples
        return tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
        ])

    def build_model(self, classes):
        # 1. Base Pre-trained Model
        base = tf.keras.applications.EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Start with the base frozen to avoid destroying pre-learned features
        base.trainable = False 

        # 2. Architecture Construction
        inputs = layers.Input(shape=(224, 224, 3))
        x = self.get_augmentation_model()(inputs)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x) # Added for stability
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dropout(0.4)(x) # Prevents overfitting during deeper training
        out = layers.Dense(classes, activation="softmax")(x)

        model = Model(inputs, out)
        
        # 3. Initial Compile (Faster Learning Rate for the new top layers)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        return model, base

def main():
    trainer = Food11Trainer("data/processed")
    train_ds = trainer.load("training")
    val_ds = trainer.load("validation")

    model, base_model = trainer.build_model(len(train_ds.class_names))

    # Callbacks to manage training quality
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3)
    ]

    print("Step 1: Training Top Layers...")
    model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=callbacks)

    # Step 2: Fine-Tuning (Deep Training)
    # We unfreeze the last 20 layers of EfficientNet to adapt to food specifically
    print("Step 2: Unfreezing base for Deep Fine-Tuning...")
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    # Re-compile with a MUCH smaller learning rate so we don't break the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks)

    # Save as .keras (modern format) or .h5
    if not os.path.exists("models"):
        os.makedirs("models")
    model.save("models/food11_model_refined.h5")
    print("Training complete. Model saved to models/food11_model_refined.h5")

if __name__ == "__main__":
    main()