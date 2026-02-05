import os
import tensorflow as tf

class Food11Trainer:
    def __init__(self, data_dir):
        if not os.path.exists(data_dir):
            raise FileNotFoundError("Dataset not found")
        self.data_dir = data_dir

    def load(self, split):
        return tf.keras.preprocessing.image_dataset_from_directory(
            os.path.join(self.data_dir, split),
            image_size=(224, 224),
            batch_size=32
        )

    def model(self, classes):
        base = tf.keras.applications.EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )

        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        x = tf.keras.layers.Dense(256, activation="relu")(x)
        out = tf.keras.layers.Dense(classes, activation="softmax")(x)

        model = tf.keras.Model(base.input, out)
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        return model

def main():
    trainer = Food11Trainer("data/processed")
    train = trainer.load("training")
    val = trainer.load("validation")

    model = trainer.model(len(train.class_names))
    model.fit(train, validation_data=val, epochs=20)

    model.save("models/food11_model.h5")

if __name__ == "__main__":
    main()
