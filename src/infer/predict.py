import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

import os
import cv2
import numpy as np
import tensorflow as tf
from src.utils.calorie_map import CALORIE_MAP

class FoodPredictor:
    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model not found")
        self.model = tf.keras.models.load_model(model_path)
        self.classes = list(CALORIE_MAP.keys())

    def predict(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Invalid image path")

        img = cv2.resize(img, (224, 224)) / 255.0
        img = np.expand_dims(img, axis=0)

        idx = int(np.argmax(self.model.predict(img)))
        food = self.classes[idx]

        return food, CALORIE_MAP[food]
