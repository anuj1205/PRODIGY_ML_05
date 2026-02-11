import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from src.infer.predict import FoodPredictor

def main():
    image_path = input("Enter image path: ").strip()

    predictor = FoodPredictor("models/food11_model.h5")
    food, calories = predictor.predict(image_path)

    print(f"\nFood      : {food}")
    print(f"Calories  : {calories} kcal")

if __name__ == "__main__":
    main()
