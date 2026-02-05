import os
import argparse

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from src.infer.predict import FoodPredictor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        required=True,
        help="Path to food image"
    )
    args = parser.parse_args()

    predictor = FoodPredictor("models/food11_model.h5")
    food, calories = predictor.predict(args.image)

    print(f"Food      : {food}")
    print(f"Calories  : {calories} kcal")

if __name__ == "__main__":
    main()
