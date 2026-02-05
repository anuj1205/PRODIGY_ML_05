import os
import shutil

class Food11Preparer:
    def __init__(self, src_dir, dest_dir):
        if not os.path.exists(src_dir):
            raise FileNotFoundError("Source dataset not found")

        self.src_dir = src_dir
        self.dest_dir = dest_dir
        os.makedirs(self.dest_dir, exist_ok=True)

        self.class_map = {
            "0": "Bread",
            "1": "Dairy product",
            "2": "Dessert",
            "3": "Egg",
            "4": "Fried food",
            "5": "Meat",
            "6": "Noodles-Pasta",
            "7": "Rice",
            "8": "Seafood",
            "9": "Soup",
            "10": "Vegetables-Fruits"
        }

    def prepare(self):
        for split in ["training", "validation"]:
            src = os.path.join(self.src_dir, split)
            dst_split = os.path.join(self.dest_dir, split)

            for file in os.listdir(src):
                file_path = os.path.join(src, file)

                if not os.path.isfile(file_path):
                    continue

                if "_" not in file:
                    continue

                label = file.split("_", 1)[0]

                if label not in self.class_map:
                    continue

                cls = self.class_map[label]
                dst = os.path.join(dst_split, cls)
                os.makedirs(dst, exist_ok=True)

                shutil.copy(file_path, os.path.join(dst, file))
