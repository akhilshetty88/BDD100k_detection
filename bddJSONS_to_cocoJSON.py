import os
import json
import cv2

# paths
IMAGE_DIR = r"D:\Bosch\bdd100k_images_100k\100k\train_small\train_small_images" #"D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\val_images_sample"
ANN_DIR = r"D:\Bosch\bdd100k_images_100k\100k\train_small\train_small_labels"#"D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\val_jsons_sample"
OUTPUT_JSON = r"D:\Bosch\bdd100k_images_100k\100k\train_small\bdd_train_small_coco.json"#"D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\bdd_val_coco.json"

# BDD100K class list
categories = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign"
]

#category_map = {name: i + 1 for i, name in enumerate(categories)}

category_map = {name: i for i, name in enumerate(categories)}

coco = {
    "images": [],
    "annotations": [],
    "categories": []
}

# create category entries
for name, idx in category_map.items():
    coco["categories"].append({
        "id": idx,
        "name": name
    })

image_id = 0
annotation_id = 0

for file in os.listdir(ANN_DIR):

    if not file.endswith(".json"):
        continue

    ann_path = os.path.join(ANN_DIR, file)

    with open(ann_path) as f:
        data = json.load(f)

    # image info
    image_name = data["name"]
    image_path = os.path.join(IMAGE_DIR, image_name)

    #img = cv2.imread(image_path)
    img = cv2.imread(image_path + '.jpg')
    #os.path.join
    height, width = img.shape[:2]

    #width = data["width"]
    #height = data["height"]

    coco["images"].append({
        "id": image_id,
        "file_name": image_name + '.jpg',
        "width": width,
        "height": height
    })

    # annotations

    objects = data["frames"][0].get("objects", [])
    for obj in objects:

        if "box2d" not in obj:
            continue

        category = obj["category"]

        if category not in category_map:
            continue

        box = obj["box2d"]

        x1 = box["x1"]
        y1 = box["y1"]
        x2 = box["x2"]
        y2 = box["y2"]

        bbox = [x1, y1, x2 - x1, y2 - y1]

        area = bbox[2] * bbox[3]

        coco["annotations"].append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": category_map[category],
            "bbox": bbox,
            "area": area,
            "iscrowd": 0
        })

        annotation_id += 1

    image_id += 1


with open(OUTPUT_JSON, "w") as f:
    json.dump(coco, f)

print("COCO annotation file saved to:", OUTPUT_JSON)