import os
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.data.datasets import register_coco_instances
from detectron2.data import build_detection_test_loader
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

#-----------------------------
# Register BDD100K validation dataset in COCO format
register_coco_instances(
    "bdd_val",
    {},
    "D:\\Bosch\\bdd100k_labels_100k\\100k\\bdd_val100_coco.json",#"D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\bdd_val_coco.json",  # path to your COCO-format JSON file
    "D:\\Bosch\\bdd100k_images_100k\\100k\\val100"#"D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\val_images_sample"  # path to validation images
)

# -----------------------------
# CONFIG
# -----------------------------

cfg = get_cfg()

cfg.merge_from_file(
    model_zoo.get_config_file(
        "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    )
)

cfg.MODEL.WEIGHTS = "vanilla_bdd.pth"   # your trained model
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 10

cfg.DATASETS.TEST = ("bdd_val",)
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5

# CPU or GPU
cfg.MODEL.DEVICE = "cpu"

# -----------------------------
# LOAD MODEL
# -----------------------------

predictor = DefaultPredictor(cfg)

# -----------------------------
# BUILD VALIDATION LOADER
# -----------------------------
cfg.DATALOADER.NUM_WORKERS = 0
val_loader = build_detection_test_loader(cfg, "bdd_val")

# -----------------------------
# EVALUATOR
# -----------------------------

evaluator = COCOEvaluator(
    "bdd_val",
    cfg,
    False,
    output_dir="./output/"
)

# -----------------------------
# RUN EVALUATION
# -----------------------------

results = inference_on_dataset(
    predictor.model,
    val_loader,
    evaluator
)

print("Evaluation Results:")
print(results)