import os
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2 import model_zoo

# -------------------------
# Paths
# -------------------------
TRAIN_JSON = "D:\\Bosch\\bdd100k_images_100k\\100k\\train_small\\bdd_train_small_coco.json"
VAL_JSON = "D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\bdd_val_coco_sample.json"

TRAIN_IMAGES = "D:\\Bosch\\bdd100k_images_100k\\100k\\train_small\\train_small_images"
VAL_IMAGES = "D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\val_images_sample"

OUTPUT_DIR = "./output_train_small"

# -------------------------
# Register datasets
# -------------------------
register_coco_instances(
    "bdd_train",
    {},
    TRAIN_JSON,
    TRAIN_IMAGES
)

register_coco_instances(
    "bdd_val",
    {},
    VAL_JSON,
    VAL_IMAGES
)

# -------------------------
# Config setup
# -------------------------
cfg = get_cfg()

cfg.MODEL.DEVICE = "cpu"

cfg.merge_from_file(
    model_zoo.get_config_file(
        "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    )
)

cfg.DATASETS.TRAIN = ("bdd_train",)
cfg.DATASETS.TEST = ("bdd_val",)

cfg.DATALOADER.NUM_WORKERS = 0

# Pretrained weights
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
    "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
)

# -------------------------
# Training settings
# -------------------------
cfg.SOLVER.IMS_PER_BATCH = 2
cfg.SOLVER.BASE_LR = 0.00025

# IMPORTANT: small training
cfg.SOLVER.MAX_ITER = 200

cfg.SOLVER.STEPS = []  # no LR decay
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128

# Number of classes in BDD
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 10

# Output
cfg.OUTPUT_DIR = OUTPUT_DIR
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

# -------------------------
# Train
# -------------------------
trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()