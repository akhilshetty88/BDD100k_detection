import cv2
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer


# Create config
cfg = get_cfg()

cfg.merge_from_file(
    model_zoo.get_config_file(
        "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    )
)

# Use your BDD checkpoint
cfg.MODEL.WEIGHTS = "vanilla_bdd.pth"

# BDD100K has 10 detection classes
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 10

cfg.MODEL.DEVICE = "cpu"

# Create predictor
predictor = DefaultPredictor(cfg)

# Load image
image = cv2.imread(
    "D:\\Bosch\\bdd100k_images_100k\\100k\\val_subsample\\val_images_sample\\b1c9c847-3bda4659.jpg"
)

# Run inference
outputs = predictor(image)

#print(outputs)

# Visualize results
v = Visualizer(image[:, :, ::-1], scale=1.2)
out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
cv2.imshow("Detection", out.get_image()[:, :, ::-1])
cv2.waitKey(0)