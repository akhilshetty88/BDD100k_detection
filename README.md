# BDD100k_detection
Running an object detection architecture on BDD100k dataset

**Steps to follow in order to run the scripts :**

    Install python 3.8.10
    Create a virtual environment using the instruction :
     - virtualenv -p python3.8 <env_name>
    Install the following packages :
     - pip install 'git+https://github.com/facebookresearch/detectron2.git'
     - pip install opencv-python
     - pip install streamlit plotly 
     - pip install pandas
     - pip install matplotlib

**NOTE** : We need to convert the multiple .json label files to a single .json lable file. This single json file will have the details of all the individual jsons. For the training and the evaluation, this single json format is used.

**Description of scripts:**

**bdd_dashboard_col.py** : This script reads the label .jsons  and image files. Presents the data in a dashboard. 

 - Inputs needed : Folder path to image directory, label (.json files) directory.

**bddJSONS_to_cocoJSON.py** : This script converts **BDD100k** image wise .json labels to a single **COCO** format json. 

 - Inputs needed : Folder path to image directory, label (.json files) directory, output directory (where the single .json file will be created).

**detectron_RCNN_bdd100k.py** : Takes a single image as input , runs the detection architecture on it , detects objects and overlays bounding boxes on the image based on the detections.

 - Inputs needed : Path to pretrained model weights and input image.

**bdd_evaluation.py** : This is the inference script. It runs the pretrained network on the validation images.

  - Input needed : Model weights file, .json label file in COCO format, path to validation images.

**r_cnn_train.py** : This is the training file for the architecture. This trains the architecture and generates a file containing the weights for the network.

  - Inputs needed : Training images and single training .json label file, validation images and single validation.json label file.

**AssignmentReport.pdf** : Document briefly describing the details of the solution of this assignment.


