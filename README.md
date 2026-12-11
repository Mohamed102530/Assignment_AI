# Assignment_AI

A collection of my assignments for the Artificial Intelligence course. Each assignment is implemented in a Jupyter notebook (Google Colab / Kaggle) with explanations, outputs, and final observations.

## Assignments

### 1. YOLO Computer Vision Tasks

Four practical computer vision subtasks using **Ultralytics YOLO**, **OpenCV**, and **Roboflow**.

| # | Notebook | Topic | Main Skill |
|---|----------|-------|------------|
| 1 | [fire_smoke_detection.ipynb](fire_smoke_detection.ipynb) | Fire and Smoke Detection | Train a custom YOLO detection model |
| 2 | [object_counting.ipynb](object_counting.ipynb) | Object Counting in Video | Track and count objects crossing a line |
| 3 | [visioneye_mapping.ipynb](visioneye_mapping.ipynb) | VisionEye Object Mapping | Map detected objects from a visual focus point |
| 4 | [neural_ocean_detection.ipynb](neural_ocean_detection.ipynb) | Custom Detection (Neural Ocean) | Train and test YOLO on a custom dataset |

#### What each notebook covers

- **Fire and Smoke Detection:** download the dataset from Roboflow, train YOLO (640 px, ~50 epochs), inspect results (precision, recall, mAP, confusion matrix), and run prediction on a video.
- **Object Counting:** use a pretrained YOLO model with the Ultralytics `ObjectCounter` to detect, track, and count objects crossing a defined line.
- **VisionEye Mapping:** use the Ultralytics `VisionEye` solution to visualize the relation between detected objects and a chosen viewpoint.
- **Neural Ocean Detection:** train YOLO (832 px, ~60 epochs, SGD) on a custom dataset and test the model on new images.

## Datasets

| Task | Source |
|------|--------|
| Fire and Smoke | [Roboflow: fire-and-smoke-detector-yykya (v14)](https://universe.roboflow.com/gfo-fc1de/fire-and-smoke-detector-yykya/dataset/14) |
| Neural Ocean | [Roboflow: neural_ocean (v3)](https://universe.roboflow.com/neural-ocean/neural_ocean/dataset/3) |
| Counting / VisionEye | Videos chosen by me (traffic / people movement) |

## Tools and Libraries

- Python
- Google Colab / Kaggle Notebook
- Ultralytics YOLO
- OpenCV
- Roboflow
- Matplotlib, NumPy, Pandas

## How to Run

1. Open a notebook in **Google Colab** (Runtime → Change runtime type → **GPU**).
2. Install the requirements (the first cell of each notebook does this):
   ```bash
   pip install ultralytics roboflow
   ```
3. For the training notebooks, add your own **Roboflow API key** where `YOUR_API_KEY` appears.
4. Upload your input video/images when the notebook asks for them.
5. Run all cells (Runtime → Run all).

> **Note:** Never commit your real API key to this repository.

## Outputs

Large files (trained weights `best.pt` / `last.pt` and output videos) are not stored here because of their size.

- Trained weights: _add Drive link here_
- Output videos: _add Drive link here_

## Useful Links

- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [Ultralytics Train Mode](https://docs.ultralytics.com/modes/train/)
- [Roboflow Integration](https://docs.ultralytics.com/integrations/roboflow/)
- [Object Counting Guide](https://docs.ultralytics.com/guides/object-counting/)
- [VisionEye Guide](https://docs.ultralytics.com/guides/vision-eye/)
- [Polygon Zone (counting line coordinates)](https://polygonzone.roboflow.com/)

## Author

**Name:** _your name_  
**Course:** Artificial Intelligence
