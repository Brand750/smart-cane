# Smart Cane: Computer Vision Assistant for the Visually Impaired

A Python prototype that turns a camera into an extra "sense" for a white cane. It detects obstacles and everyday objects with YOLO, works out where each one is in the camera's view, and announces it by voice, for example *"person, center middle"*.

## How it works

```
Camera ──▶ YOLO object detection ──▶ Spatial analysis ──▶ Prioritise ──▶ Text-to-speech
           (object_detection.py)     (spatial_analysis.py)               (audio_feedback.py)
```

1. **Detection:** each frame goes through a YOLO model (`yolo11n.pt` by default) and is filtered to a list of target objects (person, car, motorcycle, bicycle, traffic light, chair, table, toilet, bottle, cup).
2. **Spatial analysis:** the frame is split into a 3×3 grid (left / center / right × high / middle / low) to describe where each object is.
3. **Prioritisation:** objects are ranked by how important they are (a car matters more than a cup) and how close they appear, and only the top few are announced.
4. **Audio feedback:** `pyttsx3` (offline) or Google TTS speaks the result, with a minimum interval so announcements don't overlap.

## Custom door detector

Doors aren't in the standard COCO classes, so a separate YOLO11n model was trained on a [Roboflow door dataset](https://universe.roboflow.com/smartcane-fpb8l/door-detection-26wc3-vlwca/dataset/1) (CC BY 4.0) using `train_roboflow_model.py`.

| Metric (validation, epoch 100) | Value |
|---|---|
| Precision | 0.80 |
| Recall | 0.75 |
| mAP50 | 0.78 |
| mAP50-95 | 0.60 |

The trained weights are in `models/door_detection.pt`, and the training curves and confusion matrix are in `results/`.

![Training results](results/results.png)

## Project structure

```
config/config.yaml        model, camera, spatial grid, audio and target-object settings
src/main.py               entry point: camera loop and pipeline
src/object_detection.py   YOLO wrapper and drawing
src/spatial_analysis.py   3x3 position grid and object prioritisation
src/audio_feedback.py     text-to-speech with rate limiting and caching
src/utils.py              config loading and logging
train_roboflow_model.py   training script for the door detector
data/data.yaml            dataset definition (images not included)
models/door_detection.pt  trained door model
results/                  training metrics and charts
```

## Running it

```bash
git clone https://github.com/Brand750/smart-cane.git && cd smart-cane
pip install -r requirements.txt
python src/main.py
```

Set the camera in `config/config.yaml` (`source: 0` for the built-in webcam, `1` for an external one). Press **q** to quit. The base YOLO weights download automatically the first time.

To retrain the door model, download the dataset from Roboflow in YOLOv11 format into `data/`, then run `python train_roboflow_model.py`.

## Tech

Python · Ultralytics YOLO (v8 / 11 / 12) · OpenCV · PyTorch · pyttsx3 / gTTS · Roboflow
