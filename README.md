# Quality monitoring for two-photon lithography prints

A convolutional neural network that reads a microscope image of a printed micro-structure and says whether it is **good**, **partially damaged**, **severely damaged** or **uncured**, plus a tile-by-tile damage map for a whole plate.

**Interactive walkthrough:** https://burzin25.github.io/tpl/
(step through the data, the two models, the training runs and the damage map on real plates)

University course team project, UIUC ME 453 (Data Science in Manufacturing QC), Fall 2023. Burzin Wadia mainly worked on the algorithm, from data loading through training to the plate damage map.

![Damage maps on three test plates](figures/plate_maps.png)

## Why it matters

Two-photon lithography (TPL) prints 3D structures a fraction of a hair wide. Laser power and scan speed decide whether a structure comes out clean, deformed or not at all, and finding good settings means printing and inspecting many arrays. Looking at each one by eye is slow. A model that grades a plate from one image makes parameter sweeps faster to review.

## Data

1,174 labelled microscope crops, about 85 × 85 px each, from the NSF project *A Digital Manufacturing Platform to Democratize Biological Tissue Access Using Smart Two-Photon Polymerization*.

| Class | Images |
|---|---|
| Good | 625 |
| Severely damaged | 375 |
| Partially damaged | 150 |
| Uncured | 24 |

The classes are uneven, and uncured is about 2% of the data, so accuracy alone can hide poor performance on rare classes. Download: https://drive.google.com/drive/folders/1zg4c8n6DcZAV3IfRu5ATORexai53tv0-

## Approach

1. **Load and split.** Images resized to 180 × 180, batch size 32, 80/20 train/validation split (940 / 234 images), fixed seed.
2. **Baseline CNN.** Three convolution + max-pool blocks (16, 32, 64 filters), a 128-unit dense layer and a 4-way output, about 4 million parameters. 10 epochs.
3. **Regularised CNN.** Same network with random flip, rotation and zoom on the input and 20% dropout before the dense layers. 20 epochs.
4. **Damage map.** A test plate holds a 5 × 5 array of structures. The plate is cut into a 5 × 5 grid of tiles (about 80 px, close to the size of a training crop) and each tile is classified by the regularised model.

The convolutional architecture follows the standard TensorFlow image-classification pattern. The dataset, the four-class setup, the regularisation comparison and the plate-level damage map are the project-specific parts.

## Results

![Training curves](figures/training_curves.png)

| Run | Train accuracy (last epoch) | Validation accuracy (last epoch) | Best validation epoch |
|---|---|---|---|
| Baseline | 98.7% | 93.6% | 94.0% |
| Augmentation + dropout | 88.8% | 87.2% | 92.3% |

- The baseline fits the training set more tightly than it generalises (gap 5.1 points).
- Augmentation and dropout close the gap (1.6 points) but validation accuracy swings between about 85% and 92% across epochs and does not beat the baseline in this run.
- With 234 validation images, one image is about 0.4 points, so differences of two to three points are within noise. The honest reading is "no clear winner on accuracy".
- Damage maps on the 15 test plates are in the notebook. Those plates have **no ground-truth labels**, so they show what the model predicts, not how often it is right.

## Limitations and next steps

- Only a validation split was used. Hold out labelled plates and report per-class precision, recall and a confusion matrix.
- The 5 × 5 grid assumes a fixed layout. Overlapping sliding windows would handle shifted or differently sized arrays.
- Structures on test plates 9 to 15 measure about 37 px across, against about 55 px on plates 1 to 6, a scale change the model was not explicitly trained for. Plate 9 gets no tile labelled good although most of its structures look clean at a glance. This is worth checking with labelled data.
- The notebook's written commentary quotes accuracies (about 91%) from an earlier run that do not match the saved training logs. The figures above come from the saved logs.
- `RandomRotation(20)` in Keras reads 20 as a fraction of a full turn, so rotation is effectively unrestricted. That is harmless for round structures, but it is not the ±20° the code comment says.
- File paths in the notebook point at a local Windows machine and need changing to run it elsewhere.

## Files

- `ME453_Project(working_code).ipynb`: training and plate-grid code with outputs
- `train/`, `test/`: images (train organised by class)
- `figures/`: charts generated from the notebook's saved outputs
- `results/training_logs.csv`: accuracy per epoch for both runs, copied from the notebook's training logs
- `results/plate_tile_predictions.csv`: the model's label for each tile of the 15 test plates (the data behind the interactive walkthrough)
- `requirements.txt`: libraries the notebook imports
