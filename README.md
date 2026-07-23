# Tomato Leaf Disease Severity Regression (PyTorch)

A Convolutional Neural Network (CNN) built with PyTorch that predicts tomato leaf disease **severity** as a continuous percentage, rather than classifying disease type. Severity labels were self-generated using color-based image processing, since no expert-annotated severity dataset exists publicly for this data.

## Motivation
Disease and postharvest quality assessment is a continuum, not a binary state — a leaf isn't simply "healthy" or "diseased," it exists along a spectrum of severity. This project extends my earlier tomato disease classifier from categorical diagnosis toward quantitative severity estimation, moving closer to real crop phenotyping and quality-grading research — directly relevant to my longer-term research interest in postharvest quality prediction for ornamental and food crops.

## Method: Severity Label Generation
Since PlantVillage provides only disease category labels (not severity), severity scores were derived using:
1. HSV color-space thresholding to separate healthy (green) tissue from diseased (brown/yellow/necrotic) tissue
2. Morphological cleanup (opening/closing) to remove noise and fill small gaps in the masks
3. Severity % = diseased pixel count ÷ total leaf pixel count

This is a proxy-labeling technique, not expert ground truth — validated through visual spot-checks across multiple disease classes before being used for training (see notebook Section 3).

## Dataset
- **Source:** PlantVillage (tomato subset) — same base images as my [tomato disease classifier](link-to-that-repo) project
- **Classes used:** 8 disease classes + healthy (Tomato Mosaic Virus excluded — see Limitations)
- **Size:** ~12,500 train images, ~3,100 validation images, with self-generated severity labels

## Model
- Custom CNN regression model: 3 convolutional blocks (32 → 64 → 128 filters) + dense regressor with dropout
- Framework: PyTorch
- Input size: 128x128 RGB images
- Loss: Mean Squared Error (MSE); trained from scratch, 15 epochs, Adam optimizer

## Results
- **Mean Absolute Error: 2.91 percentage points**
- **R² score: 0.9457**
- Predictions track actual severity closely across the full 0-100% range (see scatter plot below), not just at one end

![Training Curves](training_history.png)
![Predicted vs Actual](predicted_vs_actual.png)

## Limitations
- **Severity labels are self-generated, not expert-annotated.** The color-thresholding method reliably detects necrotic (brown/yellow) disease symptoms but does not detect diseases presenting as green-on-green mottling.
- **Tomato Mosaic Virus was excluded** for exactly this reason — visual inspection confirmed its mottling symptoms are not brown/yellow, so the method scored it near 0% severity across nearly all samples, which would have been a false label if included.
- The model can occasionally predict values slightly outside the realistic 0-100% range (uncapped during training); predictions are clipped at inference time.
- This proxy method has not been validated against expert plant pathologist severity ratings — a natural next step for making this research-grade rather than proof-of-concept.

## Example Predictions
![Example 1](example_prediction_1.png)
![Example 2](example_prediction_2.png)
![Example 3](example_prediction_3.png)

## How to Run
1. Clone this repo
2. Install dependencies: `pip install torch torchvision opencv-python scikit-learn matplotlib pillow pandas tqdm`
3. Download [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) and organize tomato classes under `data/train/` and `data/val/`
4. Open `tomato_severity_regression.ipynb` and run all cells (this recomputes severity labels from scratch — takes several minutes — or you can use the provided `train_severity_labels.csv` / `val_severity_labels.csv` to skip straight to model training)

## Demo
The notebook includes a `predict_severity()` function — pass in any tomato leaf image path and it returns a predicted severity percentage.

## Author
Abdul Rehman — M.Sc. Horticulture, integrating machine learning methods into plant science and postharvest research.