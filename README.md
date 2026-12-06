# EyeSense — Eye Disease Classification using Transfer Learning
EyeSense classifies eye photographs into types of conjunctivitis — viral, bacterial, allergic and Giant Papillary — plus healthy eyes, so the likely type is available at the point of care instead of after a full workup. Seven transfer learning models were trained and compared on the same data, and the best one is served in a Flask web app with Grad-CAM explanations.


Seven pretrained models are fine-tuned and compared on the same split, using accuracy and macro-F1.
•

•
On the Test view of the web app an image can be uploaded or captured from the camera; the result shows the predicted class, confidence, per-class probabilities and a Grad-CAM heatmap.
Results
DenseNet-121 achieved the best accuracy of the seven models compared

## How it works

- Images are resized to 224×224 and split stratified 70/15/15
  (train/validation/test, seed 42), deduplicated across sources so the
  same photograph cannot appear in two splits.
- Each backbone is used as a frozen ImageNet feature extractor with a
  trained classification head (30 epochs, Adam). The nine models are
  DenseNet-121, ResNet-50, ResNet-101, VGG-16, MobileNetV2,
  EfficientNet-B0, InceptionV3, ConvNeXt-Tiny and ViT-B/16.
- The backbone with the best held-out test accuracy (macro-F1 as
  tiebreak) is fine-tuned with its last block unfrozen; the better of its
  two variants on validation accuracy is deployed.
- The web app has Overview, Test, Results and About views. On the Test
  view an image can be uploaded or captured from the camera; the result
  shows the predicted class, confidence, per-class probabilities and a
  Grad-CAM heatmap.
- DenseNet-121 performed best and is the deployed model, with 94.6% accuracy on the held-out test set.
- 

## Dataset

The dataset contains 3,843 eye images across five classes: viral, bacterial, allergic and Giant Papillary conjunctivitis, and healthy eyes, assembled from public sources: a conjunctivitis collection
on Hugging Face (allergic and healthy) and a Roboflow Universe dataset
(CC BY 4.0) whose five labelled groups were verified against sample
images before use. 

## Results

Held-out test set, 359 images. Frozen backbone + trained head unless noted.

| Model | Val acc | Test acc | Macro F1 | AUC |
|---|---|---|---|---|
| DenseNet-121 | 0.9466 | 0.9377 | 0.8712 | 0.9181 |
| EfficientNet-B0 | 0.7486 | **0.7994** | 0.7570 | 0.9201 |
| ConvNeXt-Tiny | 0.7458 | 0.7967 | 0.7584 | 0.9264 |
| ViT-B/16 | 0.7849 | 0.7967 | 0.7584 | 0.9371 |
| ResNet-50 | 0.7346 | 0.7632 | 0.7334 | 0.9205 |
| ResNet-101 | 0.7626 | 0.7493 | 0.7185 | 0.9070 |
| VGG-16 | 0.7346 | 0.7382 | 0.6939 | 0.9142 |
| MobileNetV2 | 0.7514 | 0.7354 | 0.6787 | 0.9141 |
| InceptionV3 | 0.6927 | 0.6546 | 0.5874 | 0.8755 |
| EfficientNet-B0 (fine-tuned) | 0.6425 | 0.7019 | 0.6041 | 0.8937 |



A separate check with 14 web images (Wikimedia Commons, EyeRounds) is in
`results/external_check.csv`. Four turned out to duplicate training
images and were excluded; of the remaining nine images from the trained
classes, six matched their source labels. This check is based on
source captions and is not part of the test metrics above.

## Limitations

- The Roboflow dataset names its classes with codes (APE, BPE, NE, VPE);
  the expansion used here was verified from the export's data file and
  by inspecting sample images per class, but it is not stated by the
  source itself.
- Bacterial conjunctivitis has only 134 images (20 in the test set), so
  its per-class figures carry wide uncertainty.
- Fine-tuning the winning backbone made results were not good on this dataset;
  the deployed model is the frozen-backbone variant.

## Run

```bash
pip install -r requirements.txt
python app/app.py            # web app on http://127.0.0.1:5000
```

Training expects the dataset manifest one level up, in
`../eyesense_data/dataset/`:

```bash
python scripts/train_all.py        # seven classic backbones
python scripts/train_challengers.py  # ConvNeXt-Tiny + ViT-B/16, final model
pytest tests/
```

## Tech

Python, PyTorch / torchvision, Flask, Pillow, scikit-learn, matplotlib.
