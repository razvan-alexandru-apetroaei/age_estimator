# Age Estimator

Real-time age estimation from faces using deep learning. The model detects faces in images or live webcam feed and predicts each person's age.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Demo

Upload a photo or use your webcam — the model detects all faces and estimates each person's age in real time.

## How It Works

1. **Face Detection** — OpenCV Haar Cascade detects faces in each frame
2. **Age Estimation** — EfficientNet-B0 backbone with two output heads:
   - Regression head: predicts exact age (1–116 years)
   - Classification head: predicts age group (auxiliary loss during training)
3. **Temporal Smoothing** — webcam predictions are averaged over 10 frames for stability

**Dataset:** [UTKFace](https://www.kaggle.com/datasets/jangedoo/utkface-new) — 23,000+ in-the-wild face images labeled with age, gender and ethnicity.

## Results

| Metric | Value |
|---|---|
| Validation MAE | ~5 years |
| Age group accuracy | ~80% |

## Setup

```bash
git clone https://github.com/razvan-alexandru-apetroaei/age_estimator.git
cd age_estimator
pip install -r requirements.txt
```

## Training

Download the [UTKFace dataset](https://www.kaggle.com/datasets/jangedoo/utkface-new) and place all `.jpg` files in `data/UTKFace/`.

```bash
python src/train.py --data_dir data/UTKFace --epochs 30 --batch_size 64
```

The best checkpoint is saved to `weights/best_model.pth`.

**No GPU?** Use the included [Colab notebook](colab_training.ipynb) — trains in ~25 minutes on a free T4 GPU.

## Web App

```bash
streamlit run app.py
```

Upload any photo — the app detects all faces and shows the estimated age per person.

## Live Webcam Demo

```bash
python demo_webcam.py
```

Press `Q` to quit.

## Project Structure

```
age-estimator/
├── src/
│   ├── dataset.py        # UTKFace dataloader + augmentation
│   ├── model.py          # EfficientNet-B0 dual-head architecture
│   ├── train.py          # training loop with cosine LR schedule
│   ├── evaluate.py       # MAE metrics + plots
│   ├── detector.py       # OpenCV face detection
│   └── predictor.py      # inference API
├── app.py                # Streamlit web demo
├── demo_webcam.py        # real-time webcam demo
├── colab_training.ipynb  # Google Colab training notebook
└── requirements.txt
```

## Tech Stack

- **PyTorch** + **timm** — model training
- **OpenCV** — face detection & webcam
- **Streamlit** — web demo

## License

MIT
