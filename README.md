# YOLO: label everything

Point a camera at anything and get every object boxed, outlined and labeled.

| Model | Classes | Notes |
|---|---|---|
| `yoloe` (default) | ~4,500 | YOLOE-11L prompt-free with segmentation masks |
| `yolo11x` | 80 (COCO) | Largest standard YOLO11; very accurate on everyday objects |

Weights download automatically on first run.

## Run in the cloud (free GPU, no install)

Open [`colab.ipynb`](colab.ipynb) in Google Colab, set **Runtime → Change runtime type → T4 GPU**, then **Run all**. Click the `gradio.live` link it prints and use the **Live webcam** tab.

## Run locally

```bash
pip install -r requirements.txt
python app.py               # browser app at http://127.0.0.1:7860
python detect.py            # webcam window, press Q to quit
python detect.py photo.jpg  # label a photo, saved to results/
```

Options for `detect.py`: `--model yolo11x`, `--conf 0.5` (only show labels at least 50% confident).
