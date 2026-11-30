"""
Browser app: live webcam or photo -> labeled objects.

  python app.py            # local, opens http://127.0.0.1:7860
  python app.py --share    # public https link (needed for webcam on Google Colab)
"""
import argparse

import gradio as gr

from detect import MODELS, load

_models = {}


def get_model(name):
    if name not in _models:
        _models[name] = load(name)
    return _models[name]


def run(img, model_name, conf):
    """img is RGB (Gradio); Ultralytics expects BGR for numpy arrays."""
    if img is None:
        return None, ""
    r = get_model(model_name).predict(img[:, :, ::-1], conf=conf, verbose=False)[0]
    labels = sorted(
        ((r.names[int(c)], float(s)) for c, s in zip(r.boxes.cls, r.boxes.conf)),
        key=lambda x: -x[1],
    )
    summary = f"**{len(labels)} objects**\n\n" + "\n".join(f"- {n} ({s:.0%})" for n, s in labels)
    return r.plot()[:, :, ::-1], summary


def run_live(img, model_name, conf):
    return run(img, model_name, conf)[0]


with gr.Blocks(title="YOLO: label everything") as demo:
    gr.Markdown("# YOLO: label everything\nYOLOE recognizes ~4,500 kinds of objects; YOLO11x knows 80 but is very accurate.")
    with gr.Row():
        model = gr.Radio(list(MODELS), value="yoloe", label="Model")
        conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Minimum confidence")

    with gr.Tab("Live webcam"):
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
            live_out = gr.Image(label="Detections")
        cam.stream(run_live, [cam, model, conf], live_out, stream_every=0.2, concurrency_limit=1)

    with gr.Tab("Photo"):
        with gr.Row():
            photo = gr.Image(sources=["upload", "webcam", "clipboard"], type="numpy", label="Photo")
            with gr.Column():
                photo_out = gr.Image(label="Detections")
                photo_labels = gr.Markdown()
        gr.Button("Detect", variant="primary").click(run, [photo, model, conf], [photo_out, photo_labels])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="create a public https link")
    args = p.parse_args()
    demo.launch(share=args.share)
