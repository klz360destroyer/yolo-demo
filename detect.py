r"""
Detect and label everything in an image, video, folder, or live webcam feed.

Models (pretrained, downloaded automatically on first run):
  yoloe   -> YOLOE-11L prompt-free: ~4,585 object classes + segmentation masks (default)
  yolo11x -> YOLO11x: the largest standard YOLO, 80 COCO classes, very accurate

Examples:
  python detect.py                       # webcam (press Q to quit)
  python detect.py photo.jpg             # single image
  python detect.py C:\pics               # whole folder
  python detect.py video.mp4             # video file
  python detect.py photo.jpg --model yolo11x
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO, YOLOE

MODELS = {
    "yoloe": "yoloe-11l-seg-pf.pt",
    "yolo11x": "yolo11x.pt",
}


def load(name: str):
    weights = MODELS[name]
    return YOLOE(weights) if name == "yoloe" else YOLO(weights)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?", default="0", help="image/video/folder path, URL, or 0 for webcam")
    p.add_argument("--model", choices=MODELS, default="yoloe")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (0-1)")
    p.add_argument("--out", default="results", help="folder for annotated outputs")
    args = p.parse_args()

    model = load(args.model)

    if args.source.isdigit():  # live webcam
        cap = cv2.VideoCapture(int(args.source))
        if not cap.isOpened():
            raise SystemExit("Could not open webcam.")
        print("Webcam running - press Q in the window to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, conf=args.conf, verbose=False)[0]
            cv2.imshow(f"{args.model} - press Q to quit", r.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for r in model.predict(args.source, conf=args.conf, stream=True, verbose=False):
        src = Path(r.path)
        dest = out / f"{src.stem}_{args.model}.jpg"
        cv2.imwrite(str(dest), r.plot())
        labels = sorted(
            ((r.names[int(c)], float(s)) for c, s in zip(r.boxes.cls, r.boxes.conf)),
            key=lambda x: -x[1],
        )
        print(f"\n{src.name}: {len(labels)} objects -> {dest}")
        for name, score in labels:
            print(f"  {score:5.0%}  {name}")


if __name__ == "__main__":
    main()
