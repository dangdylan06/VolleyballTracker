
from ultralytics import YOLO


class ObjectTracker:

    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def track(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0, 32],
            conf=0.15,
            imgsz=1280,
            verbose=False
        )

        return results[0]
