import numpy as np
from ultralytics import YOLO

from utils.bbox import BoundBox


class YoloDetector:
    def __init__(self, weights='yolov8n.pt', conf=0.25, iou=0.45, img_size=640, device=None):
        self.model = YOLO(weights)
        if device:
            self.model.to(device)

        self.conf = conf
        self.iou = iou
        self.img_size = img_size
        self.labels = self._build_labels(self.model.names)

    def _build_labels(self, names):
        if isinstance(names, dict):
            return [names[i] for i in range(len(names))]
        return list(names)

    def class_id(self, name):
        try:
            return self.labels.index(name)
        except ValueError:
            return None

    def detect(self, frame):
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.img_size,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections = []
        for xyxy, conf, cls_id in zip(boxes.xyxy, boxes.conf, boxes.cls):
            xmin, ymin, xmax, ymax = [int(v) for v in xyxy.tolist()]
            classes = np.zeros(len(self.labels), dtype='float32')
            idx = int(cls_id)
            if 0 <= idx < len(self.labels):
                classes[idx] = float(conf)
            detections.append(BoundBox(xmin, ymin, xmax, ymax, float(conf), classes))

        return detections
