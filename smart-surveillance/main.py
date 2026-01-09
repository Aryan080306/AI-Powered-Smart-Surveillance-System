import cv2
from ultralytics import YOLO

def main():
    # Load YOLOv8 model (pretrained)
    model = YOLO("yolov8n.pt")   # 'n' = nano, fastest for live usage

    # Open webcam (0 = default)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not access camera.")
        return

    print("🚀 Smart Surveillance v1 started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO on this frame
        results = model(frame, verbose=False)

        # Draw detections
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])       # class ID
                conf = float(box.conf[0])   # confidence
                x1, y1, x2, y2 = box.xyxy[0]  # bounding box

                if cls == 0:  # class 0 = 'person'
                    # Draw box
                    cv2.rectangle(frame,
                                  (int(x1), int(y1)),
                                  (int(x2), int(y2)),
                                  (0, 255, 0),
                                  2)
                    # Label
                    label = f"Person {conf:.2f}"
                    cv2.putText(frame,
                                label,
                                (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2)

        cv2.imshow("Smart Surveillance v1", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
