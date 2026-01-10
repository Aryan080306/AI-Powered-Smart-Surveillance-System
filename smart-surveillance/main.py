import cv2
from ultralytics import YOLO
from sort import Sort  # tracking library

RESTRICTED_ZONE = (100, 100, 400, 400)

def is_inside_zone(x1, y1, x2, y2, zone):
    zx1, zy1, zx2, zy2 = zone

    # Check if center point of person is inside zone
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    return (zx1 <= cx <= zx2) and (zy1 <= cy <= zy2)



def main():
    # Load YOLOv8 model
    model = YOLO("yolov8n.pt")

    # Initialize SORT tracker
    tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not access camera.")
        return

    print("🚀 Smart Surveillance v2 started (Tracking Enabled). Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)

        detections = []  # list of [x1, y1, x2, y2, confidence]

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0]

                if cls == 0:  # class 0 = person
                    detections.append([float(x1), float(y1), float(x2), float(y2),])

        # Convert detections to tracker input
        tracked = tracker.update(np.array(detections))

        # Draw tracked objects
        for t in tracked:
            x1, y1, x2, y2, track_id = t
            
            # Draw tracked person
            
            cv2.rectangle(frame,
                          (int(x1), int(y1)),
                          (int(x2), int(y2)),
                          (255, 0, 0), 2)
            
            cv2.putText(frame,
                        f"ID {int(track_id)}",
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2)
            # 🔥 Check intrusion
            if is_inside_zone(x1, y1, x2, y2, RESTRICTED_ZONE):
                cv2.putText(frame,
                            "INTRUSION DETECTED!",
                            (int(x1), int(y1) - 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255), 3)
                print(f"🚨 ALERT: Person ID {track_id} entered the restricted zone!")
        
        # Draw restricted zone
        zx1, zy1, zx2, zy2 = RESTRICTED_ZONE
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 2)
        cv2.putText(frame, "Restricted Area", (zx1, zy1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            

        cv2.imshow("Smart Surveillance v2 (Tracking)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import numpy as np
    main()









# import cv2
# from ultralytics import YOLO

# def main():
#     # Load YOLOv8 model (pretrained)
#     model = YOLO("yolov8n.pt")   # 'n' = nano, fastest for live usage

#     # Open webcam (0 = default)
#     cap = cv2.VideoCapture(0)

#     if not cap.isOpened():
#         print("❌ Could not access camera.")
#         return

#     print("🚀 Smart Surveillance v1 started. Press 'q' to quit.")

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # Run YOLO on this frame
#         results = model(frame, verbose=False)

#         # Draw detections
#         for r in results:
#             for box in r.boxes:
#                 cls = int(box.cls[0])       # class ID
#                 conf = float(box.conf[0])   # confidence
#                 x1, y1, x2, y2 = box.xyxy[0]  # bounding box

#                 if cls == 0:  # class 0 = 'person'
#                     # Draw box
#                     cv2.rectangle(frame,
#                                   (int(x1), int(y1)),
#                                   (int(x2), int(y2)),
#                                   (0, 255, 0),
#                                   2)
#                     # Label
#                     label = f"Person {conf:.2f}"
#                     cv2.putText(frame,
#                                 label,
#                                 (int(x1), int(y1) - 10),
#                                 cv2.FONT_HERSHEY_SIMPLEX,
#                                 0.6,
#                                 (0, 255, 0),
#                                 2)

#         cv2.imshow("Smart Surveillance v1", frame)

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     cap.release()
#     cv2.destroyAllWindows()


# if __name__ == "__main__":
#     main()
