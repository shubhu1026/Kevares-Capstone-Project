from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

# cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture("videos/test_video.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.25)

    # Draw results
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Trash Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()