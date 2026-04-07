import cv2
from ultralytics import YOLOWorld

# 1. Load the Open-Vocabulary model
model = YOLOWorld('yolov8s-world.pt')

# 2. Set the custom classes to ONLY detect 'onion'
model.set_classes(["onion"])

def detect_onion():
    # Initialize webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access the camera.")
        return

    print("Looking for onions... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 3. Run detection
        # conf=0.3 means it needs to be at least 30% sure it's an onion
        results = model.predict(frame, conf=0.3, verbose=False)

        # 4. Draw results
        for r in results:
            for box in r.boxes:
                # Get coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = box.conf[0]

                # Draw green box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ONION {confidence:.2f}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Show the video feed
        cv2.imshow('Onion Detector', frame)

        # Break loop on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_onion()
