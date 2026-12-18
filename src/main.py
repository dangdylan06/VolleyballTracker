import cv2
from object_tracker import ObjectTracker

VIDEO_PATH = "videos/test2.mp4"
WINDOW_NAME = "Volleyball Tracker"


def main():

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error opening video.")
        return

    tracker = ObjectTracker()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            # Downscale 4K frames for much faster tracking and drawing
            frame = cv2.resize(frame, (1280, 720))

            # Detect and track players and balls
            results = tracker.track(frame)

            # Draw bounding boxes and tracking IDs
            annotated_frame = results.plot()

            cv2.imshow(WINDOW_NAME, annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # Stop if the window was closed with the X button
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
