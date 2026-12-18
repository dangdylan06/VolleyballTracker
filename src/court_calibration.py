
import cv2
import numpy as np

VIDEO_PATH = "videos/test2.mp4"
WINDOW_NAME = "Court Calibration"

COURT_CORNERS = np.array([
    [0, 0],
    [18, 0],
    [18, 9],
    [0, 9]
], dtype=np.float32)

pixel_corners = []
homography = None


def pixel_to_meters(x, y):
    point = np.array([[[x, y]]], dtype=np.float32)

    transformed = cv2.perspectiveTransform(
        point, homography
    )

    return transformed[0][0]


def mouse_callback(event, x, y, flags, param):
    global homography

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Calibration stage
    if len(pixel_corners) < 4:
        pixel_corners.append([x, y])

        print(f"Corner {len(pixel_corners)}: ({x}, {y})")

        if len(pixel_corners) == 4:
            source = np.array(
                pixel_corners, dtype=np.float32
            )

            contour = source.reshape(-1, 1, 2)

            if not cv2.isContourConvex(contour):
                print("Invalid corners. Try again.")
                pixel_corners.clear()
                return

            homography = cv2.getPerspectiveTransform(
                source, COURT_CORNERS
            )

            print("\nCalibration complete!")
            print("Homography matrix:")
            print(homography)
            print("\nClick anywhere on the court floor.")

    # Testing stage
    else:
        real_x, real_y = pixel_to_meters(x, y)

        print(
            f"Pixel ({x}, {y}) -> "
            f"({real_x:.2f} m, {real_y:.2f} m)"
        )


def main():
    global homography

    cap = cv2.VideoCapture(VIDEO_PATH)
    success, frame = cap.read()
    cap.release()

    if not success:
        print("Error: Could not read video.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    print("Click the four court corners in order.")
    print("Press R to reset or Q to quit.")

    while True:
        display = frame.copy()

        for i, point in enumerate(pixel_corners):
            x, y = point

            cv2.circle(
                display, (x, y), 8, (0, 0, 255), -1
            )

            cv2.putText(
                display,
                str(i + 1),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        if len(pixel_corners) == 4:
            cv2.polylines(
                display,
                [np.array(pixel_corners, dtype=np.int32)],
                True,
                (0, 255, 0),
                3
            )

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            pixel_corners.clear()
            homography = None
            print("Calibration reset.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
