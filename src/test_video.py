import cv2

# Path to our volleyball footage
video_path = "videos/test.mp4"

# Open the video
cap = cv2.VideoCapture(video_path)

# Check if the video opened successfully
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Get video information
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Video loaded successfully!")
print(f"FPS: {fps}")
print(f"Resolution: {width} x {height}")
print(f"Total frames: {frame_count}")

delay = max(1, int(1000 / fps)) if fps > 0 else 33

# Read the video frame by frame
while True:

    success, frame = cap.read()

    if not success:
        break

    # Display the current frame
    cv2.imshow("Volleyball AI Tracker", frame)

    # Press Q to close the video
    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
