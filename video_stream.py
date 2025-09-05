# OpenCV-based webcam stream and motion detection
import cv2
import datetime

def detect_motion_and_capture(save_path="frame.jpg", min_area=500):
    cap = cv2.VideoCapture(0)  # Open the default camera

    first_frame = None
    print("[INFO] Starting webcam stream. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize and convert to grayscale
        frame_resized = cv2.resize(frame, (500, 300))
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # Initialize background frame
        if first_frame is None:
            first_frame = gray
            continue

        # Compute difference between first frame and current frame
        frame_delta = cv2.absdiff(first_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]

        # Dilate the threshold image to fill in holes
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False
        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue
            motion_detected = True
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(frame_resized, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show the frame
        cv2.imshow("Motion Detection", frame_resized)

        # If motion is detected, save the frame
        if motion_detected:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = save_path.replace(".jpg", f"_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            print(f"[INFO] Motion detected. Image saved to: {filename}")
            first_frame = None  # reset for new motion detection

        key = cv2.waitKey(1)
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()