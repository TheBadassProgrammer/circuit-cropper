import cv2
import numpy as np

def align_and_extract_circuit(image_path, output_path="new.png"):
    # Load the image
    image = cv2.imread(image_path)
    orig = image.copy()

    # Convert to grayscale and detect edges
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort by largest area (assuming phone is the largest object)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    phone_contour = contours[0]

    # Get the min area rectangle for the phone
    rect = cv2.minAreaRect(phone_contour)
    box = cv2.boxPoints(rect)
    box = np.intp(box)

    # Order points correctly: top-left, top-right, bottom-right, bottom-left
    def order_points(pts):
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # Top-left
        rect[2] = pts[np.argmax(s)]  # Bottom-right
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # Top-right
        rect[3] = pts[np.argmax(diff)]  # Bottom-left
        return rect

    ordered_box = order_points(box)

    # Compute width and height keeping aspect ratio
    (tl, tr, br, bl) = ordered_box
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)

    max_width = int(max(widthA, widthB))
    max_height = int(max(heightA, heightB))

    # Destination points for top-down view
    dst_pts = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    # Get transformation matrix
    M = cv2.getPerspectiveTransform(ordered_box, dst_pts)

    # Apply perspective transform (but preserving aspect ratio)
    aligned = cv2.warpPerspective(orig, M, (max_width, max_height))

    # Convert to HSV and extract the blue circuit
    hsv = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Find contours of the blue region
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the largest blue contour (assuming it's the circuit)
    if contours:
        circuit_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(circuit_contour)  # Get rectangular bounding box

        # Crop the rectangular circuit region
        circuit = aligned[y:y+h, x:x+w]

        # Save the circuit image
        cv2.imwrite(output_path, circuit)
        print(f"Rectangular circuit saved as {output_path}")
    else:
        print("No blue circuit found!")

# Example usage
align_and_extract_circuit("C:\\Users\\HP\\Desktop\\03-20\\1055861614_2503201812418800.jpg")
