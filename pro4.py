import cv2
import pytesseract
import numpy as np


# Tesseract Path (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

image = cv2.imread("image4.jpg.jpeg")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gray = cv2.GaussianBlur(gray,(5,5),0)

thresh = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,
    2
)

custom_config = r'--oem 3 --psm 6'

data = pytesseract.image_to_data(
    thresh,
    output_type=pytesseract.Output.DICT,
    config=custom_config
)

confidence_threshold = 80

n = len(data["text"])

for i in range(n):

    text = data["text"][i]

    if text.strip() == "":
        continue

    conf = int(float(data["conf"][i]))

    if conf >= confidence_threshold:

        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]

        cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.putText(
            image,
            text,
            (x,y-5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,0,255),
            2
        )

        print(f"{text}  Confidence:{conf}")

cv2.imshow("Threshold",thresh)
cv2.imshow("OCR Output",image)

cv2.waitKey(0)
cv2.destroyAllWindows()