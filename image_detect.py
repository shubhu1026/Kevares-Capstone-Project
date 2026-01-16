from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO("best.pt")

img = 'images/3.jpg'

results = model(img)

for i, r in enumerate(results):
    im_bgr = r.plot()
    im_rgb = Image.fromarray(im_bgr[..., ::-1])

    r.show()

    r.save(filename=f"results{i}.jpg")