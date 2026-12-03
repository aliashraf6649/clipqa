# Read frames from a clip as a JPG image
from pathlib import Path
import cv2

def sample_frames(video: Path, every: float = 2.0) -> list[tuple[float, bytes]]:
    # One frame every `every` seconds from the start, as (time in seconds, JPEG bytes).
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    step = round(fps * every)
    samples, index = [], 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if index % step == 0:
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            samples.append((index / fps, jpeg.tobytes()))
        index += 1
    capture.release()
    return samples