"""Zapisuje punkty dłoni (MediaPipe Hand Landmarker, ten sam detektor co liczenie_palcow.py)
dla zdjęć testowych — zwykłych i w odbiciu lustrzanym — do małych plików JSON w testy/punkty/.
Na nich test wersji w przeglądarce (testy/liczenie.test.mjs, `node --test testy/`) sprawdza,
że moduł JS liczy tak samo jak Python, bez przeglądarki i bez samych zdjęć.

Uruchomienie (z katalogu projektu):  .venv/bin/python -m testy.zapisz_punkty
Zdjęć spoza repozytorium (testy/ZRODLA.md) może brakować — wtedy plik JSON zostaje bez zmian.
"""
import json
import os
import sys

import cv2

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from liczenie_palcow import FingerCounter, count_fingers  # noqa: E402
from testy.test_liczenie import EXPECTED, IMAGES  # noqa: E402

OUT_DIR = os.path.join(PROJECT_DIR, "testy", "punkty")


def detect(img):
    """Liczba palców z wersji w Pythonie + surowe punkty (x, y, z znormalizowane) z tego samego wywołania."""
    detector = FingerCounter(maxHands=2)
    original = detector.detector.detect_for_video
    captured = {}

    def spy(image, timestamp):
        captured["result"] = original(image, timestamp)
        return captured["result"]

    detector.detector.detect_for_video = spy
    try:
        count, _ = count_fingers(detector, img, draw=False)
    finally:
        detector.detector.close()  # bez zamykania kolejne detektory potrafiły się zawiesić
    hands = [[{"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand]
             for hand in captured["result"].hand_landmarks]
    return count, hands


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, expected in EXPECTED.items():
        path = os.path.join(IMAGES, name)
        img = cv2.imread(path)
        if img is None:
            print(f"pomijam {name}: brak pliku", file=sys.stderr)
            continue
        height, width = img.shape[:2]
        data = {"image": name, "expected": expected, "width": width, "height": height}
        for key, frame in (("normal", img), ("mirrored", cv2.flip(img, 1))):
            count, hands = detect(frame)
            data[key] = {"python_count": count, "hands": hands}
        out = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
            f.write("\n")
        print(f"{name}: oczekiwane {expected}, Python {data['normal']['python_count']} "
              f"/ lustro {data['mirrored']['python_count']} -> {os.path.relpath(out, PROJECT_DIR)}")


if __name__ == "__main__":
    main()
