"""Wzorzec dla trybu „Emocje” wersji w przeglądarce: gotowy przykład OpenCV Zoo puszczony na kadrach testowych.

Używa klas przykładu `facial_expression_recognition` z OpenCV Zoo (`YuNet` z `yunet.py`
i `FacialExpressionRecog` z `facial_fer_model.py`, przypięta rewizja, pliki bez zmian) przez `cv2` z `.venv`
na kadrach 1280×720 złożonych z 7 zdjęć z Wikimedia Commons i zapisuje `testy/emocje/wzorzec.json`.
Dla każdego kadru są tam dwa wyniki:

  - `example` — przykład dokładnie tak, jak liczy go jego `demo.py` (funkcja `process`): detektor twarzy
    na całym kadrze w pełnej rozdzielczości, potem model mimiki dla każdej twarzy;
  - `coarse` / `fine` / `face` / `result` — te same klasy przykładu, ale klatka podana detektorowi tak, jak musi
    ją podać przeglądarka. Plik ONNX detektora ma stałe wejście 1×3×640×640 (cv2 umie przeliczyć sieć na inny
    rozmiar, onnxruntime-web nie), więc: (1) detektor dostaje kadr zmniejszony do pola 640×640 (`coarse`);
    (2) gdy wybrana twarz wychodzi przez to mała (niższa niż REFINE_BELOW px na wejściu detektora), detektor
    dostaje jeszcze wycinek 640×640 z kadru w pełnej rozdzielczości wokół tej twarzy (`fine`) — punkty małych
    twarzy są wtedy wyraźnie dokładniejsze; (3) model mimiki dostaje twarz wyciętą z pełnego kadru, jak
    w przykładzie. To jest wzorzec, z którym porównuje się wersję w JS: to samo przygotowanie klatki, więc
    różnica oznacza błąd w JS.
  Wynik przykładu zależy od skali i położenia twarzy na wejściu detektora (przesunięcie kadru o 1 piksel
  potrafi zmienić prawdopodobieństwo o kilkanaście punktów), dlatego `example` i `result` różnią się między
  sobą — oba są w pliku, żeby było to widać.

W pliku jest też `obraz`: sztuczne obrazy z wzoru i wyniki `cv2.resize` / wycinka / `cv2.warpAffine` na nich
(wybrane piksele) — do testu przygotowania obrazu w JS.

Na tym pliku `testy/emocje.test.mjs` (`node --test testy/`) sprawdza moduł `przegladarka/emocje.js`
bez przeglądarki i bez samych zdjęć. Zdjęć nie ma w repozytorium (`testy/ZRODLA.md` — autorzy, licencje,
adresy, sumy SHA-256); do repozytorium wchodzą tylko liczby.

Uruchomienie (z katalogu projektu, po `./uruchom-przegladarka.sh --pobierz`, które pobiera modele):

    .venv/bin/python -m testy.zapisz_emocje --zoo KATALOG_PRZYKLADU --zdjecia KATALOG_ZDJEC [--kadry KATALOG]
    .venv/bin/python -m testy.zapisz_emocje --zoo KATALOG_PRZYKLADU --kadr PLIK.png [PLIK.png …]

  KATALOG_PRZYKLADU — `facial_fer_model.py` i `yunet.py` z rewizji ZOO_REVISION (ścieżki w ZOO_FILES);
  KATALOG_ZDJEC     — oryginały zdjęć zapisane jako angry.jpg, disgust.jpg, … (adresy w testy/ZRODLA.md);
  --kadry KATALOG   — dodatkowo zapisuje kadry PNG (poza repozytorium!), np. dla sztucznej kamery Chromium;
  --kadr PLIK       — zamiast zapisywać wzorzec liczy podane obrazy (np. klatkę zdjętą z przeglądarki)
                      i wypisuje wynik każdego jako jedną linię JSON.
Skrypt sprawdza sumy SHA-256 plików przykładu, modeli i zdjęć — przy niezgodności kończy się błędem.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys

import cv2 as cv
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_FILE = os.path.join(PROJECT_DIR, "testy", "emocje", "wzorzec.json")

ZOO_REPOSITORY = "https://github.com/opencv/opencv_zoo"
ZOO_REVISION = "25f423d0e04c31a17254620e58febd7386da523b"
# plik: (ścieżka w repozytorium przykładu, SHA-256)
ZOO_FILES = {
    "facial_fer_model.py": ("models/facial_expression_recognition/facial_fer_model.py",
                            "81e7664748753329930117ad83fbf245ac31bacc5fa3eb5bd25efd6528fa4104"),
    "yunet.py": ("models/face_detection_yunet/yunet.py",
                 "8115b70ce52f514958d9df23fded86729880aec02ee38f0ea18feebce360099a"),
}
# te same pliki i sumy co w uruchom-przegladarka.sh
MODELS = {
    "detector": ("modele/face_detection_yunet_2023mar.onnx",
                 "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "expression": ("modele/facial_expression_recognition_mobilefacenet_2022july.onnx",
                   "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"),
}
# kolejność klas modelu (FacialExpressionRecog.getDesc w przykładzie)
CLASSES = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
# zdjęcie (nazwa = mina, którą ma pokazywać) → SHA-256 oryginału z Wikimedia Commons (testy/ZRODLA.md)
PHOTOS = {
    "angry": "52f81df3da796f675896ef503cfd60ec3d0906d35357a85df6e65c6cccb64136",
    "disgust": "21261fa6d4b6eebb139067475f16c95c40da40c4e6bcec985fca73667f9a6739",
    "fearful": "a4837894b098482792ec09293a9aa0628caf90503104840e9aa709f2f18ea0ba",
    "happy": "9064c2a27aa6a05451e211023b4a1464c9e49c3b3e9621473225b3c84b46b722",
    "neutral": "ec0717bd2551daa06d4097c9a12cbfd0cc027c1ca6d78275fceb974c7adcd0d9",
    "sad": "d3c06e56b23a3196e488eb0c0a77475fe20d50df378c53a134f32dcdd95b453d",
    "surprised": "f85871c9edda05af73db493fd5c6e78db5a3d77a6eaf62db410d7adcd78cd82a",
}

# Kadr jak z kamery: 1280×720, szare tło, zdjęcie zmniejszone do podanej wysokości i wstawione tak,
# żeby jego środek wypadł w podanej kolumnie (w pionie na środku).
FRAME_WIDTH, FRAME_HEIGHT = 1280, 720
BACKGROUND = 128
# nazwa kadru, mina, którą ma pokazywać wybrana twarz (None = brak twarzy), [(zdjęcie, wysokość, środek x)]
CASES = [
    ("angry", "angry", [("angry", 720, 640)]),
    ("disgust", "disgust", [("disgust", 720, 640)]),
    ("fearful", "fearful", [("fearful", 720, 640)]),
    ("happy", "happy", [("happy", 720, 640)]),
    ("neutral", "neutral", [("neutral", 720, 640)]),
    ("sad", "sad", [("sad", 720, 640)]),
    ("surprised", "surprised", [("surprised", 720, 640)]),
    ("pusty", None, []),
    # mniejsza twarz po lewej, większa po prawej — program ma wybrać większą
    ("dwie_twarze", "happy", [("neutral", 400, 300), ("happy", 720, 900)]),
]

# Przygotowanie klatki jak w przeglądarce — te same stałe i reguły co w przegladarka/emocje.js
DETECTOR_SIZE = 640       # stałe wejście pliku ONNX detektora (1×3×640×640)
STRIDES = (8, 16, 32)
REFINE_BELOW = 160        # twarz niższa niż tyle px na wejściu detektora → drugie przejście na wycinku 1:1
SAME_FACE_OVERLAP = 0.3   # twarz z wycinka musi pokrywać się z twarzą z pierwszego przejścia co najmniej tak
# do JSON-a idą tylko komórki detektora z wynikiem ≥ RAW_SCORE_FLOOR, najwyżej RAW_LIMIT na skalę
# (komórki powyżej 0,8 progu detektora wchodzą zawsze)
RAW_SCORE_FLOOR = 0.02
RAW_LIMIT = 16


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked(path, expected, what):
    if not os.path.isfile(path):
        sys.exit(f"Brak pliku: {path} ({what})")
    if sha256(path) != expected:
        sys.exit(f"Plik {path} ma inną sumę SHA-256 niż oczekiwana ({what}) — nie używam go.")
    return path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rounded(values, digits=6):
    """Liczby do JSON-a: tyle cyfr znaczących, ile potrzeba testom (plik ma być mały)."""
    return [float(f"{float(v):.{digits}g}") for v in np.asarray(values, dtype=np.float64).ravel()]


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64).ravel()
    e = np.exp(z - z.max())
    return e / e.sum()


def make_frame(layout, photos):
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), BACKGROUND, np.uint8)
    for name, height, center_x in layout:
        photo = photos[name]
        width = round(photo.shape[1] * height / photo.shape[0])
        small = cv.resize(photo, (width, height), interpolation=cv.INTER_AREA)
        x0 = center_x - width // 2
        y0 = (FRAME_HEIGHT - height) // 2
        if x0 < 0 or x0 + width > FRAME_WIDTH or y0 < 0:
            sys.exit(f"Zdjęcie {name} nie mieści się w kadrze (x {x0}..{x0 + width}).")
        frame[y0:y0 + height, x0:x0 + width] = small
    return frame


def fit_to_detector(frame):
    """Pierwsze przejście: kadr zmniejszony tak, żeby zmieścił się w 640×640 (proporcje zachowane, nigdy
    nie powiększany), w lewym górnym rogu, reszta czarna — emocje.js: detectorInput."""
    height, width = frame.shape[:2]
    scale = min(DETECTOR_SIZE / width, DETECTOR_SIZE / height, 1.0)
    new_w, new_h = int(width * scale + 0.5), int(height * scale + 0.5)
    small = frame if scale == 1.0 else cv.resize(frame, (new_w, new_h), interpolation=cv.INTER_AREA)
    padded = cv.copyMakeBorder(small, 0, DETECTOR_SIZE - new_h, 0, DETECTOR_SIZE - new_w, cv.BORDER_CONSTANT, value=0)
    return padded, scale


def refine_window(face, width, height):
    """Drugie przejście: lewy górny róg wycinka 640×640 (piksele kadru 1:1) ze środkiem w środku twarzy,
    dosunięty tak, żeby nie wychodził poza kadr — emocje.js: refineWindow."""
    def corner(center, limit):
        return int(min(max(math.floor(center - DETECTOR_SIZE / 2 + 0.5), 0), max(limit - DETECTOR_SIZE, 0)))
    return corner(face[0] + face[2] / 2, width), corner(face[1] + face[3] / 2, height)


def window_to_detector(frame, x0, y0):
    """Wycinek kadru od (x0, y0), bez zmiany skali; poza kadrem czerń — emocje.js: windowInput."""
    crop = frame[y0:y0 + DETECTOR_SIZE, x0:x0 + DETECTOR_SIZE]
    return cv.copyMakeBorder(crop, 0, DETECTOR_SIZE - crop.shape[0], 0, DETECTOR_SIZE - crop.shape[1],
                             cv.BORDER_CONSTANT, value=0)


def overlap(a, b):
    """Pole części wspólnej przez pole sumy dwóch ramek (x, y, szerokość, wysokość) — emocje.js: boxOverlap."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    common = width * height if width > 0 and height > 0 else 0.0
    return common / (a[2] * a[3] + b[2] * b[3] - common)


def largest_face(faces):
    """Reguła programu (emocje.js: selectFace bez poprzedniej twarzy): największe pole ramki."""
    if len(faces) == 0:
        return None
    return int(np.argmax(faces[:, 2] * faces[:, 3]))


class Example:
    """Klasy przykładu OpenCV Zoo używane tak jak w jego demo.py, plus podgląd surowych liczb."""

    def __init__(self, zoo_dir):
        fer_module = load_module("facial_fer_model", checked(
            os.path.join(zoo_dir, "facial_fer_model.py"), ZOO_FILES["facial_fer_model.py"][1], "przykład OpenCV Zoo"))
        yunet_module = load_module("yunet", checked(
            os.path.join(zoo_dir, "yunet.py"), ZOO_FILES["yunet.py"][1], "przykład OpenCV Zoo"))
        detector_path = checked(os.path.join(PROJECT_DIR, MODELS["detector"][0]), MODELS["detector"][1], "model")
        expression_path = checked(os.path.join(PROJECT_DIR, MODELS["expression"][0]), MODELS["expression"][1], "model")
        # jak w demo.py: YuNet z ustawieniami domyślnymi przykładu, FacialExpressionRecog na CPU
        self.detect_model = yunet_module.YuNet(modelPath=detector_path)
        self.fer_model = fer_module.FacialExpressionRecog(modelPath=expression_path)
        self.raw_net = cv.dnn.readNet(detector_path)
        # przykład zwraca tylko numer klasy — surowe wyjście sieci podglądamy w _postprocess
        self.last_output = None
        original = self.fer_model._postprocess

        def spy(output_blob):
            self.last_output = np.array(output_blob[0], dtype=np.float64).ravel()
            return original(output_blob)

        self.fer_model._postprocess = spy

    def detect(self, image):
        """demo.py: detect_model.setInputSize([w, h]); detect_model.infer(frame)."""
        height, width = image.shape[:2]
        self.detect_model.setInputSize([width, height])
        return self.detect_model.infer(image)

    def classify(self, frame, face_points):
        """demo.py: fer_model.infer(frame, face_points[:-1]) — z zachowaniem surowego wyjścia sieci."""
        index = int(self.fer_model.infer(frame, np.asarray(face_points[:-1], dtype=np.float32))[0])
        logits = self.last_output
        return {"class": CLASSES[index], "logits": rounded(logits), "probabilities": rounded(softmax(logits))}

    def process(self, frame):
        """demo.py: process(detect_model, fer_model, frame) — przykład bez zmian, na całym kadrze."""
        dets = self.detect(frame)
        return dets, [self.classify(frame, face_points) for face_points in dets]

    def alignment(self, face_points):
        """Przekształcenie z wyrównanej twarzy 112×112 do kadru: u = a·x + b·y + tx, v = −b·x + a·y + ty."""
        align = self.fer_model._align_model
        landmarks = np.asarray(face_points[4:14], dtype=np.float32).reshape(-1, 2)
        _, trans = align.get_similarity_transform_for_cv2(landmarks, align._std_points)
        inverse = np.linalg.inv(trans)
        return [inverse[0, 0], inverse[1, 0], inverse[2, 0], inverse[2, 1]]

    def raw_detector_outputs(self, image640):
        names = [f"{kind}_{stride}" for kind in ("cls", "obj", "bbox", "kps") for stride in STRIDES]
        self.raw_net.setInput(cv.dnn.blobFromImage(image640))
        outputs = self.raw_net.forward(names)
        return {name: np.array(out, dtype=np.float32) for name, out in zip(names, outputs)}

    def sparse_outputs(self, image640):
        """Surowe wyjścia detektora ograniczone do komórek, które mają jakikolwiek wynik (reszta w teście = 0)."""
        raw = self.raw_detector_outputs(image640)
        threshold = self.detect_model._confThreshold
        sparse = {}
        for stride in STRIDES:
            cls = raw[f"cls_{stride}"].reshape(-1)
            obj = raw[f"obj_{stride}"].reshape(-1)
            bbox = raw[f"bbox_{stride}"].reshape(-1, 4)
            kps = raw[f"kps_{stride}"].reshape(-1, 10)
            score = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
            ranked = [int(i) for i in np.argsort(-score, kind="stable") if score[i] >= RAW_SCORE_FLOOR]
            above = sum(1 for i in ranked if score[i] >= threshold * 0.8)
            order = sorted(ranked[:max(RAW_LIMIT, above)])
            sparse[str(stride)] = {
                "cells": int(cls.size),
                "index": order,
                "cls": rounded(cls[order], 9),
                "obj": rounded(obj[order], 9),
                "bbox": [rounded(bbox[i], 9) for i in order],
                "kps": [rounded(kps[i], 9) for i in order],
            }
        return sparse

    def browser_pipeline(self, frame, with_raw=True):
        """Te same klasy przykładu, klatka podana detektorowi tak jak w przeglądarce (emocje.js / tryb-emocje.js)."""
        height, width = frame.shape[:2]
        # 1. przejście: cały kadr zmniejszony do pola 640×640
        padded, scale = fit_to_detector(frame)
        dets640 = self.detect(padded)
        faces = dets640.copy()
        if len(faces):
            faces[:, :14] /= scale
        selected = largest_face(faces)
        out = {"coarse": {"scale": scale, "faces640": faces_to_list(dets640), "faces": faces_to_list(faces),
                          "selected": selected},
               "fine": None, "face": None}
        if with_raw:
            out["coarse"]["raw"] = self.sparse_outputs(padded)
        if selected is None:
            return out
        face = faces[selected]
        # 2. przejście tylko dla małej twarzy: wycinek kadru 1:1 wokół niej
        if scale < 1 and face[3] * scale < REFINE_BELOW:
            x0, y0 = refine_window(face, width, height)
            window = window_to_detector(frame, x0, y0)
            fine640 = self.detect(window)
            fine = fine640.copy()
            if len(fine):
                fine[:, [0, 4, 6, 8, 10, 12]] += x0
                fine[:, [1, 5, 7, 9, 11, 13]] += y0
            overlaps = [overlap(candidate, face) for candidate in fine]
            best = int(np.argmax(overlaps)) if overlaps else None
            if best is not None and overlaps[best] < SAME_FACE_OVERLAP:
                best = None
            out["fine"] = {"window": [x0, y0], "faces640": faces_to_list(fine640), "faces": faces_to_list(fine),
                           "selected": best}
            if with_raw:
                out["fine"]["raw"] = self.sparse_outputs(window)
            if best is not None:
                face = fine[best]
        out["face"] = rounded(face, 7)
        out["aligned_to_frame"] = rounded(self.alignment(face), 9)
        out["result"] = self.classify(frame, face)
        return out


def faces_to_list(faces, digits=7):
    return [rounded(face, digits) for face in faces]


def pattern_image(width, height):
    """Sztuczny obraz RGB z wzoru (ten sam wzór jest w testy/emocje.test.mjs)."""
    y, x = np.mgrid[0:height, 0:width]
    channels = [(x * 3 + y * 5 + c * 40 + ((x >> 3) ^ (y >> 3)) * 9) & 255 for c in range(3)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def image_checks(example):
    """Przygotowanie obrazu liczone przez cv2 na sztucznych obrazach — wzorzec dla tych samych kroków w JS."""
    checks = {"pattern": "(x*3 + y*5 + c*40 + ((x>>3) ^ (y>>3))*9) & 255, c = 0 (R), 1 (G), 2 (B)",
              "fit": [], "window": [], "warp": []}
    positions = [(i * 7919 + 13) % (DETECTOR_SIZE * DETECTOR_SIZE) for i in range(96)]
    for width, height in ((1280, 720), (960, 540), (640, 480), (500, 700), (1920, 1080)):
        bgr = cv.cvtColor(pattern_image(width, height), cv.COLOR_RGB2BGR)
        padded, scale = fit_to_detector(bgr)
        checks["fit"].append({
            "width": width, "height": height, "scale": scale, "positions": positions,
            # wartości BGR w wybranych pikselach obrazu 640×640 (to, co idzie do detektora)
            "bgr": [[int(v) for v in padded.reshape(-1, 3)[p]] for p in positions],
        })
    for width, height, face in ((1280, 720, (600.0, 300.0, 120.0, 150.0)), (1280, 720, (20.0, 10.0, 90.0, 120.0)),
                                (1280, 720, (1150.0, 600.0, 100.0, 110.0)), (960, 540, (400.0, 200.0, 80.0, 100.0))):
        bgr = cv.cvtColor(pattern_image(width, height), cv.COLOR_RGB2BGR)
        x0, y0 = refine_window(face, width, height)
        window = window_to_detector(bgr, x0, y0)
        checks["window"].append({
            "width": width, "height": height, "face": list(face), "window": [x0, y0], "positions": positions,
            "bgr": [[int(v) for v in window.reshape(-1, 3)[p]] for p in positions],
        })
    align = example.fer_model._align_model
    std = np.array(align._std_points, dtype=np.float64)
    face_positions = [(i * 131 + 7) % (112 * 112) for i in range(160)]
    for width, height, angle, zoom, shift in ((640, 480, 12.0, 2.1, (180.0, 90.0)),
                                              (1280, 720, -7.0, 3.4, (420.0, 160.0)),
                                              (320, 240, 25.0, 0.9, (100.0, 40.0))):
        bgr = cv.cvtColor(pattern_image(width, height), cv.COLOR_RGB2BGR)
        theta = np.deg2rad(angle)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        landmarks = (std @ rotation.T) * zoom + np.array(shift)
        aligned_rgb = cv.cvtColor(align.get_align_image(bgr, landmarks.copy()), cv.COLOR_BGR2RGB)
        checks["warp"].append({
            "width": width, "height": height,
            "landmarks": [rounded(p, 9) for p in landmarks],
            "positions": face_positions,
            # wartości RGB w wybranych pikselach wyrównanej twarzy 112×112
            "rgb": [[int(v) for v in aligned_rgb.reshape(-1, 3)[p]] for p in face_positions],
        })
    return checks


def summary(result):
    return f"{result['class']} {max(result['probabilities']):.4f}" if result else "brak twarzy"


def single_frames(example, paths):
    """--kadr: wynik dla podanych obrazów (np. klatki zdjętej z przeglądarki), jedna linia JSON na obraz."""
    for path in paths:
        frame = cv.imread(path, cv.IMREAD_COLOR)
        if frame is None:
            sys.exit(f"Nie mogę wczytać obrazu {path}")
        dets, results = example.process(frame)
        selected = largest_face(dets)
        browser = example.browser_pipeline(frame, with_raw=False)
        print(json.dumps({
            "file": os.path.basename(path), "width": frame.shape[1], "height": frame.shape[0],
            "example": results[selected] if selected is not None else None,
            "passes": 0 if browser["face"] is None else (2 if browser["fine"] else 1),
            "result": browser.get("result"),
        }))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zoo", required=True, help="katalog z facial_fer_model.py i yunet.py przykładu OpenCV Zoo")
    parser.add_argument("--zdjecia", help="katalog z oryginałami zdjęć (angry.jpg, disgust.jpg, …)")
    parser.add_argument("--kadry", help="katalog (poza repozytorium), do którego zapisać kadry PNG")
    parser.add_argument("--kadr", nargs="+", help="obrazy do policzenia zamiast zapisu wzorca")
    args = parser.parse_args()

    example = Example(args.zoo)
    if args.kadr:
        single_frames(example, args.kadr)
        return
    if not args.zdjecia:
        parser.error("podaj --zdjecia KATALOG albo --kadr PLIK")
    if args.kadry and os.path.abspath(args.kadry).startswith(PROJECT_DIR + os.sep):
        sys.exit("Kadry zawierają zdjęcia — zapisz je poza katalogiem repozytorium.")

    photos = {}
    for name, digest in PHOTOS.items():
        path = checked(os.path.join(args.zdjecia, name + ".jpg"), digest, "zdjęcie testowe, testy/ZRODLA.md")
        photos[name] = cv.imread(path, cv.IMREAD_COLOR)
        if photos[name] is None:
            sys.exit(f"Nie mogę wczytać zdjęcia {path}")
    if args.kadry:
        os.makedirs(args.kadry, exist_ok=True)

    cases = []
    for name, expected, layout in CASES:
        frame = make_frame(layout, photos)
        if args.kadry:
            cv.imwrite(os.path.join(args.kadry, name + ".png"), frame)
        dets, results = example.process(frame)
        selected = largest_face(dets)
        case = {"name": name, "expected": expected, "layout": [list(item) for item in layout],
                "example": {"faces": faces_to_list(dets), "results": results, "selected": selected}}
        case.update(example.browser_pipeline(frame))
        cases.append(case)
        passes = 0 if case["face"] is None else (2 if case["fine"] else 1)
        print(f"{name:12s} mina {str(expected):10s} | przykład na pełnym kadrze: {len(dets)} twarz(e), "
              f"{summary(results[selected] if selected is not None else None)} | jak w przeglądarce "
              f"({passes} przejście/a detektora): {summary(case.get('result'))}")

    data = {
        "generator": "testy/zapisz_emocje.py",
        "opencv": cv.__version__,
        "example": {"repository": ZOO_REPOSITORY, "revision": ZOO_REVISION,
                    "files": {name: {"path": path, "sha256": digest} for name, (path, digest) in ZOO_FILES.items()}},
        "models": {key: {"path": path, "sha256": digest} for key, (path, digest) in MODELS.items()},
        "classes": CLASSES,
        # progi detektora: ustawienia domyślne klasy YuNet z przykładu (tak tworzy ją demo.py)
        "detector": {"size": DETECTOR_SIZE, "strides": list(STRIDES),
                     "score_threshold": example.detect_model._confThreshold,
                     "nms_threshold": example.detect_model._nmsThreshold,
                     "top_k": example.detect_model._topK,
                     "refine_below": REFINE_BELOW, "same_face_overlap": SAME_FACE_OVERLAP,
                     "raw_score_floor": RAW_SCORE_FLOOR},
        "frame": {"width": FRAME_WIDTH, "height": FRAME_HEIGHT, "background": BACKGROUND},
        "cases": cases,
        "obraz": image_checks(example),
    }
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
        f.write("\n")
    print(f"zapisano {os.path.relpath(OUT_FILE, PROJECT_DIR)} ({os.path.getsize(OUT_FILE)} B)")


if __name__ == "__main__":
    main()
