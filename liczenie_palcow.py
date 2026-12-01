#!/usr/bin/env python3
"""
Liczenie palców z kamery: okno z obrazem z kamery (odbicie lustrzane) i duża cyfra
równa liczbie wyprostowanych palców wszystkich widocznych dłoni (najwyżej dwie, 0-10).

POCHODZENIE (gotowiec)
  Oficjalny przykład biblioteki cvzone: Examples/HandTrackingExample.py
  https://github.com/cvzone/cvzone  — licencja MIT,
  Copyright (c) 2021 Vizdx LLC, Computer Vision Zone, https://www.computervision.zone/
  Pełny tekst licencji: LICENSE-cvzone.txt obok tego pliku.
  Wykrywanie dłoni i liczenie palców to klasa cvzone.HandTrackingModule.HandDetector
  (findHands + fingersUp) z pakietu cvzone 2.0.0 z PyPI, używana tu jako biblioteka.

CO ZMIENIONO (tylko to, co konieczne, 2026-11-30)
  1. Kciuk: cvzone 2.0.0 (przepisany na MediaPipe Tasks) zawsze podaje typ dłoni
     "Unknown" i liczy kciuk jedną regułą "czubek kciuka na prawo od stawu", więc
     kciuk był liczony dobrze tylko dla jednej ręki / jednego odbicia lustrzanego
     (sprawdzone na zdjęciach). Nowa reguła nie potrzebuje informacji, która to ręka:
     kciuk jest wyprostowany, gdy jego czubek (punkt 4) leży dalej od nasady małego
     palca (punkt 17) niż staw kciuka (punkt 3). Pozostałe cztery palce: bez zmian.
  2. Model hand_landmarker.task: oficjalny adres z dokumentacji MediaPipe, plik
     w katalogu modele/ obok programu (cvzone pobiera go do bieżącego katalogu).
  3. Odbicie lustrzane robione tu (cv2.flip) — w cvzone 2.0.0 parametr flipType
     nic nie robi.
  4. Program wokół przykładu: kamera 0 domyślnie (w przykładzie 2), suma palców
     jako duża cyfra na obrazie (w przykładzie wydruk w konsoli), wyjście q / Esc,
     komunikat po polsku, gdy kamery nie da się otworzyć, tryb --obraz <plik>.
     Usunięto rysowanie odległości (findDistance) — niepotrzebne do liczenia.
  5. (2026-12-01) Cyfra w lewym dolnym rogu obrazu (wcześniej lewy górny), podpowiedź
     „q / Esc” przeniesiona na górę — jak w wersji w przeglądarce (przegladarka/).
"""
import argparse
import math
import os
import sys
import urllib.request

import cv2
from cvzone.HandTrackingModule import HandDetector

PROGRAM_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW_NAME = "Liczenie palcow"


class FingerCounter(HandDetector):
    # Adres z dokumentacji MediaPipe (Hand landmark detection guide for Python).
    MODEL_URL = ("https://huggingface.co/litert-community/"
                 "MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task")
    MODEL_NAME = os.path.join(PROGRAM_DIR, "modele", "hand_landmarker.task")

    def _downloadModel(self):
        os.makedirs(os.path.dirname(self.MODEL_NAME), exist_ok=True)
        if not os.path.exists(self.MODEL_NAME):
            # bez super(): cvzone wypisuje komunikaty na stdout (psułoby wynik --obraz)
            print("Pobieram model rozpoznawania dłoni (ok. 8 MB)...", file=sys.stderr)
            partial = self.MODEL_NAME + ".czesc"  # przerwane pobieranie nie zostawi złego pliku
            urllib.request.urlretrieve(self.MODEL_URL, partial)
            os.replace(partial, self.MODEL_NAME)

    def fingersUp(self, myHand):
        fingers = super().fingersUp(myHand)  # 4 palce: reguła z cvzone bez zmian
        lmList = myHand["lmList"]
        # Kciuk: czubek (4) dalej od nasady małego palca (17) niż staw kciuka (3)
        # = kciuk odchylony od dłoni; działa dla lewej i prawej ręki i w odbiciu.
        tip, joint, pinky_base = lmList[4], lmList[3], lmList[17]
        fingers[0] = 1 if (math.dist(tip[:2], pinky_base[:2])
                           > math.dist(joint[:2], pinky_base[:2])) else 0
        return fingers


def count_fingers(detector, img, draw=True):
    hands, img = detector.findHands(img, draw=draw, flipType=True)
    return sum(detector.fingersUp(hand).count(1) for hand in hands), img


def draw_count(img, count):
    text = str(count)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 5, 12
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    bottom = img.shape[0] - 10  # lewy dolny róg
    cv2.rectangle(img, (10, bottom - 30 - h - base), (40 + w, bottom), (255, 255, 255), cv2.FILLED)
    cv2.putText(img, text, (25, bottom - 15 - base), font, scale, (0, 0, 200), thick, cv2.LINE_AA)
    cv2.putText(img, "q / Esc - wyjscie", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def run_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"Nie mogę wczytać obrazu: {path}", file=sys.stderr)
        return 2
    detector = FingerCounter(maxHands=2)
    count, _ = count_fingers(detector, img, draw=False)
    print(count)
    return 0


def run_camera(camera):
    cap = cv2.VideoCapture(camera)
    ok, img = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        print(f"Nie udało się otworzyć kamery nr {camera}. Sprawdź, czy kamera jest "
              "podłączona i nie używa jej inny program, albo podaj inny numer, "
              "np.: ./uruchom.sh 1", file=sys.stderr)
        return 1
    detector = FingerCounter(maxHands=2)
    while ok:
        img = cv2.flip(img, 1)  # odbicie lustrzane
        count, img = count_fingers(detector, img)
        draw_count(img, count)
        cv2.imshow(WINDOW_NAME, img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # q albo Esc
            break
        try:
            visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        except cv2.error:  # Qt w OpenCV 5.1 rzuca błąd, gdy okno już zamknięto
            visible = 0
        if visible < 1:
            break  # okno zamknięte krzyżykiem / skrótem menedżera okien
        ok, img = cap.read()
    if not ok:
        print("Kamera przestała podawać obraz.", file=sys.stderr)
    cap.release()
    cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Liczy wyprostowane palce przed kamerą i pokazuje cyfrę na obrazie.")
    parser.add_argument("kamera", nargs="?", type=int, default=0,
                        help="numer kamery (domyślnie 0 = kamera wbudowana)")
    parser.add_argument("--obraz", metavar="PLIK",
                        help="zamiast kamery: policz palce na jednym zdjęciu, wypisz liczbę i zakończ")
    args = parser.parse_args()
    if args.obraz:
        return run_image(args.obraz)
    return run_camera(args.kamera)


if __name__ == "__main__":
    sys.exit(main())
