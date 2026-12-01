"""Sprawdzenie liczenia palców na zdjęciach (python -m unittest z katalogu projektu)."""
import os
import subprocess
import sys
import unittest

import cv2

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from liczenie_palcow import FingerCounter, count_fingers  # noqa: E402

IMAGES = os.path.join(PROJECT_DIR, "testy", "obrazy")
# plik -> oczekiwana liczba wyprostowanych palców (opis zdjęć: testy/ZRODLA.md)
EXPECTED = {
    "flickr_dwie_piesci.jpg": 0,
    "google_pointing_up.jpg": 1,
    "google_thumbs_up.jpg": 1,
    "google_victory.jpg": 2,
    "commons_cztery_palce.jpg": 4,
    "commons_dlon_otwarta.jpg": 5,
}


class TestCounting(unittest.TestCase):
    def check(self, mirror):
        for name, expected in EXPECTED.items():
            with self.subTest(zdjecie=name, lustro=mirror):
                path = os.path.join(IMAGES, name)
                if not os.path.exists(path):
                    # zdjęcia o niepewnej licencji nie są w repozytorium (testy/ZRODLA.md)
                    self.skipTest(f"brak pliku {name}")
                img = cv2.imread(path)
                self.assertIsNotNone(img, name)
                if mirror:
                    img = cv2.flip(img, 1)
                count, _ = count_fingers(FingerCounter(maxHands=2), img, draw=False)
                self.assertEqual(count, expected)

    def test_photos(self):
        self.check(mirror=False)

    def test_photos_mirrored(self):
        # w odbiciu lustrzanym lewa dłoń wygląda jak prawa — wynik ma być ten sam
        self.check(mirror=True)

    def test_cli_image_mode(self):
        out = subprocess.run(
            [sys.executable, os.path.join(PROJECT_DIR, "liczenie_palcow.py"),
             "--obraz", os.path.join(IMAGES, "commons_dlon_otwarta.jpg")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "5")

    def test_cli_missing_image(self):
        out = subprocess.run(
            [sys.executable, os.path.join(PROJECT_DIR, "liczenie_palcow.py"),
             "--obraz", os.path.join(IMAGES, "nie_ma_takiego.jpg")],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 2)
        self.assertIn("Nie mogę wczytać obrazu", out.stderr)


class TestDrawCount(unittest.TestCase):
    def test_count_in_bottom_left_corner(self):
        import numpy as np
        from liczenie_palcow import draw_count

        img = np.zeros((480, 640, 3), np.uint8)
        draw_count(img, 7)
        h, w = img.shape[:2]
        white = (img == 255).all(axis=2)
        white[:40] = False  # pomijamy podpowiedź „q / Esc” na górze
        tile = np.argwhere(white)  # biała płytka pod cyfrą
        top, left = tile.min(axis=0)
        bottom, right = tile.max(axis=0)
        self.assertLess(left, 20)
        self.assertGreater(bottom, h - 20)
        self.assertGreater(top, h // 2)  # cała płytka w dolnej połowie
        self.assertLess(right, w // 2)  # i w lewej połowie


class TestWindowClosed(unittest.TestCase):
    """Okno zamknięte krzyżykiem / skrótem menedżera okien: backend Qt w OpenCV 5.1
    rzuca wtedy cv2.error z getWindowProperty zamiast zwrócić 0 (sprawdzone pod Xvfb)."""

    def test_closed_window_ends_cleanly(self):
        import numpy as np
        from unittest import mock
        import liczenie_palcow as lp

        frame = np.zeros((48, 64, 3), np.uint8)
        cap = mock.Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, frame)
        closed = cv2.error("NULL guiReceiver (please create a window)")
        with mock.patch.object(lp.cv2, "VideoCapture", return_value=cap), \
                mock.patch.object(lp, "FingerCounter"), \
                mock.patch.object(lp, "count_fingers", side_effect=lambda d, img: (0, img)), \
                mock.patch.object(lp.cv2, "imshow"), \
                mock.patch.object(lp.cv2, "waitKey", return_value=-1), \
                mock.patch.object(lp.cv2, "getWindowProperty", side_effect=closed), \
                mock.patch.object(lp.cv2, "destroyAllWindows") as destroy:
            rc = lp.run_camera(0)
        self.assertEqual(rc, 0)
        cap.release.assert_called_once()
        destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
