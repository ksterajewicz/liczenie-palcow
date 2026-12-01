# Liczenie palców

Okno z obrazem z kamery (jak w lustrze). Pokazujesz dłonie, a w lewym górnym rogu
pojawia się duża cyfra: ile palców jest wyprostowanych (najwyżej dwie dłonie, czyli 0–10).

Program to gotowy przykład z biblioteki **cvzone** (licencja MIT,
https://github.com/cvzone/cvzone, plik `Examples/HandTrackingExample.py`) z najmniejszymi
koniecznymi poprawkami pod aktualne wersje bibliotek. Dłonie wykrywa gotowy model Google
**MediaPipe Hand Landmarker** — nic tu nie jest trenowane. Co dokładnie zmieniono,
opisuje nagłówek pliku `liczenie_palcow.py`.

## Wersja w przeglądarce (localhost)

```bash
./uruchom-przegladarka.sh
```

Skrypt przy pierwszym uruchomieniu pobiera bibliotekę MediaPipe i model dłoni (ok. 23 MB,
sumy SHA-256 sprawdzane), startuje serwer tylko na `127.0.0.1` i podaje adres
`http://localhost:8765/`. Strona: `przegladarka/` (`index.html`, `aplikacja.js` — przykład
MediaPipe dla web, `liczenie.js` — liczenie palców). Ctrl+C kończy.

## Uruchomienie (Arch Linux, Python 3.14)

```bash
cd ~/ścieżka/do/liczenie-palcow
./uruchom.sh
```

- Za pierwszym razem skrypt tworzy środowisko `.venv` w tym katalogu i instaluje biblioteki
  z `requirements.txt` (ok. 850 MB, kilka minut), a przy pierwszym starcie programu pobiera
  model dłoni (ok. 8 MB) do `modele/`. Kolejne uruchomienia startują od razu.
- Inna kamera: `./uruchom.sh 1` (domyślnie 0 = kamera wbudowana).
- **Wyjście:** klawisz `q` albo `Esc` (okno musi być aktywne) albo zamknięcie okna.
- Gdy kamery nie da się otworzyć, program pisze to po polsku i kończy się.

## Tryb sprawdzający bez kamery

```bash
./uruchom.sh --obraz zdjecie.jpg
```

Liczy palce na jednym zdjęciu, wypisuje samą liczbę i kończy. Przydaje się do diagnozy:
gdy okno nie działa, można sprawdzić, czy samo liczenie działa.

Test na zdjęciach z katalogu `testy/obrazy/` (źródła i licencje: `testy/ZRODLA.md`):

```bash
.venv/bin/python -m unittest testy.test_liczenie -v
```

## Jak liczy (i kiedy się myli)

- Palec wskazujący, środkowy, serdeczny i mały: wyprostowany, gdy jego czubek jest
  **wyżej na obrazie** niż drugi staw (reguła z gotowca). Dlatego dłoń trzymaj
  **palcami do góry**, wnętrzem albo grzbietem do kamery. Dłoń skierowana w dół albo
  trzymana poziomo daje złe wyniki.
- Kciuk: wyprostowany, gdy jego czubek jest dalej od nasady małego palca niż staw kciuka
  (poprawka — reguła z gotowca liczyła kciuk dobrze tylko dla jednej ręki). Kciuk
  przyciśnięty luźno do dłoni bywa liczony różnie.
- Dłoń bokiem do kamery, słabe światło, ciemne tło za dłonią, dłoń częściowo poza kadrem
  albo bardzo daleko — model może jej nie wykryć albo pomylić palce.

## NIEPEWNE: okno pod Waylandem (Hyprland)

Tego nie dało się sprawdzić na serwerze bez ekranu i kamery. Biblioteka OpenCV
z `pip` (opencv-python 5.1.0.95) rysuje okno przez Qt 5 i ma w sobie tylko wtyczkę
`xcb` (X11) — sprawdzone w zainstalowanej paczce: jest `cv2/qt/plugins/platforms/libqxcb.so`,
nie ma wtyczki `wayland`. Dlatego:

- `uruchom.sh` ustawia `QT_QPA_PLATFORM=xcb`, a okno otwiera się przez **XWayland**.
  W Hyprlandzie XWayland jest domyślnie włączony; gdy w konfiguracji jest
  `xwayland { enabled = false }`, okno się nie otworzy.
- Gdyby okno się nie pojawiło, sprawdź najpierw `./uruchom.sh --obraz testy/obrazy/commons_dlon_otwarta.jpg`
  (ma wypisać `2`) — wtedy problem jest tylko w oknie, nie w liczeniu.
- Kamera: OpenCV otwiera ją zwykle przez V4L2 (`/dev/video0` dla numeru 0). Gdy pisze, że nie może otworzyć
  kamery, sprawdź, czy nie używa jej inny program, albo spróbuj `./uruchom.sh 1`.
