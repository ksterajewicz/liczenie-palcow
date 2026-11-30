#!/usr/bin/env bash
# Liczenie palców — uruchomienie jedną komendą:  ./uruchom.sh   (albo: ./uruchom.sh 1  — inna kamera;
# ./uruchom.sh --obraz zdjecie.jpg — sprawdzenie na zdjęciu bez kamery).
# Za pierwszym razem tworzy środowisko .venv w katalogu programu i instaluje biblioteki (kilka minut).
set -euo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
VENV="$DIR/.venv"
if [ ! -f "$VENV/.zainstalowane" ]; then
    echo "Pierwsze uruchomienie: tworzę środowisko i instaluję biblioteki (kilka minut)..." >&2
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --disable-pip-version-check -q -r "$DIR/requirements.txt" >&2
    touch "$VENV/.zainstalowane"
fi
# Okno OpenCV z koła opencv-python ma tylko wtyczkę Qt „xcb” (X11). Pod Waylandem (Hyprland)
# okno otwiera się przez XWayland; wymuszamy xcb, żeby Qt nie szukało wtyczki „wayland”.
export QT_QPA_PLATFORM=xcb
exec "$VENV/bin/python" "$DIR/liczenie_palcow.py" "$@"
