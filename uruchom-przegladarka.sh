#!/usr/bin/env bash
# Liczenie palców w przeglądarce — uruchomienie jedną komendą:
#     ./uruchom-przegladarka.sh          (port 8765)
#     ./uruchom-przegladarka.sh 9000     (inny port)
#     ./uruchom-przegladarka.sh --pobierz   (tylko pobierz brakujące pliki i zakończ)
# 1. Pobiera brakujące pliki (biblioteka MediaPipe + model dłoni, ok. 23 MB) z przypiętych adresów
#    i sprawdza ich sumy SHA-256 (lista niżej). Pobieranie idzie do pliku *.czesc, a na właściwą
#    nazwę przechodzi dopiero po zgodnej sumie — przerwane pobieranie nie zostawia złego pliku.
# 2. Startuje lokalny serwer (python3 -m http.server) tylko na 127.0.0.1 i otwiera przeglądarkę.
#    Ctrl+C kończy. Po pobraniu internet nie jest potrzebny.
set -euo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WEB="$DIR/przegladarka"
PORT=8765
ONLY_DOWNLOAD=0
case "${1:-}" in
    "") ;;
    --pobierz) ONLY_DOWNLOAD=1 ;;
    *[!0-9]*) echo "Użycie: $0 [port] | --pobierz" >&2; exit 2 ;;
    *) PORT="$1" ;;
esac

# suma SHA-256 | plik (względem katalogu programu) | przypięty adres
# @mediapipe/tasks-vision 1.2.3 (npm, Apache-2.0) przez jsDelivr; pliki zgodne z paczką npm
# (integrity sha512-sxJyfhbN…qWkNeQ==, sprawdzone 2026-12-01).
# Model: Hugging Face litert-community/MediaPipe-HandLandmarker-Full (Apache-2.0), rewizja przypięta;
# ten sam plik co modele/hand_landmarker.task wersji w Pythonie (wspólny).
FILES="
fb0c02c296f44ce0cc324ba16bd646d8773eb4a7847db4019cc4d0430db7a9b5 przegladarka/biblioteka/vision_bundle.mjs https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs
2aa5fd3fdd3d8208cd7587df0bb19fb6925c4ea16a76dd025aedc1f64d6a6309 przegladarka/biblioteka/wasm/vision_wasm_internal.js https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.js
225bc06c0f51a9cf31fea0e9e0b0243e9e01fb5ef332cc1a7fa6656dbdfdaabf przegladarka/biblioteka/wasm/vision_wasm_internal.wasm https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.wasm
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 modele/hand_landmarker.task https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/74806d5014cdd5bd6ce94a80a0e4e93ae4cf2f9b/hand_landmarker.task
"

sha_ok() {  # sha_ok <oczekiwana suma> <plik>
    [ -f "$2" ] && [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$1" ]
}

for tool in python3 curl sha256sum; do
    command -v "$tool" >/dev/null || { echo "Brak programu: $tool (Arch: sudo pacman -S python curl coreutils)" >&2; exit 1; }
done

while read -r sum rel url; do
    [ -n "$sum" ] || continue
    dest="$DIR/$rel"
    sha_ok "$sum" "$dest" && continue
    if [ -e "$dest" ]; then
        echo "Plik $rel ma złą sumę kontrolną — pobieram go od nowa." >&2
    fi
    mkdir -p "$(dirname "$dest")"
    echo "Pobieram $rel ..." >&2
    part="$dest.czesc"
    if ! curl -fL --progress-bar --retry 3 --connect-timeout 20 -o "$part" "$url"; then
        rm -f "$part"
        echo "Nie udało się pobrać $url" >&2
        echo "Pierwsze uruchomienie potrzebuje internetu (ok. 23 MB). Sprawdź połączenie i uruchom ponownie." >&2
        exit 1
    fi
    if ! sha_ok "$sum" "$part"; then
        rm -f "$part"
        echo "Pobrany plik $rel ma inną sumę SHA-256 niż zapisana w skrypcie — nie używam go." >&2
        exit 1
    fi
    mv -f "$part" "$dest"
done <<< "$FILES"

# Strona widzi model wersji w Pythonie przez dowiązanie przegladarka/modele -> ../modele.
if [ ! -e "$WEB/modele" ]; then
    ln -s ../modele "$WEB/modele"
fi

[ "$ONLY_DOWNLOAD" = 1 ] && { echo "Pliki gotowe." >&2; exit 0; }

if ! python3 -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('127.0.0.1', int(sys.argv[1])))" "$PORT" 2>/dev/null; then
    echo "Port $PORT jest zajęty (może strona już działa w innym oknie terminala?)." >&2
    echo "Zamknij tamto uruchomienie albo podaj inny port: $0 9000" >&2
    exit 1
fi

ADDRESS="http://localhost:$PORT/"
# Dziennik żądań serwera nie jest potrzebny — wyciszony; błędy startu widać po kodzie wyjścia.
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$WEB" >/dev/null 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null || true; echo; echo "Zatrzymano." >&2; exit 0' INT TERM

for _ in $(seq 50); do
    curl -fs -o /dev/null "$ADDRESS" && break
    kill -0 "$SERVER" 2>/dev/null || { echo "Serwer nie wystartował." >&2; exit 1; }
    sleep 0.1
done

echo "Liczenie palców działa:  $ADDRESS"
echo "Otwórz ten adres w przeglądarce (Brave, Chromium, Firefox) i zezwól na dostęp do kamery."
echo "Ctrl+C — zatrzymanie."
if command -v xdg-open >/dev/null && { [ -n "${WAYLAND_DISPLAY:-}" ] || [ -n "${DISPLAY:-}" ]; }; then
    xdg-open "$ADDRESS" >/dev/null 2>&1 || true
fi
wait "$SERVER"
