#!/usr/bin/env bash
# Palce, emocje, zamiana twarzy i cyfry w przeglądarce — uruchomienie jedną komendą:
#     ./uruchom-przegladarka.sh          (port 8765)
#     ./uruchom-przegladarka.sh 9000     (inny port)
#     ./uruchom-przegladarka.sh --pobierz   (tylko pobierz brakujące pliki i zakończ)
# 1. Pobiera brakujące pliki (ok. 48 MB: biblioteka MediaPipe i model dłoni dla trybu „Palce”,
#    onnxruntime-web, detektor twarzy i model mimiki dla trybu „Emocje”, model punktów twarzy i siatka
#    twarzy dla trybu „Zamiana twarzy”, model MNIST dla trybu „Cyfry”, krój pisma) z przypiętych adresów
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
# Tryb „Palce”: @mediapipe/tasks-vision 1.2.3 (npm, Apache-2.0) przez jsDelivr; pliki zgodne z paczką npm
# (integrity sha512-sxJyfhbN…qWkNeQ==, sprawdzone 2026-12-01). Model dłoni: Hugging Face
# litert-community/MediaPipe-HandLandmarker-Full (Apache-2.0), rewizja przypięta; ten sam plik co
# modele/hand_landmarker.task wersji w Pythonie (wspólny).
# Tryb „Emocje” (sumy sprawdzone 2026-12-02): detektor twarzy YuNet 2023mar z OpenCV Zoo (MIT, rewizja
# eb9f4f2…), model mimiki MobileFaceNet 2022july z karty opencv/facial_expression_recognition na
# Hugging Face (Apache-2.0, rewizja b473270…), onnxruntime-web 1.31.1 (npm, MIT) przez jsDelivr —
# tylko wariant WASM (procesor), bez plików WebGPU.
# Tryb „Zamiana twarzy” (sumy z rozeznania R3, sprawdzone 2026-12-04): model punktów twarzy MediaPipe
# Face Landmarker float16/1 (Apache-2.0, 3 758 596 B, magazyn modeli Google) na tej samej bibliotece
# @mediapipe/tasks-vision 1.2.3 co tryb „Palce” oraz kanoniczna siatka twarzy MediaPipe
# canonical_face_model.obj (Apache-2.0, 468 wierzchołków, 898 trójkątów, commit 8317ba7 repozytorium
# google-ai-edge/mediapipe = wydanie v0.10.32).
# Tryb „Cyfry”: tsilva/mnist-classifier-cnn, rewizja bfe6018 (MIT według karty modelu,
# suma z rozeznania R2). Używa tych samych bibliotek MediaPipe i ONNX Runtime co pozostałe tryby.
# Krój pisma strony: Signika (OFL 1.1) z paczki npm @fontsource-variable/signika 5.3.0 przez jsDelivr —
# dwa pliki woff2 (znaki łacińskie i łacińskie rozszerzone, osie wght i GRAD).
FILES="
fb0c02c296f44ce0cc324ba16bd646d8773eb4a7847db4019cc4d0430db7a9b5 przegladarka/biblioteka/vision_bundle.mjs https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs
2aa5fd3fdd3d8208cd7587df0bb19fb6925c4ea16a76dd025aedc1f64d6a6309 przegladarka/biblioteka/wasm/vision_wasm_internal.js https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.js
225bc06c0f51a9cf31fea0e9e0b0243e9e01fb5ef332cc1a7fa6656dbdfdaabf przegladarka/biblioteka/wasm/vision_wasm_internal.wasm https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.wasm
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 modele/hand_landmarker.task https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/74806d5014cdd5bd6ce94a80a0e4e93ae4cf2f9b/hand_landmarker.task
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 modele/face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9 modele/facial_expression_recognition_mobilefacenet_2022july.onnx https://huggingface.co/opencv/facial_expression_recognition/resolve/b473270576eabddaacffd08adb4bed27b3fc54e6/facial_expression_recognition_mobilefacenet_2022july.onnx
c21d9c326d453a4a61398270c804d5979e118540597cb0c07f7b3d64e6098234 przegladarka/biblioteka/ort/ort.wasm.min.mjs https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs
30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3 przegladarka/biblioteka/ort/ort-wasm-simd-threaded.mjs https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.mjs
4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d przegladarka/biblioteka/ort/ort-wasm-simd-threaded.wasm https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm
7afefaef2bda9fd3650c0e177bd0f2903a2afbd5dc70cda763932e3c997e3a88 przegladarka/biblioteka/fonty/signika-latin-full-normal.woff2 https://cdn.jsdelivr.net/npm/@fontsource-variable/signika@5.3.0/files/signika-latin-full-normal.woff2
2130e813731fdf5de4f3310bd90f0051cf618660051930a70ebc59cacc1fa2a9 przegladarka/biblioteka/fonty/signika-latin-ext-full-normal.woff2 https://cdn.jsdelivr.net/npm/@fontsource-variable/signika@5.3.0/files/signika-latin-ext-full-normal.woff2
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff modele/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618 modele/canonical_face_model.obj https://raw.githubusercontent.com/google-ai-edge/mediapipe/8317ba78778738ba90a521e7e4580a2ba0129c81/mediapipe/modules/face_geometry/data/canonical_face_model.obj
6d08004733080e83d458f5a5cb61c61344d4d526ee7914b4110779b9debad5ef modele/mnist-cnn.onnx https://huggingface.co/tsilva/mnist-classifier-cnn/resolve/bfe6018dd761ae5b16b485addb66f342ef466821/model.onnx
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
        echo "Pierwsze uruchomienie potrzebuje internetu (ok. 48 MB). Sprawdź połączenie i uruchom ponownie." >&2
        exit 1
    fi
    if ! sha_ok "$sum" "$part"; then
        rm -f "$part"
        echo "Pobrany plik $rel ma inną sumę SHA-256 niż zapisana w skrypcie — nie używam go." >&2
        exit 1
    fi
    mv -f "$part" "$dest"
done <<< "$FILES"

# Strona widzi modele (wspólne z wersją w Pythonie) przez dowiązanie przegladarka/modele -> ../modele.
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

echo "Strona działa:  $ADDRESS"
echo "Otwórz ten adres w przeglądarce (Brave albo Chromium) i zezwól na dostęp do kamery."
echo "Ctrl+C — zatrzymanie."
if command -v xdg-open >/dev/null && { [ -n "${WAYLAND_DISPLAY:-}" ] || [ -n "${DISPLAY:-}" ]; }; then
    xdg-open "$ADDRESS" >/dev/null 2>&1 || true
fi
wait "$SERVER"
