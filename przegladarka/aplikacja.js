/**
 * Liczenie palców w przeglądarce: obraz z kamery (odbicie lustrzane) i w lewym dolnym rogu
 * liczba wyprostowanych palców wszystkich widocznych dłoni (najwyżej dwie, 0–10).
 *
 * POCHODZENIE (gotowiec)
 *   Oficjalny przykład MediaPipe Hand Landmarker dla web:
 *   https://github.com/google-ai-edge/mediapipe-samples-web (commit 776b1878bd972de5ec85f96a4588cba840f5a1cc),
 *   pliki src/tasks/hand-landmarker.ts, src/workers/hand-landmarker.worker.ts,
 *   src/workers/base-worker.ts, src/components/base-vision-task.ts.
 *   (Dawny katalog examples/hand_landmarker/js w google-ai-edge/mediapipe-samples odsyła tam od 2026-04.)
 *   Copyright 2026 The MediaPipe Authors, licencja Apache-2.0 — pełny tekst: LICENSE-mediapipe.txt
 *   w katalogu głównym repozytorium. Biblioteka: @mediapipe/tasks-vision 1.2.3 (Apache-2.0).
 *
 * CO ZMIENIONO (2026-12-01; wszystko poza tym jest wzięte z przykładu)
 *   1. Przycięte do kamery: bez trybu zdjęć, suwaków, wyboru modelu, przycisku kamery i haków
 *      testowych przykładu; kamera startuje od razu po otwarciu strony.
 *   2. Bez workera i bez Vite/TypeScriptu (na laptopie ma nie być kroku budowania): zwykły JS,
 *      HandLandmarker w wątku strony (detectForVideo na klatce z kamery, patrz pkt 6).
 *      Z przykładu zostały: opcje HandLandmarkera (numHands 2, progi 0,5, tryb VIDEO), próba
 *      GPU z przejściem na CPU, gdy GPU się nie uruchomi (base-worker.ts), pętla
 *      requestAnimationFrame z pomijaniem tej samej klatki i rosnącym znacznikiem czasu
 *      (base-vision-task.ts) oraz rysowanie punktów i połączeń dłoni (hand-landmarker.ts).
 *   3. Biblioteka, pliki wasm i model z localhost (pobiera je uruchom-przegladarka.sh z przypiętych
 *      adresów i sprawdza sumy SHA-256), nie z CDN ani Hugging Face — po pobraniu działa bez internetu.
 *   4. Liczba palców (moduł liczenie.js, ta sama reguła co w wersji w Pythonie) z wygładzaniem,
 *      pokazywana w lewym dolnym rogu obrazu; atrybut data-liczba do sprawdzania automatem.
 *   5. Komunikaty po polsku: brak bezpiecznego kontekstu, brak kamery, kamera zajęta, zablokowana
 *      zgoda, brak plików biblioteki.
 *   6. Odbicie lustrzane jak w wersji w Pythonie (liczenie_palcow.py, cv2.flip przed wykryciem):
 *      klatka z kamery jest odwracana na ukrytym płótnie i dopiero ono idzie do detectForVideo.
 *      Detektor daje dla obrazu i jego odbicia nieco inne punkty, a przy kciuku na granicy reguły
 *      zmienia to wynik (próba 2026-12-01: google_pointing_up.jpg bez odbicia 2, z odbiciem 1 —
 *      tak samo w Pythonie). Na ekranie obraz i punkty odwraca CSS, dlatego punkty z odwróconej
 *      klatki są rysowane z x → 1 − x.
 *   Telemetria: biblioteka 1.2.3 wysyła co 60 s metryki użycia do odml.pa.googleapis.com
 *   (README pakietu, „Privacy Notice”); blokuje to Content-Security-Policy w index.html
 *   (connect-src 'self'), bez zmian w samej bibliotece.
 */
import { CountSmoother, countFingers } from "./liczenie.js";

const LIBRARY_URL = "./biblioteka/vision_bundle.mjs";
const WASM_DIR = new URL("./biblioteka/wasm", import.meta.url).href;
const MODEL_URL = "./modele/hand_landmarker.task";

const video = document.getElementById("kamera");
const canvas = document.getElementById("punkty");
const frame = document.getElementById("ramka");
const countEl = document.getElementById("liczba");
const messageEl = document.getElementById("komunikat");

const smoother = new CountSmoother(5);
let handLandmarker;
let drawingUtils;
let HandLandmarkerClass;
let lastVideoTime = -1;
let lastTimestampMs = 0;
// klatka w odbiciu lustrzanym — na niej liczy detektor (pkt 6 nagłówka)
const mirrorCanvas = document.createElement("canvas");
const mirrorCtx = mirrorCanvas.getContext("2d");

function setState(state) {
  document.body.dataset.stan = state;
}

function showMessage(title, lines = []) {
  messageEl.replaceChildren();
  const h = document.createElement("h1");
  h.textContent = title;
  messageEl.append(h);
  for (const line of lines) {
    const p = document.createElement("p");
    p.textContent = line;
    messageEl.append(p);
  }
  messageEl.hidden = false;
}

function hideMessage() {
  messageEl.hidden = true;
}

function showCount(value) {
  if (countEl.dataset.liczba !== String(value)) {
    countEl.textContent = String(value);
    countEl.dataset.liczba = String(value);
  }
}

const UNBLOCK_HELP = [
  "Brave / Chromium: kliknij ikonę po lewej stronie paska adresu (kłódka albo przekreślona kamera) " +
    "→ Kamera → Zezwalaj, a potem odśwież stronę (F5).",
  "Jeśli tam nie ma tej opcji: wpisz w pasku adresu brave://settings/content/camera " +
    "(w Chromium: chrome://settings/content/camera), usuń ten adres z listy „Nie zezwalaj” i odśwież stronę.",
];

function cameraErrorMessage(err) {
  switch (err?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return ["Dostęp do kamery jest zablokowany", UNBLOCK_HELP];
    case "NotFoundError":
    case "OverconstrainedError":
      return ["Nie znaleziono kamery", [
        "Przeglądarka nie widzi żadnej kamery. Sprawdź, czy kamera jest podłączona i włączona " +
          "(niektóre laptopy mają przełącznik albo klawisz Fn wyłączający kamerę), a potem odśwież stronę.",
      ]];
    case "NotReadableError":
    case "AbortError":
      return ["Kamera jest zajęta", [
        "Kamery używa inny program albo inna karta przeglądarki (np. wideorozmowa albo wersja " +
          "w Pythonie: ./uruchom.sh). Zamknij go i odśwież stronę (F5).",
      ]];
    default:
      return ["Nie udało się uruchomić kamery", [`Błąd przeglądarki: ${err?.name ?? ""} ${err?.message ?? err}`]];
  }
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  });
  video.srcObject = stream;
  for (const track of stream.getVideoTracks()) {
    track.addEventListener("ended", () => {
      setState("blad-kamera");
      showMessage("Kamera przestała podawać obraz", [
        "Kamera została odłączona albo przejął ją inny program. Odśwież stronę (F5).",
      ]);
    });
  }
  await new Promise((resolve) => {
    if (video.readyState >= 2) resolve();
    else video.addEventListener("loadeddata", resolve, { once: true });
  });
  await video.play();
  frame.style.setProperty("--proporcje", String(video.videoWidth / video.videoHeight));
}

async function createLandmarker() {
  const vision = await import(LIBRARY_URL);
  HandLandmarkerClass = vision.HandLandmarker;
  const fileset = await vision.FilesetResolver.forVisionTasks(WASM_DIR);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    runningMode: "VIDEO",
  });
  try {
    handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, options("GPU"));
    document.body.dataset.silnik = "GPU";
  } catch (err) {
    // jak w przykładzie (base-worker.ts): GPU się nie uruchomiło → CPU
    console.warn("GPU niedostępne, liczę na CPU:", err);
    handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, options("CPU"));
    document.body.dataset.silnik = "CPU";
  }
  drawingUtils = new vision.DrawingUtils(canvas.getContext("2d"));
}

function drawHands(landmarksList) {
  const ctx = canvas.getContext("2d");
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const landmarks of landmarksList) {
    drawingUtils.drawConnectors(landmarks, HandLandmarkerClass.HAND_CONNECTIONS, { color: "#00FF00", lineWidth: 5 });
    drawingUtils.drawLandmarks(landmarks, { color: "#FF0000", lineWidth: 2 });
  }
}

function mirroredFrame() {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (mirrorCanvas.width !== w || mirrorCanvas.height !== h) {
    mirrorCanvas.width = w;
    mirrorCanvas.height = h;
  }
  mirrorCtx.setTransform(-1, 0, 0, 1, w, 0);
  mirrorCtx.drawImage(video, 0, 0, w, h);
  return mirrorCanvas;
}

function predictWebcam() {
  if (video.currentTime !== lastVideoTime && video.videoWidth > 0) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const timestampMs = now > lastTimestampMs ? now : lastTimestampMs + 1;
    lastTimestampMs = timestampMs;
    const result = handLandmarker.detectForVideo(mirroredFrame(), timestampMs);
    const hands = result.landmarks ?? [];
    // punkty są z odwróconej klatki, a CSS odwraca warstwę jeszcze raz → x z powrotem
    drawHands(hands.map((hand) => hand.map((p) => ({ ...p, x: 1 - p.x }))));
    showCount(smoother.push(countFingers(hands, video.videoWidth, video.videoHeight)));
    countEl.dataset.klatki = String(Number(countEl.dataset.klatki ?? 0) + 1);
  }
  window.requestAnimationFrame(predictWebcam);
}

async function main() {
  showCount(0);
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setState("blad-adres");
    showMessage("Kamera działa tylko pod adresem localhost", [
      `Ta strona jest otwarta jako ${location.origin}. Przeglądarka pozwala na kamerę tylko pod ` +
        "http://localhost:… albo http://127.0.0.1:… (albo https). Otwórz adres, który wypisał " +
        "./uruchom-przegladarka.sh, albo użyj tunelu SSH (README).",
    ]);
    return;
  }

  setState("kamera");
  showMessage("Uruchamiam kamerę…", ["Jeśli przeglądarka zapyta o dostęp do kamery, wybierz „Zezwalaj”."]);
  try {
    await startCamera();
  } catch (err) {
    console.error(err);
    setState(err?.name === "NotAllowedError" || err?.name === "SecurityError" ? "blad-zgoda" : "blad-kamera");
    showMessage(...cameraErrorMessage(err));
    return;
  }

  setState("model");
  showMessage("Wczytuję model rozpoznawania dłoni…");
  try {
    await createLandmarker();
  } catch (err) {
    console.error(err);
    setState("blad-biblioteka");
    showMessage("Brak plików biblioteki albo modelu", [
      "Uruchom stronę skryptem ./uruchom-przegladarka.sh — przy pierwszym uruchomieniu pobiera on " +
        "potrzebne pliki (potrzebny internet). Szczegóły błędu są w konsoli przeglądarki (F12).",
    ]);
    return;
  }

  hideMessage();
  setState("dziala");
  predictWebcam();
}

main();
