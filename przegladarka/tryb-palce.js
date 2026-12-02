/**
 * Tryb „Palce”: liczba wyprostowanych palców wszystkich widocznych dłoni (najwyżej dwie, 0–10)
 * w lewym dolnym rogu. Moduł trybu dla aplikacja.js (opis wspólnego interfejsu jest tam).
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
 *      testowych przykładu.
 *   2. Bez workera i bez Vite/TypeScriptu (na laptopie ma nie być kroku budowania): zwykły JS,
 *      HandLandmarker w wątku strony (detectForVideo na klatce z kamery, patrz pkt 6).
 *      Z przykładu zostały: opcje HandLandmarkera (numHands 2, progi 0,5, tryb VIDEO), próba
 *      GPU z przejściem na CPU, gdy GPU się nie uruchomi (base-worker.ts), rosnący znacznik czasu
 *      klatki (base-vision-task.ts) oraz rysowanie punktów i połączeń dłoni przez DrawingUtils
 *      (hand-landmarker.ts).
 *   3. Biblioteka, pliki wasm i model z localhost (pobiera je uruchom-przegladarka.sh z przypiętych
 *      adresów i sprawdza sumy SHA-256), nie z CDN ani Hugging Face — po pobraniu działa bez internetu.
 *   4. Liczba palców (moduł liczenie.js, ta sama reguła co w wersji w Pythonie) z wygładzaniem,
 *      pokazywana w lewym dolnym rogu; atrybut data-liczba do sprawdzania automatem.
 *   5. Komunikaty po polsku (są w aplikacja.js).
 *   6. Odbicie lustrzane jak w wersji w Pythonie (liczenie_palcow.py, cv2.flip przed wykryciem):
 *      klatka z kamery jest odwracana na ukrytym płótnie i dopiero ono idzie do detectForVideo.
 *      Detektor daje dla obrazu i jego odbicia nieco inne punkty, a przy kciuku na granicy reguły
 *      zmienia to wynik (próba 2026-12-01: google_pointing_up.jpg bez odbicia 2, z odbiciem 1 —
 *      tak samo w Pythonie). Na ekranie obraz i punkty odwraca CSS, dlatego punkty z odwróconej
 *      klatki są rysowane z x → 1 − x.
 *   7. (2026-12-02) Kod przeniesiony z aplikacja.js do modułu trybu (kamera i pętla klatek zostały
 *      w aplikacja.js); model wczytuje się dopiero przy pierwszym wejściu w tryb.
 *   Telemetria: biblioteka 1.2.3 wysyła co 60 s metryki użycia do odml.pa.googleapis.com
 *   (README pakietu, „Privacy Notice”); blokuje to Content-Security-Policy w index.html
 *   (connect-src 'self'), bez zmian w samej bibliotece.
 */
import { CountSmoother, countFingers } from "./liczenie.js";

const LIBRARY_URL = "./biblioteka/vision_bundle.mjs";
const WASM_DIR = new URL("./biblioteka/wasm", import.meta.url).href;
const MODEL_URL = "./modele/hand_landmarker.task";
export function createMode({ video, overlay, readout }) {
  let handLandmarker;
  let drawingUtils;
  let HandLandmarkerClass;
  let smoother = new CountSmoother(5);
  let lastTimestampMs = 0;
  let frames = 0;
  // klatka w odbiciu lustrzanym — na niej liczy detektor (pkt 6 nagłówka)
  const mirrorCanvas = document.createElement("canvas");
  const mirrorCtx = mirrorCanvas.getContext("2d");

  const element = document.createElement("div");
  element.id = "liczba";
  element.className = "tablica";
  element.hidden = true;
  element.setAttribute("aria-label", "Liczba palców");
  const tile = document.createElement("span");
  tile.className = "kafel";
  element.append(tile);
  readout.append(element);

  function showCount(value) {
    if (element.dataset.liczba !== String(value)) {
      tile.textContent = String(value);
      element.dataset.liczba = String(value);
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

  function drawHands(hands, width, height) {
    const ctx = overlay.getContext("2d");
    if (overlay.width !== width || overlay.height !== height) {
      overlay.width = width;
      overlay.height = height;
    }
    ctx.clearRect(0, 0, width, height);
    for (const hand of hands) {
      // punkty są z odwróconej klatki, a CSS odwraca warstwę jeszcze raz → x z powrotem
      const landmarks = hand.map((p) => ({ ...p, x: 1 - p.x }));
      drawingUtils.drawConnectors(landmarks, HandLandmarkerClass.HAND_CONNECTIONS, { color: "#00FF00", lineWidth: 5 });
      drawingUtils.drawLandmarks(landmarks, { color: "#FF0000", lineWidth: 2 });
    }
  }

  return {
    id: "palce",
    minInterval: 0,
    engine: null,

    async load() {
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
        this.engine = "GPU";
      } catch (err) {
        // jak w przykładzie (base-worker.ts): GPU się nie uruchomiło → CPU
        console.warn("GPU niedostępne, liczę na CPU:", err);
        handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, options("CPU"));
        this.engine = "CPU";
      }
      drawingUtils = new vision.DrawingUtils(overlay.getContext("2d"));
    },

    start() {
      smoother = new CountSmoother(5);
      frames = 0;
      element.dataset.klatki = "0";
      element.dataset.dlonie = "0";
      showCount(0);
      element.hidden = false;
    },

    stop() {
      element.hidden = true;
    },

    analyze(_video, now) {
      const timestampMs = now > lastTimestampMs ? now : lastTimestampMs + 1;
      lastTimestampMs = timestampMs;
      const result = handLandmarker.detectForVideo(mirroredFrame(), timestampMs);
      const hands = result.landmarks ?? [];
      const width = video.videoWidth;
      const height = video.videoHeight;
      return { hands, count: countFingers(hands, width, height), width, height };
    },

    show({ hands, count, width, height }) {
      drawHands(hands, width, height);
      showCount(smoother.push(count));
      frames += 1;
      element.dataset.klatki = String(frames);
      element.dataset.dlonie = String(hands.length);
    },
  };
}
