/**
 * Tryb „Emocje”: nazwa miny rozpoznanej na twarzy i procent pewności w lewym dolnym rogu,
 * np. „Radość · 87%”. Moduł trybu dla aplikacja.js (opis wspólnego interfejsu jest tam).
 *
 * POCHODZENIE (gotowiec)
 *   Przykład OpenCV Zoo „facial_expression_recognition” (rewizja
 *   25f423d0e04c31a17254620e58febd7386da523b, demo.py i facial_fer_model.py, Apache-2.0) z detektorem
 *   twarzy YuNet (MIT). Kolejność kroków jest ta sama co w funkcji process() z demo.py: detektor
 *   twarzy na klatce → wyrównanie twarzy pięcioma punktami → model mimiki. Liczenie (przygotowanie
 *   klatki dla detektora, odczyt jego wyjść, wyrównanie, softmax, wygładzanie) jest w emocje.js —
 *   tam pełny opis pochodzenia, licencji i zmian względem przykładu. Tu jest tylko to, czego nie da
 *   się zrobić bez przeglądarki: klatka z kamery i uruchomienie sieci.
 *
 * CO JEST INACZEJ NIŻ W PRZYKŁADZIE (2026-12-02)
 *   1. Sieci liczy onnxruntime-web 1.31.1 (MIT, tekst: LICENSE-onnxruntime.txt) zamiast cv2.dnn —
 *      na procesorze (WebAssembly), jednym wątkiem, bez workera: wasmPaths wskazuje pliki z localhost,
 *      numThreads = 1, proxy = false. Biblioteka i oba modele są pobierane przez
 *      uruchom-przegladarka.sh z przypiętych adresów ze sprawdzeniem SHA-256; przeglądarka bierze je
 *      tylko z localhost. Wariant WebGPU nie jest używany: oba modele są małe, a jego plik
 *      wykonawczy (ort-wasm-simd-threaded.asyncify.mjs) zawiera „new Function”, więc pod
 *      Content-Security-Policy tej strony (bez 'unsafe-eval') mógłby nie ruszyć. Pliki wariantu
 *      WASM nie mają ani „new Function”, ani „eval” (sprawdzone w pobranych plikach).
 *   2. Klatka z kamery idzie do sieci bez odbicia lustrzanego (tak jak w przykładzie); odbicie
 *      na ekranie robi CSS, więc ramka twarzy rysowana na wspólnym płótnie trafia w to samo miejsce.
 *   3. Opisywana jest jedna twarz (największa), a wynik jest wygładzany — szczegóły w emocje.js.
 *   Obraz nie jest nigdzie zapisywany ani wysyłany: klatka żyje tylko w pamięci tej karty.
 */
import {
  DETECTOR_OUTPUT_NAMES,
  DETECTOR_SIZE,
  EmotionSmoother,
  FACE_SIZE,
  NO_FACE_LABEL,
  decodeFaces,
  detectorInput,
  faceFromWindow,
  faceInput,
  faceToFrame,
  formatReading,
  matchFace,
  needsRefinement,
  refineWindow,
  selectFace,
  softmax,
  windowInput,
} from "./emocje.js";

const LIBRARY_URL = "./biblioteka/ort/ort.wasm.min.mjs";
const LIBRARY_DIR = new URL("./biblioteka/ort/", import.meta.url).href;
const DETECTOR_URL = "./modele/face_detection_yunet_2023mar.onnx";
const EXPRESSION_URL = "./modele/facial_expression_recognition_mobilefacenet_2022july.onnx";
const MAX_FRAME_SIDE = 1280; // większe klatki są przed analizą zmniejszane (szybkość, nie dokładność)
const TEXT_INTERVAL_MS = 200; // procent na ekranie zmienia się najwyżej 5 razy na sekundę

// kolory ramki twarzy — te same co w styl.css (--atrament, --granat)
const LINE_COLOR = "#f4f1e6";
const HALO_COLOR = "rgba(16, 28, 56, 0.55)";

export function createMode({ video, overlay, readout }) {
  let ort;
  let detector;
  let classifier;
  let smoother = new EmotionSmoother();
  let previousFace = null;
  let measurements = 0;
  let lastTextUpdate = 0;
  // klatka do analizy: zwykłe płótno 2D czytane przez getImageData (bez odbicia)
  const frameCanvas = document.createElement("canvas");
  const frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });
  const detectorData = new Float32Array(3 * DETECTOR_SIZE * DETECTOR_SIZE);
  const faceData = new Float32Array(3 * FACE_SIZE * FACE_SIZE);

  const element = document.createElement("div");
  element.id = "emocja";
  element.className = "tablica";
  element.hidden = true;
  // tekst odczytu to „Radość · 87%”: nazwa, łącznik i procent w osobnych elementach
  const name = document.createElement("span");
  name.className = "nazwa";
  const separator = document.createElement("span");
  separator.className = "lacznik";
  separator.textContent = " · ";
  const tile = document.createElement("span");
  tile.className = "kafel";
  element.append(name, separator, tile);
  readout.append(element);

  function showState(state, now) {
    const id = state.present ? state.id : "";
    const changed = element.dataset.emocja !== id;
    if (!changed && now - lastTextUpdate < TEXT_INTERVAL_MS) return;
    lastTextUpdate = now;
    element.dataset.emocja = id;
    element.dataset.procent = state.present ? String(state.percent) : "";
    element.dataset.prawdopodobienstwo = state.present ? state.probability.toFixed(4) : "";
    name.textContent = state.present ? state.label : NO_FACE_LABEL;
    tile.textContent = state.present ? `${state.percent}%` : "";
    tile.hidden = !state.present;
    separator.hidden = !state.present;
    element.setAttribute("aria-label", formatReading(state));
  }

  /** Detektor na tym, co jest w detectorData; twarze w układzie wejścia detektora (640×640). */
  async function detectFaces() {
    const detected = await detector.run({
      input: new ort.Tensor("float32", detectorData, [1, 3, DETECTOR_SIZE, DETECTOR_SIZE]),
    });
    const outputs = {};
    for (const outputName of DETECTOR_OUTPUT_NAMES) outputs[outputName] = detected[outputName].data;
    return decodeFaces(outputs);
  }

  function drawFace(face, width, height) {
    const ctx = overlay.getContext("2d");
    if (overlay.width !== width || overlay.height !== height) {
      overlay.width = width;
      overlay.height = height;
    }
    ctx.clearRect(0, 0, width, height);
    if (!face) return;
    // grubości w pikselach ekranu, niezależnie od tego, jak bardzo obraz jest zmniejszony w oknie
    const unit = overlay.clientWidth > 0 ? width / overlay.clientWidth : 1;
    const radius = Math.min(face.width, face.height) * 0.12;
    ctx.beginPath();
    ctx.roundRect(face.x, face.y, face.width, face.height, radius);
    ctx.lineWidth = 7 * unit;
    ctx.strokeStyle = HALO_COLOR;
    ctx.stroke();
    ctx.lineWidth = 3 * unit;
    ctx.strokeStyle = LINE_COLOR;
    ctx.stroke();
  }

  return {
    id: "emocje",
    minInterval: 100,
    engine: null,

    async load() {
      ort = await import(LIBRARY_URL);
      ort.env.wasm.wasmPaths = LIBRARY_DIR;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.logLevel = "error";
      const options = { executionProviders: ["wasm"], logSeverityLevel: 3 };
      // ??= — po nieudanej próbie (brak pliku) ponowne load() dociąga tylko to, czego jeszcze nie ma
      detector ??= await ort.InferenceSession.create(DETECTOR_URL, options);
      classifier ??= await ort.InferenceSession.create(EXPRESSION_URL, options);
      this.engine = "WASM";
    },

    start() {
      smoother = new EmotionSmoother();
      previousFace = null;
      measurements = 0;
      lastTextUpdate = -Infinity;
      element.dataset.pomiary = "0";
      element.dataset.twarze = "0";
      delete element.dataset.emocja;
      showState(smoother.state, 0);
      element.hidden = false;
    },

    stop() {
      element.hidden = true;
    },

    async analyze(_video, now) {
      const shrink = Math.min(1, MAX_FRAME_SIDE / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.round(video.videoWidth * shrink);
      const height = Math.round(video.videoHeight * shrink);
      if (frameCanvas.width !== width || frameCanvas.height !== height) {
        frameCanvas.width = width;
        frameCanvas.height = height;
      }
      frameCtx.drawImage(video, 0, 0, width, height);
      const pixels = frameCtx.getImageData(0, 0, width, height).data;

      // 1. przejście detektora: cały kadr zmniejszony do pola 640×640
      const { scale } = detectorInput(pixels, width, height, detectorData);
      const faces = (await detectFaces()).map((candidate) => faceToFrame(candidate, scale));
      let face = selectFace(faces, previousFace);
      let passes = 1;
      // 2. przejście tylko dla małej twarzy: wycinek kadru w pełnej rozdzielczości wokół niej
      if (face && needsRefinement(face, scale)) {
        const corner = refineWindow(face, width, height);
        windowInput(pixels, width, height, corner.x, corner.y, detectorData);
        const refined = (await detectFaces()).map((candidate) => faceFromWindow(candidate, corner.x, corner.y));
        face = matchFace(refined, face) ?? face;
        passes = 2;
      }
      previousFace = face;

      let probabilities = null;
      if (face) {
        faceInput(pixels, width, height, face.landmarks, faceData);
        const classified = await classifier.run({
          data: new ort.Tensor("float32", faceData, [1, 3, FACE_SIZE, FACE_SIZE]),
        });
        probabilities = softmax(classified.label.data);
      }
      return { face, faces: faces.length, passes, probabilities, width, height, now };
    },

    show({ face, faces, passes, probabilities, width, height, now }) {
      drawFace(face, width, height);
      showState(smoother.push(face, probabilities), now);
      measurements += 1;
      element.dataset.pomiary = String(measurements);
      element.dataset.twarze = String(faces);
      element.dataset.przejscia = String(passes);
    },
  };
}
