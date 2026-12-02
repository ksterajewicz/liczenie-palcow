// Rozpoznawanie mimiki z twarzy — logika trybu „Emocje” bez zależności od przeglądarki
// (testy: node --test testy/ z katalogu projektu). Sieci uruchamia tryb-emocje.js; tu jest wszystko,
// co dzieje się z liczbami przed sieciami i po nich.
//
// POCHODZENIE (gotowiec)
//   Przykład OpenCV Zoo „facial_expression_recognition” (detektor twarzy YuNet + model mimiki
//   MobileFaceNet „Progressive Teacher”): https://github.com/opencv/opencv_zoo, rewizja
//   25f423d0e04c31a17254620e58febd7386da523b, pliki models/facial_expression_recognition/demo.py
//   i facial_fer_model.py (Copyright (C) 2022, Shenzhen Institute of Artificial Intelligence and
//   Robotics for Society, licencja Apache-2.0 — tekst: LICENSE-opencv-zoo.txt) oraz
//   models/face_detection_yunet/yunet.py (Copyright (c) 2020 Shiqi Yu, licencja MIT — tekst:
//   LICENSE-yunet.txt). Przykład zostawia odczytanie wyjść detektora i zmianę rozmiaru obrazu
//   bibliotece OpenCV (cv2.FaceDetectorYN, cv2.resize), więc te części są przeniesione z OpenCV 4.13.0
//   (https://github.com/opencv/opencv, licencja Apache-2.0 — ten sam tekst co LICENSE-opencv-zoo.txt;
//   prawa autorskie według pliku COPYRIGHT projektu, m.in. Intel Corporation, Willow Garage, Itseez,
//   OpenCV Foundation): modules/objdetect/src/face_detect.cpp (FaceDetectorYNImpl::postProcess),
//   modules/dnn/src/nms.inl.hpp (NMSFast_; Copyright (C) 2017, Intel Corporation)
//   i modules/imgproc/src/resize.cpp (computeResizeAreaTab).
//
// CO ZMIENIONO (2026-12-02; reszta liczy tak jak przykład — pilnuje tego testy/emocje.test.mjs
// na wzorcu z testy/zapisz_emocje.py, czyli na liczbach z klas przykładu użytych bez zmian)
//   1. Przepisane z Pythona i C++ na JS, bo w przeglądarce nie ma cv2: odczyt wyjść detektora
//      (decodeFaces, nonMaxSuppression), wyrównanie twarzy pięcioma punktami (similarityTransform —
//      to samo równanie najmniejszych kwadratów co FaceAlignment w przykładzie, rozwiązane wzorem
//      zamiast numpy.linalg.lstsq) i wycięcie twarzy 112×112 (faceInput zamiast cv2.warpAffine).
//   2. Klatka dla detektora. Przykład ustawia wejście detektora na rozmiar kadru, bo cv2 potrafi
//      przeliczyć sieć na inny rozmiar; plik ONNX ma wejście stałe 1×3×640×640 i onnxruntime-web musi
//      dostać właśnie takie. Dlatego detektor dostaje kadr zmniejszony do pola 640×640
//      (detectorInput), a gdy wybrana twarz wychodzi przez to mała (niższa niż REFINE_BELOW px
//      na wejściu detektora) — jeszcze wycinek 640×640 z kadru w pełnej rozdzielczości wokół niej
//      (refineWindow, windowInput, matchFace). Pomiar na 7 zdjęciach testowych (2026-12-02; punkty
//      „uzgodnione” = mediana z 48 widoków tej samej twarzy w różnych skalach): przy samym
//      zmniejszaniu punkty dwóch małych twarzy odbiegały od uzgodnionych o 10 i 15% rozstawu oczu,
//      z wycinkiem o 3 i 6% — tyle co przykład na pełnym kadrze; dużym twarzom wycinek nie pomaga.
//      Model mimiki dostaje twarz wyciętą z pełnego kadru, jak w przykładzie.
//   3. Jedna twarz zamiast wszystkich (selectFace: największa), prawdopodobieństwa klas (softmax —
//      przykład podaje sam numer klasy), wygładzanie z 5 pomiarów (EmotionSmoother) i polskie nazwy.
//   Uwaga do liczb: wynik przykładu zależy od tego, jak twarz trafi w siatkę detektora — przesunięcie
//   kadru o 1 piksel potrafi zmienić prawdopodobieństwo o kilkanaście punktów procentowych. Zgodność
//   z Pythonem jest więc sprawdzana przy identycznym przygotowaniu klatki (testy/zapisz_emocje.py).

/** Klasy w kolejności wyjścia modelu (FacialExpressionRecog.getDesc w przykładzie) i ich polskie nazwy. */
export const EMOTIONS = [
  { id: "angry", label: "Złość" },
  { id: "disgust", label: "Wstręt" },
  { id: "fearful", label: "Strach" },
  { id: "happy", label: "Radość" },
  { id: "neutral", label: "Neutralna" },
  { id: "sad", label: "Smutek" },
  { id: "surprised", label: "Zaskoczenie" },
];
export const NO_FACE_LABEL = "Brak twarzy";

// Detektor twarzy YuNet (face_detection_yunet_2023mar.onnx): wejście „input” 1×3×640×640, BGR 0–255;
// wyjścia cls_S, obj_S, bbox_S, kps_S dla siatek o oczku S = 8, 16, 32 px.
export const DETECTOR_SIZE = 640;
export const DETECTOR_STRIDES = [8, 16, 32];
export const DETECTOR_OUTPUT_NAMES = ["cls", "obj", "bbox", "kps"].flatMap((kind) =>
  DETECTOR_STRIDES.map((stride) => `${kind}_${stride}`));
// progi z przykładu (ustawienia domyślne klasy YuNet w yunet.py, których używa demo.py)
export const SCORE_THRESHOLD = 0.6;
export const NMS_THRESHOLD = 0.3;
export const TOP_K = 5000;
/** Twarz niższa niż tyle pikseli na wejściu detektora jest szukana drugi raz, w pełnej rozdzielczości. */
export const REFINE_BELOW = 160;
/** Twarz z drugiego przejścia musi pokrywać się z twarzą z pierwszego co najmniej w takiej części. */
export const SAME_FACE_OVERLAP = 0.3;

// Model mimiki (facial_expression_recognition_mobilefacenet_2022july.onnx): wejście „data”
// 1×3×112×112, RGB, (piksel / 255 − 0,5) / 0,5; wyjście „label” 1×7 (przed softmaxem).
export const FACE_SIZE = 112;
/** Położenie oczu, nosa i kącików ust w wyrównanej twarzy 112×112 (FaceAlignment._std_points). */
export const REFERENCE_POINTS = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

const f32 = Math.fround;

/**
 * Wejście detektora z kadru RGBA (np. ImageData.data) — pierwsze przejście: cały kadr zmniejszony
 * tak, żeby zmieścił się w polu 640×640 (proporcje zachowane, nigdy nie powiększany), w lewym górnym
 * rogu, reszta zerami; kolejność kanałów BGR, wartości 0–255, układ „najpierw cały kanał” (NCHW).
 * Zmniejszanie przez uśrednianie pól, jak cv2.resize z INTER_AREA. `scale` służy do przeliczenia
 * twarzy z powrotem na kadr (faceToFrame).
 */
export function detectorInput(rgba, width, height, out = new Float32Array(3 * DETECTOR_SIZE * DETECTOR_SIZE)) {
  const size = DETECTOR_SIZE;
  const plane = size * size;
  const scale = Math.min(size / width, size / height, 1);
  if (scale === 1) {
    windowInput(rgba, width, height, 0, 0, out);
    return { data: out, scale };
  }
  const newWidth = Math.floor(width * scale + 0.5);
  const newHeight = Math.floor(height * scale + 0.5);
  const columns = areaTaps(width, newWidth);
  const rows = areaTaps(height, newHeight);
  out.fill(0);
  for (let y = 0; y < newHeight; y++) {
    for (let x = 0; x < newWidth; x++) {
      let red = 0;
      let green = 0;
      let blue = 0;
      for (let j = rows.first[y]; j < rows.first[y + 1]; j++) {
        const rowStart = rows.index[j] * width;
        const rowWeight = rows.weight[j];
        for (let i = columns.first[x]; i < columns.first[x + 1]; i++) {
          const s = (rowStart + columns.index[i]) * 4;
          const weight = rowWeight * columns.weight[i];
          red += rgba[s] * weight;
          green += rgba[s + 1] * weight;
          blue += rgba[s + 2] * weight;
        }
      }
      // wynik zaokrąglony do całości, jak piksel obrazu 8-bitowego po cv2.resize
      const d = y * size + x;
      out[d] = Math.floor(blue + 0.5);
      out[plane + d] = Math.floor(green + 0.5);
      out[2 * plane + d] = Math.floor(red + 0.5);
    }
  }
  return { data: out, scale };
}

const tapsCache = new Map();

/**
 * Dla każdego piksela wyniku: piksele źródła, które przykrywa, i ich udziały — computeResizeAreaTab
 * z OpenCV (modules/imgproc/src/resize.cpp). Wynik: indeksy i wagi w płaskich tablicach, `first[i]`
 * to początek listy piksela i.
 */
function areaTaps(sourceSize, targetSize) {
  const key = `${sourceSize}>${targetSize}`;
  if (tapsCache.has(key)) return tapsCache.get(key);
  const step = sourceSize / targetSize;
  const first = new Int32Array(targetSize + 1);
  const index = [];
  const weight = [];
  for (let i = 0; i < targetSize; i++) {
    first[i] = index.length;
    const start = i * step;
    const end = start + step;
    const cell = Math.min(step, sourceSize - start);
    const last = Math.min(Math.floor(end), sourceSize - 1);
    const whole = Math.min(Math.ceil(start), last);
    if (whole - start > 1e-3) {
      index.push(whole - 1);
      weight.push((whole - start) / cell);
    }
    for (let source = whole; source < last; source++) {
      index.push(source);
      weight.push(1 / cell);
    }
    if (end - last > 1e-3) {
      index.push(last);
      weight.push(Math.min(end - last, 1, cell) / cell);
    }
  }
  first[targetSize] = index.length;
  const taps = { first, index: Int32Array.from(index), weight: Float64Array.from(weight) };
  tapsCache.set(key, taps);
  return taps;
}

/**
 * Wejście detektora dla drugiego przejścia: wycinek 640×640 kadru RGBA od punktu (left, top),
 * piksel w piksel (bez zmiany skali); poza kadrem zera. Układ jak w detectorInput.
 */
export function windowInput(rgba, width, height, left, top, out = new Float32Array(3 * DETECTOR_SIZE * DETECTOR_SIZE)) {
  const size = DETECTOR_SIZE;
  const plane = size * size;
  const columns = Math.min(size, width - left);
  const rows = Math.min(size, height - top);
  out.fill(0);
  for (let y = 0; y < rows; y++) {
    let s = ((top + y) * width + left) * 4;
    let d = y * size;
    for (let x = 0; x < columns; x++, s += 4, d++) {
      out[d] = rgba[s + 2];
      out[plane + d] = rgba[s + 1];
      out[2 * plane + d] = rgba[s];
    }
  }
  return out;
}

/** Czy twarz (w układzie kadru) jest na wejściu detektora na tyle mała, że potrzebne jest drugie przejście. */
export function needsRefinement(face, scale) {
  return scale < 1 && face.height * scale < REFINE_BELOW;
}

/**
 * Lewy górny róg wycinka 640×640 dla drugiego przejścia: środek w środku twarzy, dosunięty tak,
 * żeby wycinek nie wychodził poza kadr (gdy kadr jest węższy albo niższy niż 640, zaczyna się od zera).
 */
export function refineWindow(face, width, height) {
  const corner = (center, limit) =>
    Math.min(Math.max(Math.floor(center - DETECTOR_SIZE / 2 + 0.5), 0), Math.max(limit - DETECTOR_SIZE, 0));
  return { x: corner(face.x + face.width / 2, width), y: corner(face.y + face.height / 2, height) };
}

/**
 * Twarze z wyjść detektora — FaceDetectorYNImpl::postProcess z OpenCV. `outputs` to obiekt
 * { cls_8, obj_8, bbox_8, kps_8, cls_16, … } z płaskimi tablicami liczb. Wynik w układzie wejścia
 * detektora (640×640): { x, y, width, height, landmarks: [prawe oko, lewe oko, nos, prawy kącik ust,
 * lewy kącik ust] jako pary [x, y], score }, od najpewniejszej. „Prawe” = osoby na zdjęciu.
 */
export function decodeFaces(outputs, {
  size = DETECTOR_SIZE,
  scoreThreshold = SCORE_THRESHOLD,
  nmsThreshold = NMS_THRESHOLD,
  topK = TOP_K,
} = {}) {
  const threshold = f32(scoreThreshold);
  const faces = [];
  for (const stride of DETECTOR_STRIDES) {
    const cols = Math.trunc(size / stride);
    const rows = Math.trunc(size / stride);
    const cls = outputs[`cls_${stride}`];
    const obj = outputs[`obj_${stride}`];
    const bbox = outputs[`bbox_${stride}`];
    const kps = outputs[`kps_${stride}`];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const clsScore = Math.min(Math.max(cls[idx], 0), 1);
        const objScore = Math.min(Math.max(obj[idx], 0), 1);
        const score = f32(Math.sqrt(f32(clsScore * objScore)));
        if (score < threshold) continue;
        const centerX = f32(f32(c + bbox[idx * 4]) * stride);
        const centerY = f32(f32(r + bbox[idx * 4 + 1]) * stride);
        const width = f32(Math.exp(bbox[idx * 4 + 2]) * stride);
        const height = f32(Math.exp(bbox[idx * 4 + 3]) * stride);
        const landmarks = [];
        for (let n = 0; n < 5; n++) {
          landmarks.push([
            f32(f32(kps[idx * 10 + 2 * n] + c) * stride),
            f32(f32(kps[idx * 10 + 2 * n + 1] + r) * stride),
          ]);
        }
        faces.push({ x: f32(centerX - width / 2), y: f32(centerY - height / 2), width, height, landmarks, score });
      }
    }
  }
  return faces.length > 1 ? nonMaxSuppression(faces, threshold, f32(nmsThreshold), topK) : faces;
}

/**
 * Usuwanie powtórzeń tej samej twarzy — cv::dnn::NMSBoxes (NMSFast_) z OpenCV: od najpewniejszej,
 * twarz zostaje, gdy nie pokrywa się z żadną już zostawioną bardziej niż `nmsThreshold`.
 * Pokrycie liczone jak w OpenCV na ramkach obciętych do całych pikseli.
 */
export function nonMaxSuppression(faces, scoreThreshold = SCORE_THRESHOLD, nmsThreshold = NMS_THRESHOLD, topK = TOP_K) {
  const boxes = faces.map((face) => ({
    x: Math.trunc(face.x),
    y: Math.trunc(face.y),
    width: Math.trunc(face.width),
    height: Math.trunc(face.height),
  }));
  const order = faces
    .map((_, index) => index)
    .filter((index) => faces[index].score > scoreThreshold)
    .sort((a, b) => faces[b].score - faces[a].score);
  if (topK > 0 && topK < order.length) order.length = topK;
  const kept = [];
  for (const index of order) {
    // rectOverlap z OpenCV: 1 − (float) odległość Jaccarda
    const overlap = (other) => f32(1 - f32(1 - boxOverlap(boxes[index], boxes[other])));
    if (kept.every((other) => overlap(other) <= nmsThreshold)) kept.push(index);
  }
  return kept.map((index) => faces[index]);
}

/** Pole części wspólnej podzielone przez pole sumy dwóch ramek { x, y, width, height } (0–1). */
export function boxOverlap(a, b) {
  const areaA = a.width * a.height;
  const areaB = b.width * b.height;
  if (areaA + areaB <= 0) return 1;
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  const common = width > 0 && height > 0 ? width * height : 0;
  return common / (areaA + areaB - common);
}

/** Twarz przeliczona z układu wejścia detektora na układ kadru (dzielenie przez `scale` z detectorInput). */
export function faceToFrame(face, scale) {
  return {
    x: f32(face.x / scale),
    y: f32(face.y / scale),
    width: f32(face.width / scale),
    height: f32(face.height / scale),
    landmarks: face.landmarks.map(([x, y]) => [f32(x / scale), f32(y / scale)]),
    score: face.score,
  };
}

/** Twarz z wycinka przeniesiona do układu kadru (dodanie lewego górnego rogu wycinka z refineWindow). */
export function faceFromWindow(face, left, top) {
  return {
    x: f32(face.x + left),
    y: f32(face.y + top),
    width: face.width,
    height: face.height,
    landmarks: face.landmarks.map(([x, y]) => [f32(x + left), f32(y + top)]),
    score: face.score,
  };
}

/**
 * Ta sama twarz w wynikach drugiego przejścia: ramka najbardziej pokrywająca się z `target`,
 * o ile pokrycie sięga `minOverlap`; inaczej null (zostaje wtedy twarz z pierwszego przejścia).
 */
export function matchFace(faces, target, minOverlap = SAME_FACE_OVERLAP) {
  let best = null;
  let bestOverlap = -1;
  for (const face of faces) {
    const overlap = boxOverlap(face, target);
    if (overlap > bestOverlap) {
      best = face;
      bestOverlap = overlap;
    }
  }
  return bestOverlap >= minOverlap ? best : null;
}

/**
 * Twarz, którą program opisuje: największa (pole ramki). Gdy inna twarz jest prawie tak samo duża
 * (co najmniej `tieRatio` pola największej), wygrywa ta, która pokrywa się z twarzą wybraną
 * poprzednio — inaczej przy dwóch osobach obok siebie etykieta skakałaby między nimi.
 */
export function selectFace(faces, previous = null, tieRatio = 0.8) {
  if (!faces || faces.length === 0) return null;
  const area = (face) => face.width * face.height;
  let largest = faces[0];
  for (const face of faces) if (area(face) > area(largest)) largest = face;
  if (!previous) return largest;
  let chosen = largest;
  let chosenOverlap = boxOverlap(largest, previous);
  for (const face of faces) {
    if (area(face) < tieRatio * area(largest)) continue;
    const overlap = boxOverlap(face, previous);
    if (overlap > chosenOverlap) {
      chosen = face;
      chosenOverlap = overlap;
    }
  }
  return chosen;
}

/**
 * Wyrównanie twarzy: podobieństwo (obrót, skala, przesunięcie — bez odbicia) najlepiej przenoszące
 * punkty wzorcowe REFERENCE_POINTS na pięć punktów twarzy w kadrze, w sensie najmniejszych kwadratów
 * (FaceAlignment w przykładzie). Zwraca { a, b, tx, ty }: punkt (x, y) wyrównanej twarzy 112×112
 * leży w kadrze w (a·x + b·y + tx, −b·x + a·y + ty).
 */
export function similarityTransform(landmarks) {
  const n = REFERENCE_POINTS.length;
  let meanX = 0;
  let meanY = 0;
  let meanU = 0;
  let meanV = 0;
  for (let i = 0; i < n; i++) {
    meanX += REFERENCE_POINTS[i][0] / n;
    meanY += REFERENCE_POINTS[i][1] / n;
    meanU += landmarks[i][0] / n;
    meanV += landmarks[i][1] / n;
  }
  let spread = 0;
  let cosSum = 0;
  let sinSum = 0;
  for (let i = 0; i < n; i++) {
    const x = REFERENCE_POINTS[i][0] - meanX;
    const y = REFERENCE_POINTS[i][1] - meanY;
    const u = landmarks[i][0] - meanU;
    const v = landmarks[i][1] - meanV;
    spread += x * x + y * y;
    cosSum += x * u + y * v;
    sinSum += y * u - x * v;
  }
  const a = cosSum / spread;
  const b = sinSum / spread;
  return { a, b, tx: meanU - a * meanX - b * meanY, ty: meanV + b * meanX - a * meanY };
}

/**
 * Wejście modelu mimiki: twarz wycięta z kadru RGBA i wyrównana do 112×112 (cv2.warpAffine
 * z przykładu: interpolacja dwuliniowa, poza kadrem czerń), kanały RGB, (piksel / 255 − 0,5) / 0,5,
 * układ „najpierw cały kanał” (NCHW).
 */
export function faceInput(rgba, width, height, landmarks, out = new Float32Array(3 * FACE_SIZE * FACE_SIZE)) {
  const { a, b, tx, ty } = similarityTransform(landmarks);
  const plane = FACE_SIZE * FACE_SIZE;
  for (let y = 0; y < FACE_SIZE; y++) {
    for (let x = 0; x < FACE_SIZE; x++) {
      const u = a * x + b * y + tx;
      const v = -b * x + a * y + ty;
      const x0 = Math.floor(u);
      const y0 = Math.floor(v);
      const wx = u - x0;
      const wy = v - y0;
      const d = y * FACE_SIZE + x;
      for (let channel = 0; channel < 3; channel++) {
        const top = pixel(rgba, width, height, x0, y0, channel) * (1 - wx) + pixel(rgba, width, height, x0 + 1, y0, channel) * wx;
        const bottom = pixel(rgba, width, height, x0, y0 + 1, channel) * (1 - wx) + pixel(rgba, width, height, x0 + 1, y0 + 1, channel) * wx;
        // zaokrąglenie do całości jak w obrazie 8-bitowym po cv2.warpAffine, potem normalizacja z przykładu
        const value = Math.floor(top * (1 - wy) + bottom * wy + 0.5);
        out[channel * plane + d] = (value / 255 - 0.5) / 0.5;
      }
    }
  }
  return out;
}

function pixel(rgba, width, height, x, y, channel) {
  return x < 0 || y < 0 || x >= width || y >= height ? 0 : rgba[(y * width + x) * 4 + channel];
}

/** Prawdopodobieństwa klas z wyjścia „label” modelu (softmax, liczony raz). */
export function softmax(logits) {
  let max = -Infinity;
  for (const value of logits) if (value > max) max = value;
  const exps = Array.from(logits, (value) => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

/** Procent do pokazania (0–100, liczba całkowita). */
export function toPercent(probability) {
  return Math.round(probability * 100);
}

/**
 * Wygładzanie, żeby etykieta nie migotała. Pamięta `size` ostatnich rozkładów tej samej twarzy
 * i pokazuje ich średnią. Etykieta zmienia się dopiero, gdy inna klasa prowadzi w średniej
 * o co najmniej `switchMargin` (przy dwóch prawie równych minach nie skacze co pomiar).
 * Gdy wybrana twarz jest inna niż poprzednio (ramki pokrywają się mniej niż `sameFaceOverlap`),
 * historia zaczyna się od nowa. Twarz musi zniknąć na `missLimit` pomiarów z rzędu, żeby pojawiło
 * się „Brak twarzy” — pojedynczy pomiar bez twarzy nie zmienia tego, co widać.
 */
export class EmotionSmoother {
  constructor({ size = 5, missLimit = 3, sameFaceOverlap = 0.3, switchMargin = 0.05 } = {}) {
    this.size = size;
    this.missLimit = missLimit;
    this.sameFaceOverlap = sameFaceOverlap;
    this.switchMargin = switchMargin;
    this.reset();
  }

  reset() {
    this.history = [];
    this.face = null;
    this.index = null;
    this.misses = 0;
    this.state = noFace();
  }

  /** `face` — wybrana twarz albo null; `probabilities` — rozkład klas dla niej. Zwraca stan do pokazania. */
  push(face, probabilities) {
    if (!face || !probabilities) {
      this.misses += 1;
      if (this.misses >= this.missLimit || !this.state.present) this.reset();
      return this.state;
    }
    this.misses = 0;
    if (this.face && boxOverlap(face, this.face) < this.sameFaceOverlap) {
      this.history = [];
      this.index = null;
    }
    this.face = face;
    this.history.push(Array.from(probabilities));
    if (this.history.length > this.size) this.history.shift();
    const mean = EMOTIONS.map((_, k) => this.history.reduce((sum, p) => sum + p[k], 0) / this.history.length);
    let top = 0;
    for (let k = 1; k < mean.length; k++) if (mean[k] > mean[top]) top = k;
    if (this.index === null || mean[top] - mean[this.index] >= this.switchMargin) this.index = top;
    this.state = {
      present: true,
      index: this.index,
      id: EMOTIONS[this.index].id,
      label: EMOTIONS[this.index].label,
      probability: mean[this.index],
      percent: toPercent(mean[this.index]),
      probabilities: mean,
      samples: this.history.length,
    };
    return this.state;
  }
}

function noFace() {
  return { present: false, index: null, id: null, label: NO_FACE_LABEL, probability: null, percent: null, probabilities: null, samples: 0 };
}

/** Tekst odczytu, np. „Radość · 87%” albo „Brak twarzy”. */
export function formatReading(state) {
  return state.present ? `${state.label} · ${state.percent}%` : NO_FACE_LABEL;
}
