// Test modułu trybu „Emocje” wersji w przeglądarce (przegladarka/emocje.js) bez przeglądarki:
//     node --test testy/
// Wzorzec to testy/emocje/wzorzec.json: wyniki klas gotowego przykładu OpenCV Zoo (YuNet + MobileFaceNet
// przez cv2) na 9 kadrach testowych, zapisane przez testy/zapisz_emocje.py. Są tam surowe wyjścia
// detektora (tylko komórki z jakimkolwiek wynikiem), twarze odczytane z nich przez cv2.FaceDetectorYN,
// przekształcenie wyrównujące twarz, wyjście modelu mimiki i prawdopodobieństwa. JS ma z tych samych
// liczb dostać to samo. Samych zdjęć w repozytorium nie ma (testy/ZRODLA.md), więc sieci tu nie liczą —
// całą drogę z sieciami sprawdza próba w przeglądarce.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  DETECTOR_OUTPUT_NAMES,
  DETECTOR_SIZE,
  DETECTOR_STRIDES,
  EMOTIONS,
  EmotionSmoother,
  FACE_SIZE,
  NMS_THRESHOLD,
  NO_FACE_LABEL,
  REFERENCE_POINTS,
  REFINE_BELOW,
  SAME_FACE_OVERLAP,
  SCORE_THRESHOLD,
  TOP_K,
  boxOverlap,
  decodeFaces,
  detectorInput,
  faceFromWindow,
  faceInput,
  faceToFrame,
  formatReading,
  matchFace,
  needsRefinement,
  nonMaxSuppression,
  refineWindow,
  selectFace,
  similarityTransform,
  softmax,
  toPercent,
  windowInput,
} from "../przegladarka/emocje.js";

const ref = JSON.parse(readFileSync(new URL("./emocje/wzorzec.json", import.meta.url), "utf8"));
const PLANE = DETECTOR_SIZE * DETECTOR_SIZE;

/** Pełne tablice wyjść detektora z zapisanych komórek (reszta zerami), jako float32 — jak z sieci. */
function denseOutputs(raw) {
  const outputs = {};
  for (const stride of DETECTOR_STRIDES) {
    const cells = raw[stride].cells;
    const cls = new Float32Array(cells);
    const obj = new Float32Array(cells);
    const bbox = new Float32Array(cells * 4);
    const kps = new Float32Array(cells * 10);
    raw[stride].index.forEach((cell, i) => {
      cls[cell] = raw[stride].cls[i];
      obj[cell] = raw[stride].obj[i];
      bbox.set(raw[stride].bbox[i], cell * 4);
      kps.set(raw[stride].kps[i], cell * 10);
    });
    Object.assign(outputs, { [`cls_${stride}`]: cls, [`obj_${stride}`]: obj, [`bbox_${stride}`]: bbox, [`kps_${stride}`]: kps });
  }
  return outputs;
}

/** Twarz jako 15 liczb w kolejności cv2.FaceDetectorYN: ramka, 5 punktów, wynik. */
function faceNumbers(face) {
  return [face.x, face.y, face.width, face.height, ...face.landmarks.flat(), face.score];
}

function faceFromNumbers(numbers) {
  const landmarks = [];
  for (let n = 0; n < 5; n++) landmarks.push([numbers[4 + 2 * n], numbers[5 + 2 * n]]);
  return { x: numbers[0], y: numbers[1], width: numbers[2], height: numbers[3], landmarks, score: numbers[14] };
}

function assertClose(actual, expected, tolerance, message) {
  assert.equal(actual.length, expected.length, `${message}: liczba wartości`);
  actual.forEach((value, i) => {
    assert.ok(Math.abs(value - expected[i]) <= tolerance, `${message}: [${i}] ${value} ≠ ${expected[i]} (±${tolerance})`);
  });
}

function assertFaces(actual, expected, tolerance, message) {
  assert.equal(actual.length, expected.length, `${message}: liczba twarzy`);
  actual.forEach((face, i) => assertClose(faceNumbers(face), expected[i], tolerance, `${message}, twarz ${i}`));
}

/** Sztuczny obraz RGBA z wzoru — ten sam wzór co pattern_image w testy/zapisz_emocje.py. */
function patternImage(width, height) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) rgba[i + c] = (x * 3 + y * 5 + c * 40 + ((x >> 3) ^ (y >> 3)) * 9) & 255;
      rgba[i + 3] = 255;
    }
  }
  return rgba;
}

test("klasy modelu w kolejności przykładu i polskie nazwy", () => {
  assert.deepEqual(EMOTIONS.map((emotion) => emotion.id), ref.classes);
  assert.deepEqual(
    EMOTIONS.map((emotion) => emotion.label),
    ["Złość", "Wstręt", "Strach", "Radość", "Neutralna", "Smutek", "Zaskoczenie"],
  );
  assert.equal(NO_FACE_LABEL, "Brak twarzy");
});

test("ustawienia detektora jak w przykładzie i we wzorcu", () => {
  assert.equal(DETECTOR_SIZE, ref.detector.size);
  assert.deepEqual(DETECTOR_STRIDES, ref.detector.strides);
  assert.equal(SCORE_THRESHOLD, ref.detector.score_threshold);
  assert.equal(NMS_THRESHOLD, ref.detector.nms_threshold);
  assert.equal(TOP_K, ref.detector.top_k);
  assert.equal(REFINE_BELOW, ref.detector.refine_below);
  assert.equal(SAME_FACE_OVERLAP, ref.detector.same_face_overlap);
  assert.equal(DETECTOR_OUTPUT_NAMES.length, 12);
  assert.equal(REFERENCE_POINTS.length, 5);
  assert.equal(FACE_SIZE, 112);
});

test("we wzorcu jest 7 zdjęć, pusty kadr i kadr z dwiema twarzami", () => {
  assert.deepEqual(
    ref.cases.map((c) => c.name),
    ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised", "pusty", "dwie_twarze"],
  );
});

for (const c of ref.cases) {
  test(`${c.name}: twarze z wyjść detektora jak z cv2.FaceDetectorYN (kadr zmniejszony do 640)`, () => {
    const faces640 = decodeFaces(denseOutputs(c.coarse.raw));
    assertFaces(faces640, c.coarse.faces640, 2e-3, "wejście detektora");
    const faces = faces640.map((face) => faceToFrame(face, c.coarse.scale));
    assertFaces(faces, c.coarse.faces, 4e-3, "układ kadru");
    const selected = selectFace(faces);
    assert.equal(selected ? faces.indexOf(selected) : null, c.coarse.selected, "wybrana twarz");
  });

  if (c.coarse.selected === null) continue;

  test(`${c.name}: ${c.fine ? "mała twarz → drugie przejście na wycinku 1:1" : "duża twarz → jedno przejście"}`, () => {
    const coarse = faceFromNumbers(c.coarse.faces[c.coarse.selected]);
    assert.equal(needsRefinement(coarse, c.coarse.scale), c.fine !== null);
    let face = coarse;
    if (c.fine) {
      const corner = refineWindow(coarse, ref.frame.width, ref.frame.height);
      assert.deepEqual([corner.x, corner.y], c.fine.window, "położenie wycinka");
      const fine640 = decodeFaces(denseOutputs(c.fine.raw));
      assertFaces(fine640, c.fine.faces640, 2e-3, "wycinek");
      const fine = fine640.map((candidate) => faceFromWindow(candidate, corner.x, corner.y));
      assertFaces(fine, c.fine.faces, 4e-3, "wycinek w układzie kadru");
      const matched = matchFace(fine, coarse);
      assert.equal(matched ? fine.indexOf(matched) : null, c.fine.selected, "ta sama twarz w wycinku");
      face = matched ?? coarse;
    }
    assertClose(faceNumbers(face), c.face, 4e-3, "twarz dla modelu mimiki");
  });

  test(`${c.name}: wyrównanie twarzy jak FaceAlignment z przykładu`, () => {
    const face = faceFromNumbers(c.face);
    const { a, b, tx, ty } = similarityTransform(face.landmarks);
    const [refA, refB, refTx, refTy] = c.aligned_to_frame;
    // punkty we wzorcu mają 7 cyfr znaczących, stąd tolerancje
    assertClose([a, b], [refA, refB], 2e-5, "obrót i skala");
    assertClose([tx, ty], [refTx, refTy], 2e-3, "przesunięcie");
  });

  test(`${c.name}: softmax i klasa → ${c.result.class}`, () => {
    const probabilities = softmax(c.result.logits);
    assertClose(probabilities, c.result.probabilities, 2e-5, "prawdopodobieństwa");
    const top = probabilities.indexOf(Math.max(...probabilities));
    assert.equal(EMOTIONS[top].id, c.result.class);
    const state = new EmotionSmoother().push(faceFromNumbers(c.face), probabilities);
    assert.equal(state.id, c.result.class);
    assert.equal(state.percent, Math.round(Math.max(...c.result.probabilities) * 100));
  });

  test(`${c.name}: przykład na pełnym kadrze i przygotowanie jak w przeglądarce opisują tę samą twarz`, () => {
    const example = faceFromNumbers(c.example.faces[c.example.selected]);
    assert.ok(boxOverlap(example, faceFromNumbers(c.face)) > 0.6);
    assert.ok(ref.classes.includes(c.example.results[c.example.selected].class));
  });
}

test("pusty kadr → brak twarzy", () => {
  const c = ref.cases.find((x) => x.name === "pusty");
  assert.deepEqual(decodeFaces(denseOutputs(c.coarse.raw)), []);
  assert.equal(selectFace([]), null);
  assert.equal(c.face, null);
  const state = new EmotionSmoother().push(null, null);
  assert.equal(state.present, false);
  assert.equal(formatReading(state), "Brak twarzy");
});

test("dwie twarze → opisywana jest większa", () => {
  const c = ref.cases.find((x) => x.name === "dwie_twarze");
  const faces = c.coarse.faces.map(faceFromNumbers);
  assert.equal(faces.length, 2);
  const [larger, smaller] = faces[0].width * faces[0].height > faces[1].width * faces[1].height ? faces : [faces[1], faces[0]];
  assert.equal(selectFace(faces), larger);
  assert.equal(selectFace([...faces].reverse()), larger);
  // mniejsza była wybrana poprzednio, ale jest dużo mniejsza — i tak wygrywa większa
  assert.equal(selectFace(faces, smaller), larger);
  assert.equal(c.result.class, "happy");
});

test("wybór twarzy: przy prawie równych wygrywa ta sama co poprzednio", () => {
  const face = (x, size) => ({ x, y: 100, width: size, height: size, landmarks: [], score: 0.9 });
  const left = face(100, 200);
  const right = face(500, 190); // 90% pola lewej
  assert.equal(selectFace([left, right]), left);
  assert.equal(selectFace([left, right], face(505, 188)), right, "poprzednio prawa → zostaje prawa");
  assert.equal(selectFace([left, right], face(95, 200)), left);
  assert.equal(selectFace([left, right], face(900, 50)), left, "poprzednia zniknęła → największa");
  const small = face(500, 120); // 36% pola lewej — za mała, żeby utrzymać wybór
  assert.equal(selectFace([left, small], face(500, 120)), left);
  assert.equal(selectFace(null), null);
});

test("usuwanie powtórzeń tej samej twarzy (NMS jak w OpenCV)", () => {
  const face = (x, y, size, score) => ({ x, y, width: size, height: size, landmarks: [], score });
  const best = face(100, 100, 100, 0.9);
  const duplicate = face(110, 105, 100, 0.8); // pokrycie ok. 0,75 z `best`
  const other = face(400, 100, 100, 0.7);
  const weak = face(700, 100, 100, 0.5); // poniżej progu wyniku
  assert.deepEqual(nonMaxSuppression([duplicate, weak, other, best]), [best, other]);
  assert.deepEqual(nonMaxSuppression([duplicate, other, best], SCORE_THRESHOLD, NMS_THRESHOLD, 1), [best]);
  const touching = face(170, 100, 100, 0.8); // pokrycie 30/170 ≈ 0,18 < 0,3 → zostaje
  assert.deepEqual(nonMaxSuppression([best, touching]), [best, touching]);
  assert.equal(boxOverlap(best, best), 1);
  assert.equal(boxOverlap(best, other), 0);
});

test("ta sama twarz w drugim przejściu: największe pokrycie, a przy za małym zostaje pierwsza", () => {
  const face = (x, y) => ({ x, y, width: 100, height: 120, landmarks: [], score: 0.9 });
  const target = face(300, 200);
  const near = face(305, 204);
  const far = face(600, 200);
  assert.equal(matchFace([far, near], target), near);
  assert.equal(matchFace([far], target), null);
  assert.equal(matchFace([], target), null);
  assert.equal(needsRefinement({ height: 300 }, 0.5), true, "150 px na wejściu detektora");
  assert.equal(needsRefinement({ height: 320 }, 0.5), false, "160 px na wejściu detektora");
  assert.equal(needsRefinement({ height: 100 }, 1), false, "kadr nie był zmniejszany");
});

for (const check of ref.obraz.fit) {
  test(`wejście detektora z kadru ${check.width}×${check.height}: zmniejszanie jak cv2.resize (INTER_AREA)`, () => {
    const { data, scale } = detectorInput(patternImage(check.width, check.height), check.width, check.height);
    assert.equal(scale, check.scale);
    assert.equal(data.length, 3 * PLANE);
    // całkowity stosunek zmniejszenia (1, 2, 3) musi wyjść co do jednego; przy ułamkowym dopuszczamy 1 poziom
    const exact = Number.isInteger(1 / check.scale);
    let worst = 0;
    check.positions.forEach((position, i) => {
      for (let channel = 0; channel < 3; channel++) {
        worst = Math.max(worst, Math.abs(data[channel * PLANE + position] - check.bgr[i][channel]));
      }
    });
    assert.ok(worst <= (exact ? 0 : 1), `największa różnica ${worst}`);
  });
}

for (const check of ref.obraz.window) {
  test(`wycinek 1:1 z kadru ${check.width}×${check.height} wokół twarzy w (${check.face[0]}, ${check.face[1]})`, () => {
    const [x, y, width, height] = check.face;
    const corner = refineWindow({ x, y, width, height }, check.width, check.height);
    assert.deepEqual([corner.x, corner.y], check.window);
    const data = windowInput(patternImage(check.width, check.height), check.width, check.height, corner.x, corner.y);
    check.positions.forEach((position, i) => {
      const bgr = [data[position], data[PLANE + position], data[2 * PLANE + position]];
      assert.deepEqual(bgr, check.bgr[i], `piksel ${position}`);
    });
  });
}

for (const check of ref.obraz.warp) {
  test(`twarz wycięta z kadru ${check.width}×${check.height} jak cv2.warpAffine z przykładu`, () => {
    const data = faceInput(patternImage(check.width, check.height), check.width, check.height, check.landmarks);
    assert.equal(data.length, 3 * FACE_SIZE * FACE_SIZE);
    let worst = 0;
    let total = 0;
    check.positions.forEach((position, i) => {
      for (let channel = 0; channel < 3; channel++) {
        const value = Math.round((data[channel * FACE_SIZE * FACE_SIZE + position] * 0.5 + 0.5) * 255);
        const difference = Math.abs(value - check.rgb[i][channel]);
        worst = Math.max(worst, difference);
        total += difference;
      }
    });
    const mean = total / (check.positions.length * 3);
    assert.ok(worst <= 2 && mean <= 0.5, `największa różnica ${worst}, średnia ${mean.toFixed(3)} (poziomy 0–255)`);
  });
}

test("softmax: suma 1, bez przepełnienia, niezależny od przesunięcia", () => {
  const p = softmax([1, 2, 3]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assertClose(softmax([1001, 1002, 1003]), p, 1e-12, "przesunięcie");
  assertClose(softmax(new Float32Array([0, 0])), [0.5, 0.5], 1e-12, "równe");
  assert.equal(toPercent(0.8749), 87);
  assert.equal(toPercent(0.875), 88);
  assert.equal(toPercent(1), 100);
});

test("wygładzanie: średnia z 5 pomiarów tej samej twarzy", () => {
  const face = { x: 100, y: 100, width: 200, height: 240 };
  const only = (index, value) => EMOTIONS.map((_, k) => (k === index ? value : (1 - value) / 6));
  const smoother = new EmotionSmoother();
  const first = smoother.push(face, only(3, 0.9));
  assert.equal(first.id, "happy");
  assert.equal(first.percent, 90);
  assert.equal(formatReading(first), "Radość · 90%");
  smoother.push(face, only(3, 0.7));
  const third = smoother.push(face, only(3, 0.8));
  assert.ok(Math.abs(third.probability - 0.8) < 1e-12);
  assert.equal(third.samples, 3);
  for (let i = 0; i < 5; i++) smoother.push(face, only(3, 0.6));
  assert.ok(Math.abs(smoother.state.probability - 0.6) < 1e-12, "starsze pomiary wypadły");
  assert.equal(smoother.state.samples, 5);
});

test("wygładzanie: etykieta nie skacze przy prawie równych minach ani po jednym złym pomiarze", () => {
  const face = { x: 100, y: 100, width: 200, height: 240 };
  const mix = (fearful, surprised) => EMOTIONS.map((e) => ({ fearful, surprised }[e.id] ?? (1 - fearful - surprised) / 5));
  const smoother = new EmotionSmoother();
  assert.equal(smoother.push(face, mix(0.5, 0.45)).id, "fearful");
  // zaskoczenie prowadzi w średniej o mniej niż 0,05 → zostaje strach
  assert.equal(smoother.push(face, mix(0.44, 0.55)).id, "fearful");
  assert.ok(Math.abs(smoother.state.probability - 0.47) < 1e-12, "procent dotyczy pokazywanej etykiety");
  // przewaga rośnie ponad 0,05 → etykieta się zmienia
  assert.equal(smoother.push(face, mix(0.3, 0.65)).id, "surprised");
  // pojedynczy pomiar w drugą stronę nie cofa etykiety
  assert.equal(smoother.push(face, mix(0.6, 0.35)).id, "surprised");
});

test("wygładzanie: „Brak twarzy” dopiero po 3 pomiarach bez twarzy, nowa twarz zaczyna od zera", () => {
  const face = { x: 100, y: 100, width: 200, height: 240 };
  const happy = EMOTIONS.map((e) => (e.id === "happy" ? 0.94 : 0.01));
  const sad = EMOTIONS.map((e) => (e.id === "sad" ? 0.94 : 0.01));
  const smoother = new EmotionSmoother();
  assert.equal(smoother.push(null, null).present, false, "na starcie nie ma czego podtrzymywać");
  smoother.push(face, happy);
  assert.equal(smoother.push(null, null).id, "happy");
  assert.equal(smoother.push(null, null).id, "happy");
  const gone = smoother.push(null, null);
  assert.equal(gone.present, false);
  assert.equal(gone.label, NO_FACE_LABEL);
  assert.equal(formatReading(gone), "Brak twarzy");
  // po przerwie krótszej niż limit licznik braków się zeruje
  smoother.push(face, happy);
  smoother.push(null, null);
  smoother.push(face, happy);
  smoother.push(null, null);
  assert.equal(smoother.push(null, null).id, "happy");
  // inna twarz (ramka w innym miejscu): historia od nowa, więc od razu jej mina
  const elsewhere = { x: 700, y: 120, width: 180, height: 220 };
  for (let i = 0; i < 4; i++) smoother.push(face, happy);
  const other = smoother.push(elsewhere, sad);
  assert.equal(other.id, "sad");
  assert.equal(other.samples, 1);
});
