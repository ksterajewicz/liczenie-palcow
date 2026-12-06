// Tryb „Cyfry”: MediaPipe na surowym obrazie, ślad w układzie ekranu i odczyt przez MNIST CNN.
import { classifyDigit, DigitAttempt, screenPoint } from "./cyfry.js";
import { DigitGestures } from "./gesty-cyfr.js";
import { loadHandLandmarker } from "./model-dloni.js";
import { loadOrt, WASM_OPTIONS } from "./onnx-wasm.js";

const MODEL_URL = "./modele/mnist-cnn.onnx";
const INK = "#f4f1e6";
const HALO = "#101c38";

export function createMode({ video, frame, readout }) {
  let hand;
  let ort;
  let classifier;
  let gestures;
  let attempt;
  let lastTimestamp = -1;
  let cursor = null;
  let drawing = false;

  const canvas = document.createElement("canvas");
  canvas.id = "slad-cyfry";
  canvas.hidden = true;
  canvas.setAttribute("aria-hidden", "true");
  frame.insertBefore(canvas, readout);
  const ctx = canvas.getContext("2d");

  const element = document.createElement("div");
  element.id = "cyfry";
  element.className = "tablica";
  element.hidden = true;
  const tile = document.createElement("span");
  tile.className = "kafel";
  const label = document.createElement("span");
  label.className = "nazwa";
  tile.setAttribute("aria-hidden", "true");
  const hint = document.createElement("span");
  hint.className = "podpowiedz";
  hint.textContent = "Złącz palec wskazujący z kciukiem, by rysować. Rozsuń je, by przerwać kreskę. Otwarta dłoń odczytuje, pięść czyści.";
  const description = document.createElement("div");
  description.className = "opis";
  description.append(label, hint);
  element.append(tile, description);
  readout.append(element);

  function reset() {
    gestures = new DigitGestures();
    attempt = new DigitAttempt(Math.min(video.videoWidth, video.videoHeight));
    cursor = null;
    drawing = false;
  }

  function showReading() {
    const reading = attempt.reading;
    const state = reading?.state ?? (drawing ? "rysuje" : cursor ? "gotowy" : "brak-dloni");
    let title;
    switch (state) {
      case "wynik": title = `Cyfra: ${reading.digit} · ${reading.percent}%`; break;
      case "odczyt": title = "Odczytuję cyfrę…"; break;
      case "za-krotka": title = "Narysuj cyfrę jeszcze raz"; break;
      case "blad-odczytu": title = "Odczyt się nie udał. Narysuj cyfrę jeszcze raz"; break;
      case "rysuje": title = "Rysujesz"; break;
      case "gotowy": title = "Cyfry"; break;
      default: title = "Pokaż dłoń";
    }
    if (label.textContent !== title) label.textContent = title;
    tile.hidden = state !== "wynik";
    if (state === "wynik" && tile.textContent !== String(reading.digit)) tile.textContent = String(reading.digit);
    element.dataset.stanCyfry = state;
    element.dataset.cyfra = reading?.digit ?? "";
    element.dataset.procent = reading?.percent ?? "";
    element.dataset.kreski = String(attempt.trace.strokes.length);
    element.dataset.punkty = String(attempt.trace.count);
  }

  function drawTrace() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const unit = canvas.clientWidth > 0 ? canvas.width / canvas.clientWidth : 1;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [first, ...rest] of attempt.trace.strokes) {
      ctx.moveTo(first.x, first.y);
      if (rest.length === 0) ctx.lineTo(first.x, first.y);
      for (const point of rest) ctx.lineTo(point.x, point.y);
    }
    ctx.lineWidth = 7 * unit;
    ctx.strokeStyle = HALO;
    ctx.stroke();
    ctx.lineWidth = 4 * unit;
    ctx.strokeStyle = INK;
    ctx.stroke();
    if (cursor) {
      ctx.beginPath();
      ctx.arc(cursor.x, cursor.y, 5 * unit, 0, 2 * Math.PI);
      ctx.strokeStyle = HALO;
      ctx.lineWidth = 4 * unit;
      ctx.stroke();
      ctx.strokeStyle = INK;
      ctx.lineWidth = 2 * unit;
      ctx.stroke();
      if (drawing) {
        ctx.fillStyle = INK;
        ctx.fill();
      }
    }
  }

  return {
    id: "cyfry",
    minInterval: 0,
    engine: null,

    async load() {
      if (!ctx) {
        const error = new Error("Canvas 2D niedostępne");
        error.userMessage = {
          title: "Nie można narysować śladu",
          text: ["Otwórz stronę w Brave albo Chromium z włączoną obsługą Canvas 2D."],
        };
        error.state = "blad-canvas";
        throw error;
      }
      ort ??= await loadOrt();
      classifier ??= await ort.InferenceSession.create(MODEL_URL, WASM_OPTIONS);
      hand ??= await loadHandLandmarker();
      this.engine = `${hand.engine} + WASM`;
    },

    start() {
      reset();
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.hidden = false;
      element.hidden = false;
      showReading();
    },

    stop() {
      canvas.hidden = true;
      element.hidden = true;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      attempt = null;
      gestures = null;
      cursor = null;
    },

    analyze(source, now) {
      const width = source.videoWidth;
      const height = source.videoHeight;
      const timestamp = Math.max(now, lastTimestamp + 1);
      lastTimestamp = timestamp;
      const result = hand.detector.detectForVideo(source, timestamp);
      const landmarks = result.landmarks ?? [];
      const sides = (result.handedness ?? []).map((labels) => labels[0]?.categoryName);
      return { landmarks, sides, width, height, now };
    },

    show({ landmarks, sides, width, height, now }) {
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        reset();
      }
      const gesture = gestures.update(landmarks, sides, width, height, now);
      cursor = screenPoint(gesture.tip, width, height);
      drawing = gesture.penDown && cursor !== null;
      const currentAttempt = attempt;
      const pixels = currentAttempt.update(gesture, cursor);
      drawTrace();
      showReading();
      if (pixels) {
        // Nie blokuje pętli kamery. Wynik należy tylko do tej próby i wejścia w tryb.
        currentAttempt.recognize(pixels, (image) => classifyDigit(ort, classifier, image)).then(() => {
          if (attempt === currentAttempt) showReading();
        });
      }
    },
  };
}
