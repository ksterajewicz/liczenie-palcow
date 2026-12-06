// Punkty ekranowe w pikselach klatki, raster MNIST i odczyt klasy 0–9.
// Model: https://huggingface.co/tsilva/mnist-classifier-cnn (MIT), obrazy [1,1,28,28].
import { softmax, toPercent } from "./emocje.js";

export const DIGIT_SIZE = 28;
const SUPERSAMPLE = 4;
const MAX_POINTS = 1600;

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function screenPoint(tip, width, height, mirrored = true) {
  if (!tip || !(tip.x >= 0 && tip.x <= 1 && tip.y >= 0 && tip.y <= 1)) return null;
  // Kwantyzacja subpikselowa usuwa różnicę zaokrąglenia między x i 1 - (1 - x).
  const x = mirrored ? 1 - tip.x : tip.x;
  return { x: Math.round(x * width * 1000) / 1000, y: Math.round(tip.y * height * 1000) / 1000 };
}

export class DigitTrace {
  constructor(frameSide) {
    this.frameSide = frameSide;
    this.strokes = [];
    this.count = 0;
    this.lift();
  }

  lift() {
    this.stroke = null;
    this.jump = null;
  }

  append(point) {
    if (this.count === MAX_POINTS) return;
    if (!point) {
      this.lift();
      return;
    }
    const last = this.stroke?.at(-1);
    if (last && distance(last, point) > this.frameSide * 0.14) {
      // Pojedynczy skok nie jest kreską. Gdy palec zostanie w nowym miejscu, zaczyna się tam osobna.
      if (!this.jump || distance(this.jump, point) > this.frameSide * 0.14) {
        this.jump = point;
        return;
      }
      const restart = this.jump;
      this.lift();
      this.append(restart);
      this.append(point);
      return;
    }
    this.jump = null;
    if (last && distance(last, point) < this.frameSide * 0.0025) return;
    if (!this.stroke) {
      this.stroke = [];
      this.strokes.push(this.stroke);
    }
    this.stroke.push(point);
    this.count += 1;
  }
}

function median(a, b, c) {
  return Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
}

function smooth(stroke, frameSide) {
  return stroke.map((point, i) => {
    const before = stroke[i - 1];
    const after = stroke[i + 1];
    if (!before || !after) return point;
    const candidate = { x: median(before.x, point.x, after.x), y: median(before.y, point.y, after.y) };
    // Ogranicz korektę do drobnego drżenia, zachowując narożniki i końce.
    return distance(candidate, point) <= frameSide * 0.012 ? candidate : point;
  });
}

function paintSegment(ink, a, b) {
  const side = DIGIT_SIZE * SUPERSAMPLE;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lengthSquared = dx * dx + dy * dy;
  for (let y = Math.floor((Math.min(a.y, b.y) - 1) * SUPERSAMPLE);
    y < Math.ceil((Math.max(a.y, b.y) + 1) * SUPERSAMPLE); y += 1) {
    for (let x = Math.floor((Math.min(a.x, b.x) - 1) * SUPERSAMPLE);
      x < Math.ceil((Math.max(a.x, b.x) + 1) * SUPERSAMPLE); x += 1) {
      const px = (x + 0.5) / SUPERSAMPLE - a.x;
      const py = (y + 0.5) / SUPERSAMPLE - a.y;
      const t = lengthSquared ? Math.max(0, Math.min(1, (px * dx + py * dy) / lengthSquared)) : 0;
      if ((px - t * dx) ** 2 + (py - t * dy) ** 2 <= 1) ink[y * side + x] = 1;
    }
  }
}

function downsample(ink) {
  const pixels = new Uint8Array(DIGIT_SIZE ** 2);
  const side = DIGIT_SIZE * SUPERSAMPLE;
  for (let y = 0; y < DIGIT_SIZE; y += 1) {
    for (let x = 0; x < DIGIT_SIZE; x += 1) {
      let coverage = 0;
      for (let row = 0; row < SUPERSAMPLE; row += 1) {
        const offset = (y * SUPERSAMPLE + row) * side + x * SUPERSAMPLE;
        for (let column = 0; column < SUPERSAMPLE; column += 1) coverage += ink[offset + column];
      }
      pixels[y * DIGIT_SIZE + x] = Math.round(coverage * 255 / SUPERSAMPLE ** 2);
    }
  }
  return pixels;
}

function centerMass(pixels) {
  let mass = 0;
  let sumX = 0;
  let sumY = 0;
  let left = DIGIT_SIZE;
  let right = 0;
  let top = DIGIT_SIZE;
  let bottom = 0;
  pixels.forEach((value, i) => {
    if (!value) return;
    const x = i % DIGIT_SIZE;
    const y = Math.floor(i / DIGIT_SIZE);
    mass += value;
    sumX += x * value;
    sumY += y * value;
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  });
  const center = (DIGIT_SIZE - 1) / 2;
  const dx = Math.max(-left, Math.min(DIGIT_SIZE - 1 - right, Math.round(center - sumX / mass)));
  const dy = Math.max(-top, Math.min(DIGIT_SIZE - 1 - bottom, Math.round(center - sumY / mass)));
  const centered = new Uint8Array(pixels.length);
  pixels.forEach((value, i) => {
    if (value) centered[i + dx + dy * DIGIT_SIZE] = value;
  });
  return centered;
}

export function rasterizeDigit(trace) {
  const strokes = trace.strokes.filter((stroke) => stroke.length >= 2).map((stroke) => smooth(stroke, trace.frameSide));
  const points = strokes.flat();
  if (points.length < 3) return null;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const left = Math.min(...xs);
  const top = Math.min(...ys);
  const width = Math.max(...xs) - left;
  const height = Math.max(...ys) - top;
  if (Math.max(width, height) < trace.frameSide * 0.055) return null;
  // 18 px na linię środkową + 2 px na obrys, w polu 28 × 28.
  const scale = 18 / Math.max(width, height);
  const dx = (DIGIT_SIZE - width * scale) / 2;
  const dy = (DIGIT_SIZE - height * scale) / 2;
  const ink = new Uint8Array((DIGIT_SIZE * SUPERSAMPLE) ** 2);
  for (const stroke of strokes) {
    const scaled = stroke.map(({ x, y }) => ({ x: (x - left) * scale + dx, y: (y - top) * scale + dy }));
    for (let i = 1; i < scaled.length; i += 1) paintSegment(ink, scaled[i - 1], scaled[i]);
  }
  return centerMass(downsample(ink));
}

export function digitInput(pixels) {
  return Float32Array.from(pixels, (value) => (value / 255 - 0.1307) / 0.3081);
}

export async function classifyDigit(ort, session, pixels) {
  const images = new ort.Tensor("float32", digitInput(pixels), [1, 1, DIGIT_SIZE, DIGIT_SIZE]);
  const { logits } = await session.run({ images });
  if (logits?.data.length !== 10 || !logits.data.every(Number.isFinite)) {
    throw new Error("Niepoprawne wyjście modelu cyfr");
  }
  const probabilities = softmax(logits.data);
  const digit = probabilities.indexOf(Math.max(...probabilities));
  return { digit, percent: toPercent(probabilities[digit]) };
}

export class DigitAttempt {
  constructor(frameSide) {
    this.frameSide = frameSide;
    this.clear();
  }

  clear() {
    this.trace = new DigitTrace(this.frameSide);
    this.pending = [];
    this.reading = null;
  }

  update({ penDown, pinchPending, action }, point) {
    if (action === "clear") this.clear();
    if (action === "read" && !this.reading) {
      this.pending = [];
      this.trace.lift();
      const pixels = rasterizeDigit(this.trace);
      this.reading = pixels ? { state: "odczyt" } : { state: "za-krotka" };
      return pixels;
    }

    if (penDown && point) {
      if (this.reading) {
        this.trace = new DigitTrace(this.frameSide);
        this.reading = null;
      }
      for (const sample of this.pending) this.trace.append(sample);
      this.pending = [];
      this.trace.append(point);
    } else {
      this.trace.lift();
      if (pinchPending && point) this.pending.push(point);
      else this.pending = [];
    }
    return null;
  }

  async recognize(pixels, classify) {
    const reading = this.reading;
    try {
      const result = await classify(pixels);
      if (reading === this.reading) this.reading = { state: "wynik", ...result };
    } catch (error) {
      if (reading === this.reading) {
        console.error(error);
        this.reading = { state: "blad-odczytu" };
      }
    }
  }
}
