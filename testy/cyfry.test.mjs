import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { classifyDigit, DigitAttempt, DigitTrace, digitInput, rasterizeDigit, screenPoint } from "../przegladarka/cyfry.js";
import { DigitGestures } from "../przegladarka/gesty-cyfr.js";

const WIDTH = 1280;
const HEIGHT = 720;
const examples = JSON.parse(readFileSync(new URL("./cyfry/slady.json", import.meta.url)));
const model = new URL("../modele/mnist-cnn.onnx", import.meta.url);
const runtime = new URL("../przegladarka/biblioteka/ort/ort.wasm.min.mjs", import.meta.url);
const open = handFixture("commons_dlon_otwarta");
const fists = handFixture("flickr_dwie_piesci");

function handFixture(name) {
  return JSON.parse(readFileSync(new URL(`./punkty/${name}.json`, import.meta.url)));
}

function traced(example, { width = WIDTH, height = HEIGHT, factor = 1, shift = 0, noise = 0, mirror = false, applyMirror = mirror } = {}) {
  const size = Math.min(width, height);
  const trace = new DigitTrace(size);
  for (const path of example.paths) {
    trace.lift();
    const samples = [path[0]];
    for (let i = 1; i < path.length; i += 1) {
      const [x, y] = path[i - 1];
      const [endX, endY] = path[i];
      const steps = Math.ceil(Math.hypot(endX - x, endY - y) / 2);
      for (let step = 1; step <= steps; step += 1) {
        samples.push([x + (endX - x) * step / steps, y + (endY - y) * step / steps]);
      }
    }
    samples.forEach(([x, y], i) => {
      const px = width / 2 + (x - 10) * size / 56 * factor + shift;
      const py = height / 2 + (y - 10) * size / 56 * factor - shift + (i % 2 ? noise : -noise);
      trace.append(screenPoint({ x: (mirror ? width - px : px) / width, y: py / height }, width, height, applyMirror));
    });
  }
  return trace;
}

const seven = examples.find(({ digit }) => digit === 7);
const withCrossbar = examples.find(({ name }) => name === "z poprzeczką");

test("lustro: identyczne piksele A/B dla wszystkich śladów w 16:9 i 4:3", () => {
  for (const [width, height] of [[1280, 720], [640, 480]]) {
    for (const example of examples) {
      const a = rasterizeDigit(traced(example, { width, height }));
      const b = rasterizeDigit(traced(example, { width, height, mirror: true }));
      assert.ok(a?.some(Boolean), example.name);
      assert.deepEqual(a, b, example.name);
    }
  }
  const a = rasterizeDigit(traced(seven));
  const reversed = rasterizeDigit(traced(seven, { mirror: true, applyMirror: false }));
  assert.notDeepEqual(a, reversed, "błędna orientacja asymetrycznej 7 musi dać inny raster");
  assert.deepEqual(screenPoint({ x: 0.1, y: 0.75 }, WIDTH, HEIGHT), { x: 1152, y: 540 });
});

test("raster 28×28: przesunięcie, skala, proporcje, środek masy i antyaliasing", () => {
  for (const example of examples) {
    const pixels = rasterizeDigit(traced(example));
    assert.deepEqual(rasterizeDigit(traced(example, { shift: 100 })), pixels);
    assert.deepEqual(rasterizeDigit(traced(example, { factor: 0.8 })), pixels);
    assert.deepEqual(rasterizeDigit(traced(example, { width: HEIGHT, height: WIDTH })), pixels);
    assert.equal(pixels.length, 784);
    assert.ok(pixels.some((p) => p > 0 && p < 255), example.name);
    const sum = pixels.reduce((acc, p) => acc + p, 0);
    const center = (coordinate) => pixels.reduce((acc, p, i) => acc + p * coordinate(i), 0) / sum;
    assert.ok(Math.abs(center((i) => i % 28) - 13.5) <= 0.53, example.name);
    assert.ok(Math.abs(center((i) => Math.floor(i / 28)) - 13.5) <= 0.53, example.name);
  }
  const one = rasterizeDigit(traced(examples.find(({ digit }) => digit === 1)));
  assert.equal(one.filter((value) => value > 0).length, 40);
});

test("osobne kreski i lekkie drżenie zachowują czytelny ślad", () => {
  const base = traced(withCrossbar);
  const shaky = traced(withCrossbar, { noise: 1.5 });
  assert.equal(base.strokes.length, 2);
  const pixels = rasterizeDigit(base);
  const changed = rasterizeDigit(shaky).filter((value, i) => Math.abs(value - pixels[i]) > 50);
  assert.ok(changed.length < 25);
  const gap = new DigitTrace(720);
  for (const x of [100, 145, 190]) gap.append({ x, y: 100 });
  gap.lift();
  for (const x of [100, 145, 190]) gap.append({ x, y: 280 });
  const image = rasterizeDigit(gap);
  assert.ok(image.slice(13 * 28, 15 * 28).every((p) => p === 0), "brak łącznika między kreskami");
});

test("brak śladu, kropka, niepoprawne punkty i skoki palca", () => {
  const trace = new DigitTrace(720);
  assert.equal(rasterizeDigit(trace), null);
  trace.append({ x: 100, y: 100 });
  trace.append({ x: 100, y: 100 });
  assert.equal(rasterizeDigit(trace), null);
  assert.equal(screenPoint({ x: -0.02, y: 0.5 }, WIDTH, HEIGHT), null);
  assert.equal(screenPoint({ x: NaN, y: 0.5 }, WIDTH, HEIGHT), null);
  for (const x of [110, 125, 600, 150]) trace.append({ x, y: 100 });
  assert.deepEqual(trace.strokes[0].map((p) => p.x), [100, 110, 125, 150]);
  assert.ok(rasterizeDigit(trace));
  for (const x of [600, 630, 640]) trace.append({ x, y: 100 });
  assert.deepEqual(trace.strokes[1].map((p) => p.x), [600, 630, 640]);
});

function moveHand(hand, dx, dy = 0) {
  return hand.map((p) => ({ ...p, x: p.x + dx, y: p.y + dy }));
}

function pinchHand(ratio, fixture = open) {
  const src = fixture.normal.hands[0];
  const hand = src.map((p) => ({ ...p }));
  const size = Math.hypot((hand[9].x - hand[0].x) * fixture.width, (hand[9].y - hand[0].y) * fixture.height);
  hand[4].x = hand[8].x - ratio * size / fixture.width;
  hand[4].y = hand[8].y;
  // Zgięty jeden palec wyklucza polecenie „otwarta dłoń” podczas samego rozsuwania.
  hand[20] = { ...hand[18] };
  return hand;
}

function readGesture(gestures, hands, time, fixture = open, sides = ["Right"]) {
  return gestures.update(hands, sides, fixture.width, fixture.height, time);
}

test("pióro: 80 ms, histereza, natychmiastowe podniesienie i brak linii po utracie dłoni", () => {
  const gestures = new DigitGestures();
  const sample = (ratio, time) => readGesture(gestures, [pinchHand(ratio)], time);
  assert.equal(sample(0.20, 0).pinchPending, true);
  assert.equal(sample(0.20, 79).penDown, false);
  assert.equal(sample(0.20, 80).penDown, true);
  assert.equal(sample(0.32, 90).penDown, true);
  assert.equal(sample(0.43, 100).penDown, false);
  assert.equal(sample(0.32, 120).penDown, false);
  assert.equal(sample(0.20, 140).penDown, false);
  assert.equal(sample(0.20, 220).penDown, true);
  assert.equal(readGesture(gestures, [], 230).penDown, false);
  assert.equal(sample(0.20, 320).penDown, false);
  assert.equal(sample(0.43, 340).penDown, false);
  assert.equal(sample(0.20, 360).penDown, false);
  assert.equal(sample(0.20, 440).penDown, true);
  assert.equal(sample(0.20, 900).penDown, false, "długa przerwa także podnosi pióro");
});

test("otwarta dłoń i pięść: 300/600 ms, ten sam gest tylko raz i reset po zmianie gestu", () => {
  for (const [fixture, expected, hold] of [[open, "read", 300], [fists, "clear", 600]]) {
    for (const hand of [...fixture.normal.hands, ...fixture.mirrored.hands]) {
      const gestures = new DigitGestures();
      const push = (time, hands = [hand]) => readGesture(gestures, hands, time, fixture);
      for (let time = 0; time < hold; time += 50) assert.equal(push(time).action, undefined);
      assert.equal(push(hold - 1).action, undefined);
      assert.equal(push(hold).action, expected);
      assert.equal(push(hold + 100).action, undefined);
      push(hold + 130, []);
      for (let time = hold + 150; time <= hold * 2 + 150; time += 50) assert.equal(push(time).action, undefined);
    }
  }
  const gestures = new DigitGestures();
  const hand = open.normal.hands[0];
  assert.equal(readGesture(gestures, [hand], 0).action, undefined);
  assert.equal(readGesture(gestures, [hand], 400).action, undefined, "przerwa zeruje rozpoczęty gest");
  for (const time of [500, 600]) assert.equal(readGesture(gestures, [hand], time).action, undefined);
  assert.equal(readGesture(gestures, [hand], 700).action, "read");
  readGesture(gestures, [pinchHand(0.5)], 750);
  for (const time of [800, 900, 1000]) assert.equal(readGesture(gestures, [hand], time).action, undefined);
  assert.equal(readGesture(gestures, [hand], 1100).action, "read");
});

test("druga dłoń nie przejmuje aktywnej kreski przy zmianie kolejności detekcji", () => {
  const gestures = new DigitGestures();
  const right = pinchHand(0.2);
  const left = moveHand(open.normal.hands[0], -0.38, 0.12);
  readGesture(gestures, [right], 0);
  assert.equal(readGesture(gestures, [left, right], 80, open, ["Left", "Right"]).penDown, true);
  const tracked = readGesture(gestures, [right, left], 100, open, ["Right", "Left"]);
  assert.deepEqual(tracked.tip, right[8]);
  for (const time of [120, 220, 320, 420, 520]) {
    const lost = readGesture(gestures, [left], time, open, ["Left"]);
    assert.equal(lost.action, undefined);
    assert.equal(lost.penDown, false);
  }
  assert.equal(readGesture(gestures, [right], 540).penDown, false);
});

test("próba: bufor początku, osobne kreski, zachowany odczyt i nowy ślad", async () => {
  const attempt = new DigitAttempt(HEIGHT);
  attempt.update({ pinchPending: true }, { x: 100, y: 100 });
  for (const x of [125, 150, 180]) attempt.update({ penDown: true }, { x, y: 100 });
  attempt.update({}, { x: 200, y: 100 });
  attempt.update({ penDown: true }, { x: 180, y: 130 });
  attempt.update({ penDown: true }, { x: 150, y: 180 });
  assert.deepEqual(attempt.trace.strokes.map((line) => line.length), [4, 2]);
  const pixels = attempt.update({ action: "read" });
  assert.equal(attempt.reading.state, "odczyt");
  assert.ok(pixels);
  await attempt.recognize(pixels, async () => ({ digit: 7, percent: 96 }));
  assert.deepEqual(attempt.reading, { state: "wynik", digit: 7, percent: 96 });
  assert.equal(attempt.update({ action: "read" }), null);
  attempt.update({ penDown: true }, { x: 450, y: 300 });
  assert.equal(attempt.trace.count, 1);
  assert.equal(attempt.reading, null);
  assert.equal(attempt.update({ action: "read" }), null);
  assert.equal(attempt.reading.state, "za-krotka");
});

test("pięść podczas odczytu odrzuca spóźniony wynik", async () => {
  const attempt = new DigitAttempt(HEIGHT);
  attempt.trace = traced(seven);
  const pixels = attempt.update({ action: "read" });
  let finish;
  const result = attempt.recognize(pixels, () => new Promise((resolve) => { finish = resolve; }));
  attempt.update({ action: "clear" });
  finish({ digit: 7, percent: 96 });
  await result;
  assert.equal(attempt.reading, null);
  assert.equal(attempt.trace.count, 0);
});

test("interfejs ONNX: float32 images [1,1,28,28] i stabilny softmax logits [1,10]", async () => {
  const pixels = rasterizeDigit(traced(seven));
  const data = digitInput(pixels);
  assert.ok(data instanceof Float32Array);
  assert.equal(data[0], Math.fround(-0.1307 / 0.3081));
  assert.equal(Math.max(...data), Math.fround((1 - 0.1307) / 0.3081));
  class Tensor {
    constructor(type, data, shape) {
      assert.equal(type, "float32");
      assert.deepEqual(shape, [1, 1, 28, 28]);
      assert.equal(data.length, 784);
    }
  }
  const session = {
    async run({ images }) {
      assert.ok(images instanceof Tensor);
      return { logits: { data: Float32Array.of(1000, 1000, 1000, 1000, 1000, 1000, 1000, 1007, 1000, 1000) } };
    },
  };
  assert.deepEqual(await classifyDigit({ Tensor }, session, pixels), { digit: 7, percent: 99 });
  await assert.rejects(classifyDigit({ Tensor }, { run: async () => ({ logits: { data: [NaN] } }) }, pixels));
});

test("wagi MNIST CNN na śladach 0–9 i parach lustrzanych, ten sam WASM co na stronie", {
  skip: (!existsSync(model) || !existsSync(runtime)) && "uruchom ./uruchom-przegladarka.sh --pobierz",
}, async () => {
  const { loadOrt, WASM_OPTIONS } = await import("../przegladarka/onnx-wasm.js");
  const ort = await loadOrt();
  const session = await ort.InferenceSession.create(readFileSync(model), WASM_OPTIONS);
  try {
    const mainExamples = new Map();
    for (const example of examples) if (!mainExamples.has(example.digit)) mainExamples.set(example.digit, example);
    for (const example of mainExamples.values()) {
      const normal = await classifyDigit(ort, session, rasterizeDigit(traced(example)));
      const mirrored = await classifyDigit(ort, session, rasterizeDigit(traced(example, { mirror: true })));
      assert.equal(normal.digit, example.digit, example.name);
      assert.deepEqual(mirrored, normal, example.name);
      assert.ok(normal.percent >= 0 && normal.percent <= 100);
    }
  } finally {
    await session.release();
  }
});

// 100 cyfr pisanych przez 14 osób (UCI pendigits, CC BY 4.0; testy/ZRODLA.md) — te same próbki co w próbie
// w Chromium 2026-12-06. Ślad z tabletu idzie drogą strony: punkt surowej kamery → lustro → DigitTrace → raster → CNN.
test("wagi MNIST CNN na 100 ludzkich śladach cyfr (14 osób): co najmniej 95 trafnych", {
  skip: (!existsSync(model) || !existsSync(runtime)) && "uruchom ./uruchom-przegladarka.sh --pobierz",
}, async () => {
  const { proby } = JSON.parse(readFileSync(new URL("./cyfry/pendigits-100.json", import.meta.url)));
  const { loadOrt, WASM_OPTIONS } = await import("../przegladarka/onnx-wasm.js");
  const ort = await loadOrt();
  const session = await ort.InferenceSession.create(readFileSync(model), WASM_OPTIONS);
  const step = 0.55 * HEIGHT / 30; // ok. 0,55 wysokości kadru na sekundę przy 30 kl./s
  try {
    const misses = [];
    for (const { cyfra, kreski } of proby) {
      const points = kreski.flat();
      const xs = points.map(([x]) => x);
      const ys = points.map(([, y]) => y);
      const midX = (Math.min(...xs) + Math.max(...xs)) / 2;
      const midY = (Math.min(...ys) + Math.max(...ys)) / 2;
      const scale = 0.35 * HEIGHT / Math.max(1, Math.max(...ys) - Math.min(...ys), (Math.max(...xs) - Math.min(...xs)) * 0.8);
      const trace = new DigitTrace(HEIGHT);
      for (const stroke of kreski) {
        // Tablet: oś y w górę. Ekran: w dół. Kamera widzi lustrzane x.
        const screen = stroke.map(([x, y]) => [WIDTH / 2 + (x - midX) * scale, HEIGHT / 2 - (y - midY) * scale]);
        screen.forEach(([x, y], i) => {
          const [px, py] = screen[i - 1] ?? [x, y];
          const n = i ? Math.max(1, Math.round(Math.hypot(x - px, y - py) / step)) : 1;
          for (let k = 1; k <= n; k += 1) {
            const sx = px + (x - px) * k / n;
            const sy = py + (y - py) * k / n;
            trace.append(screenPoint({ x: 1 - sx / WIDTH, y: sy / HEIGHT }, WIDTH, HEIGHT));
          }
        });
        trace.lift();
      }
      const { digit } = await classifyDigit(ort, session, rasterizeDigit(trace));
      if (digit !== cyfra) misses.push(`${cyfra}→${digit}`);
    }
    assert.ok(misses.length <= 5, `pomyłki (${misses.length}/100): ${misses.join(", ")}`);
    console.log(`ludzkie ślady: ${100 - misses.length}/100 trafnych; pomyłki: ${misses.join(", ") || "brak"}`);
  } finally {
    await session.release();
  }
});
