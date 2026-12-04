// Testy części bez przeglądarki trybu „Zamiana twarzy” (przegladarka/zamiana.js) na stałych punktach.
// Twarze testowe to kanoniczna siatka MediaPipe (modele/canonical_face_model.obj, pobierana przez
// ./uruchom-przegladarka.sh) rzutowana na kadr 1280×720 i przesunięta, obrócona albo przeskalowana —
// bez żadnego zdjęcia. Testy, które potrzebują siatki, są pomijane, gdy pliku jeszcze nie pobrano.
// Uruchomienie: node --test testy/
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import {
  CHEEK_SAMPLES,
  FACE_OVAL,
  LEFT_EYE,
  MESH_TRIANGLES,
  MESH_VERTICES,
  MOUTH_INNER,
  PairTracker,
  RIGHT_EYE,
  SETTINGS,
  TEXTS,
  buildSwap,
  colorGain,
  createSwapBuffers,
  faceBox,
  faceCountStatus,
  fillVertices,
  mapPoint,
  meshBoundary,
  pairProblem,
  parseObj,
  patchMean,
  prepareMesh,
  selectTriangles,
  skinColor,
  smoothGain,
  toPixels,
  turnRatio,
} from "../przegladarka/zamiana.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const OBJ_FILE = join(ROOT, "modele", "canonical_face_model.obj");
const HAVE_MESH = existsSync(OBJ_FILE);
const needsMesh = { skip: !HAVE_MESH && "siatka nie jest pobrana (./uruchom-przegladarka.sh --pobierz)" };
const OBJ = HAVE_MESH ? parseObj(readFileSync(OBJ_FILE, "utf8")) : null;
const MESH = HAVE_MESH ? prepareMesh(OBJ) : null;
const W = 1280;
const H = 720;

/**
 * Twarz testowa: wierzchołki siatki kanonicznej (x w prawo, y w górę, cm) jako punkty kadru:
 * środek (cx, cy), wysokość twarzy ok. `size` px, obrót o `angle` stopni; y odwrócone (w kadrze w dół).
 */
function canonicalFace({ cx, cy, size, angle = 0 }) {
  const scale = size / 17.7; // wysokość siatki kanonicznej ≈ 17,7 cm
  const cos = Math.cos((angle * Math.PI) / 180);
  const sin = Math.sin((angle * Math.PI) / 180);
  const points = new Float32Array(MESH_VERTICES * 2);
  for (let i = 0; i < MESH_VERTICES; i += 1) {
    const x = OBJ.vertices[3 * i] * scale;
    const y = -OBJ.vertices[3 * i + 1] * scale;
    points[2 * i] = cx + cos * x - sin * y;
    points[2 * i + 1] = cy + sin * x + cos * y;
  }
  return points;
}

/** Twarz bez siatki: obrys na elipsie, reszta punktów w środku, nos pośrodku — do testów pary. */
function ellipseFace({ cx, cy, size }) {
  const points = new Float32Array(MESH_VERTICES * 2);
  for (let i = 0; i < MESH_VERTICES; i += 1) {
    const angle = (i * 137.5 * Math.PI) / 180;
    const radius = 0.3 * ((i * 7919) % 100) / 100;
    points[2 * i] = cx + radius * size * 0.8 * Math.cos(angle);
    points[2 * i + 1] = cy + radius * size * Math.sin(angle);
  }
  FACE_OVAL.forEach((index, n) => {
    const angle = (2 * Math.PI * n) / FACE_OVAL.length - Math.PI / 2;
    points[2 * index] = cx + 0.4 * size * Math.cos(angle);
    points[2 * index + 1] = cy + 0.5 * size * Math.sin(angle);
  });
  points[2] = cx; // punkt 1: czubek nosa
  points[3] = cy;
  return points;
}

const tri = (points, i, j, k) => [i, j, k].map((n) => [points[2 * n], points[2 * n + 1]]);
const close = (actual, expected, tolerance, message) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${message}: ${actual} zamiast ${expected}`);

// ---------- siatka ----------

test("odczyt OBJ: numery od 0, z segmentów v/vt liczy się pierwsza liczba", () => {
  const obj = parseObj("# próba\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.5 0.5\nf 1/1 2/1 3/1\nf 3 2 1\n");
  assert.equal(obj.vertexCount, 3);
  assert.deepEqual([...obj.triangles], [0, 1, 2, 2, 1, 0]);
  assert.throws(() => parseObj("v 0 0 0\nf 1 2 3\n"), /poza zakresem/);
  assert.throws(() => parseObj("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3 4\n"), /trójkątem/);
});

test("siatka kanoniczna: 468 wierzchołków, 898 trójkątów, brzeg = obrys twarzy MediaPipe", needsMesh, () => {
  assert.equal(OBJ.vertexCount, MESH_VERTICES);
  assert.equal(OBJ.triangles.length, MESH_TRIANGLES * 3);
  const boundary = meshBoundary(OBJ.triangles);
  assert.equal(boundary.edges.length, 36);
  assert.deepEqual([...boundary.vertices].sort((a, b) => a - b), [...FACE_OVAL].sort((a, b) => a - b));
});

test("wnętrza ust i oczu wycięte: 18 + 14 + 14 trójkątów, każdy w całości na jednym obrysie", needsMesh, () => {
  assert.equal(MESH.removed, 46);
  assert.equal(MESH.triangles.length, (MESH_TRIANGLES - 46) * 3);
  const sets = [MOUTH_INNER, LEFT_EYE, RIGHT_EYE].map((list) => new Set(list));
  for (let t = 0; t < MESH.triangles.length; t += 3) {
    const triangle = [...MESH.triangles.slice(t, t + 3)];
    assert.ok(!sets.some((set) => triangle.every((index) => set.has(index))), `trójkąt ${triangle} jest we wnętrzu`);
  }
  // punkty obrysów ust i oczu nadal należą do siatki (wargi i powieki są przenoszone)
  const used = new Set(MESH.triangles);
  for (const index of [...MOUTH_INNER, ...LEFT_EYE, ...RIGHT_EYE]) assert.ok(used.has(index), `punkt ${index}`);
});

test("maska: 0 na obrysie twarzy, 1 w środku, rośnie od brzegu, miękki brzeg ust i oczu", needsMesh, () => {
  for (const index of FACE_OVAL) assert.equal(MESH.alpha[index], 0, `obrys ${index}`);
  assert.equal(MESH.alpha[1], 1, "czubek nosa");
  assert.equal(MESH.alpha[168], 1, "nasada nosa");
  for (const index of CHEEK_SAMPLES) assert.ok(MESH.alpha[index] > 0.9, `policzek ${index}: ${MESH.alpha[index]}`);
  for (const index of [...MOUTH_INNER, ...LEFT_EYE, ...RIGHT_EYE]) {
    assert.ok(MESH.alpha[index] <= SETTINGS.holeEdgeAlpha, `obrys ust/oka ${index}`);
  }
  assert.ok(MESH.alpha.every((value) => value >= 0 && value <= 1));
  // wzdłuż linii od brzegu czoła (10) w dół do nosa: krycie nie maleje
  const line = [10, 151, 9, 8, 168, 6];
  for (let n = 1; n < line.length; n += 1) {
    assert.ok(MESH.alpha[line[n]] >= MESH.alpha[line[n - 1]], `${line[n - 1]} → ${line[n]}`);
  }
  // pas wygaszania jest wąski: większość wierzchołków ma pełne krycie
  const full = MESH.alpha.filter((value) => value === 1).length;
  assert.ok(full > MESH_VERTICES * 0.5, `pełne krycie: ${full}`);
});

// ---------- przeniesienie trójkątów ----------

test("mapowanie trójkąta: wierzchołki i środek celu trafiają w wierzchołki i środek źródła", () => {
  const from = [
    [100, 100],
    [200, 120],
    [130, 220],
  ];
  // źródło: obrót o 30°, skala 1,7 i przesunięcie
  const transform = ([x, y]) => {
    const a = (30 * Math.PI) / 180;
    return [1.7 * (Math.cos(a) * x - Math.sin(a) * y) + 400, 1.7 * (Math.sin(a) * x + Math.cos(a) * y) - 50];
  };
  const to = from.map(transform);
  from.forEach((vertex, n) => {
    const mapped = mapPoint(from, to, vertex);
    close(mapped[0], to[n][0], 1e-9, `x wierzchołka ${n}`);
    close(mapped[1], to[n][1], 1e-9, `y wierzchołka ${n}`);
  });
  const centroid = [(100 + 200 + 130) / 3, (100 + 120 + 220) / 3];
  const mapped = mapPoint(from, to, centroid);
  const expected = transform(centroid);
  close(mapped[0], expected[0], 1e-9, "x środka");
  close(mapped[1], expected[1], 1e-9, "y środka");
});

for (const [name, b] of [
  ["przesunięcie", { cx: 940, cy: 380, size: 300 }],
  ["obrót o 15°", { cx: 940, cy: 360, size: 300, angle: 15 }],
  ["skala 0,7", { cx: 940, cy: 360, size: 210 }],
]) {
  test(`A→B i B→A po zmianie (${name}): położenie z celu, tekstura ze źródła`, needsMesh, () => {
    const a = canonicalFace({ cx: 340, cy: 360, size: 300 });
    const bFace = canonicalFace(b);
    const swap = buildSwap(MESH, [a, bFace], W, H, createSwapBuffers());
    assert.ok(swap.ok, `odrzucone ${swap.rejectedShare}`);
    for (const [n, source, target] of [
      [0, a, bFace],
      [1, bFace, a],
    ]) {
      const { vertices, indices, count, rejected } = swap.directions[n];
      // w rzucie na płaszczyznę kilka trójkątów siatki ma pole poniżej 0,25 px² — te są pomijane
      assert.ok(rejected <= 6, `kierunek ${n}: odrzucone ${rejected}`);
      assert.equal(count, MESH.triangles.length - 3 * rejected);
      for (let i = 0; i < MESH_VERTICES; i += 1) {
        // przestrzeń obcinania WebGL z punktu celu, współrzędne tekstury z punktu źródła
        close(vertices[5 * i], (2 * target[2 * i]) / W - 1, 1e-5, `x ${i}`);
        close(vertices[5 * i + 1], 1 - (2 * target[2 * i + 1]) / H, 1e-5, `y ${i}`);
        close(vertices[5 * i + 2], source[2 * i] / W, 1e-6, `u ${i}`);
        close(vertices[5 * i + 3], source[2 * i + 1] / H, 1e-6, `v ${i}`);
        assert.equal(vertices[5 * i + 4], MESH.alpha[i]);
      }
      // środek każdego trójkąta celu pokazuje środek tego samego trójkąta źródła
      for (let t = 0; t < count; t += 3) {
        const [i, j, k] = indices.slice(t, t + 3);
        const to = tri(target, i, j, k);
        const from = tri(source, i, j, k);
        const center = (points) => [0, 1].map((axis) => (points[0][axis] + points[1][axis] + points[2][axis]) / 3);
        const mapped = mapPoint(to, from, center(to));
        close(mapped[0], center(from)[0], 1e-3, `środek x trójkąta ${i},${j},${k}`);
        close(mapped[1], center(from)[1], 1e-3, `środek y trójkąta ${i},${j},${k}`);
      }
    }
  });
}

test("odrzucane trójkąty: znikome pole, odwrócone, poza kadrem", needsMesh, () => {
  const a = canonicalFace({ cx: 340, cy: 360, size: 300 });
  const b = canonicalFace({ cx: 940, cy: 360, size: 300 });
  const out = new Uint16Array(MESH_TRIANGLES * 3);
  const [i, j, k] = MESH.triangles.slice(0, 3);
  const all = MESH.triangles.length / 3;
  const contains = (count, triangle) => {
    for (let t = 0; t < count; t += 3) if (out[t] === triangle[0] && out[t + 1] === triangle[1] && out[t + 2] === triangle[2]) return true;
    return false;
  };
  // 1. zerowe pole w celu: trzy wierzchołki w jednym miejscu
  const flat = Float32Array.from(b);
  for (const n of [j, k]) {
    flat[2 * n] = flat[2 * i];
    flat[2 * n + 1] = flat[2 * i + 1];
  }
  let result = selectTriangles(MESH.triangles, a, flat, W, H, out);
  assert.ok(!contains(result.count, [i, j, k]), "trójkąt o zerowym polu przeszedł");
  assert.ok(result.rejected >= 1);
  // 2. zerowe pole w źródle
  result = selectTriangles(MESH.triangles, flat, a, W, H, out);
  assert.ok(!contains(result.count, [i, j, k]));
  // 3. cała twarz celu w odbiciu (każdy trójkąt odwrócony) → wszystkie odrzucone
  const mirrored = Float32Array.from(b, (value, n) => (n % 2 === 0 ? 2 * 940 - value : value));
  result = selectTriangles(MESH.triangles, a, mirrored, W, H, out);
  assert.equal(result.count, 0);
  assert.equal(result.rejected, all);
  // 4. twarz źródła częściowo poza kadrem → trójkąty z wierzchołkiem poza kadrem odrzucone, reszta zostaje
  const outside = canonicalFace({ cx: 60, cy: 360, size: 300 });
  result = selectTriangles(MESH.triangles, outside, b, W, H, out);
  assert.ok(result.rejected > 0 && result.count > 0);
  for (let t = 0; t < result.count; t += 1) assert.ok(outside[2 * out[t]] >= 0, "wierzchołek poza kadrem");
  // i wtedy cała zamiana jest niepewna
  assert.equal(buildSwap(MESH, [outside, b], W, H, createSwapBuffers()).ok, false);
});

test("jedno odbicie lustrzane: współrzędne bez odwracania x (odbija tylko CSS #obraz)", () => {
  const landmarks = Array.from({ length: 478 }, () => ({ x: 0.25, y: 0.1, z: 0 }));
  const points = toPixels(landmarks, W, H);
  assert.equal(points.length, MESH_VERTICES * 2); // bez 10 punktów tęczówek
  assert.equal(points[0], 0.25 * W);
  assert.equal(points[1], 0.1 * H);
  const alpha = new Float32Array(MESH_VERTICES).fill(1);
  const vertices = fillVertices(points, points, alpha, W, H, new Float32Array(MESH_VERTICES * 5));
  close(vertices[0], -0.5, 1e-6, "x po lewej stronie klatki zostaje po lewej (−0,5)");
  close(vertices[1], 0.8, 1e-6, "y: góra klatki = góra ekranu");
  close(vertices[2], 0.25, 1e-6, "u bez odwracania");
  close(vertices[3], 0.1, 1e-6, "v: 0 = górny wiersz klatki");
  // w kodzie trybu nie ma drugiego odbicia (CSS odbija #obraz razem z kamerą i płótnem WebGL)
  const source = readFileSync(join(ROOT, "przegladarka", "tryb-zamiana.js"), "utf8");
  assert.doesNotMatch(source, /scaleX\(-1\)|setTransform\(-1|scale\(-1/);
  assert.doesNotMatch(source, /UNPACK_FLIP_Y/);
  const css = readFileSync(join(ROOT, "przegladarka", "styl.css"), "utf8");
  assert.equal(css.match(/scaleX\(-1\)/g)?.length, 1);
});

// ---------- liczba twarzy i para ----------

test("0, 1, 2, 3 i więcej twarzy: efekt wchodzi w grę tylko przy dwóch", () => {
  assert.deepEqual(faceCountStatus(0), { status: "za-malo", hint: "Potrzebne są dwie osoby" });
  assert.deepEqual(faceCountStatus(1), { status: "za-malo", hint: "Potrzebne są dwie osoby" });
  assert.equal(faceCountStatus(2).status, "para");
  assert.deepEqual(faceCountStatus(3), { status: "za-duzo", hint: "W kadrze mogą być tylko dwie osoby" });
  assert.equal(faceCountStatus(5).status, "za-duzo");
});

const left = { cx: 340, cy: 360, size: 260 };
const right = { cx: 940, cy: 360, size: 260 };

test("para włącza się po kilku zgodnych klatkach, trzecia twarz i utrata pary wyłączają od razu", () => {
  const tracker = new PairTracker();
  const a = ellipseFace(left);
  const b = ellipseFace(right);
  const c = ellipseFace({ cx: 640, cy: 150, size: 160 });
  for (let n = 1; n < SETTINGS.stableFrames; n += 1) {
    const state = tracker.update([a, b], W, H);
    assert.equal(state.status, "czeka", `klatka ${n}`);
    assert.equal(state.pair, null);
  }
  let state = tracker.update([a, b], W, H);
  assert.equal(state.status, "dziala");
  assert.equal(state.pair.length, 2);
  // trzecia osoba → od razu zwykły obraz
  state = tracker.update([a, b, c], W, H);
  assert.equal(state.status, "za-duzo");
  assert.equal(state.hint, TEXTS.tooMany);
  assert.equal(state.pair, null);
  // znowu dwie → znowu trzeba kilku klatek
  assert.equal(tracker.update([a, b], W, H).status, "czeka");
  for (let n = 1; n < SETTINGS.stableFrames; n += 1) tracker.update([a, b], W, H);
  assert.equal(tracker.active, true);
  // zniknięcie jednej twarzy → od razu koniec, 0 twarzy → to samo
  state = tracker.update([a], W, H);
  assert.equal(state.status, "za-malo");
  assert.equal(state.hint, TEXTS.needTwo);
  assert.equal(tracker.active, false);
  assert.equal(tracker.update([], W, H).status, "za-malo");
  // powrót pary
  for (let n = 0; n < SETTINGS.stableFrames; n += 1) state = tracker.update([b, a], W, H);
  assert.equal(state.status, "dziala");
});

test("zamiana kolejności detekcji: para zostaje ta sama (A po lewej, B po prawej), efekt trwa", () => {
  const tracker = new PairTracker();
  const a = ellipseFace(left);
  const b = ellipseFace(right);
  for (let n = 0; n < SETTINGS.stableFrames; n += 1) tracker.update([b, a], W, H);
  assert.equal(tracker.active, true);
  assert.ok(faceBox(tracker.pair[0]).cx < faceBox(tracker.pair[1]).cx, "na początku: lewa twarz pierwsza");
  // model podaje twarze raz w jednej, raz w drugiej kolejności, twarze lekko się ruszają
  for (let n = 1; n <= 6; n += 1) {
    const a2 = ellipseFace({ ...left, cx: left.cx + 4 * n });
    const b2 = ellipseFace({ ...right, cx: right.cx - 4 * n });
    const state = tracker.update(n % 2 ? [b2, a2] : [a2, b2], W, H);
    assert.equal(state.status, "dziala", `klatka ${n}`);
    const [first, second] = state.pair.map(faceBox);
    assert.ok(Math.abs(first.cx - left.cx - 4 * n) < 4, `A została na miejscu A (${first.cx})`);
    assert.ok(Math.abs(second.cx - right.cx + 4 * n) < 4, `B została na miejscu B (${second.cx})`);
  }
});

test("wygładzanie: słabe przy szybkim ruchu, mocniejsze przy drobnym drżeniu", () => {
  const tracker = new PairTracker();
  const a = ellipseFace(left);
  const b = ellipseFace(right);
  for (let n = 0; n < SETTINGS.stableFrames; n += 1) tracker.update([a, b], W, H);
  // drżenie o 2 px: pokazane położenie przesuwa się mniej niż o 2 px
  let state = tracker.update([ellipseFace({ ...left, cx: left.cx + 2 }), b], W, H);
  const small = faceBox(state.pair[0]).cx - left.cx;
  assert.ok(small > 0.5 && small < 2, `drżenie: ${small}`);
  // szybki ruch o 60 px (ok. 0,23 rozmiaru twarzy): pokazane położenie idzie za twarzą w całości
  const fast = { ...left, cx: faceBox(state.pair[0]).cx + 60 };
  state = tracker.update([ellipseFace(fast), b], W, H);
  close(faceBox(state.pair[0]).cx, fast.cx, 0.01, "szybki ruch");
});

test("niepewna para → zwykły obraz i „Ustawcie twarze przodem do kamery”", () => {
  const a = ellipseFace(left);
  const b = ellipseFace(right);
  const cases = [
    ["nachodza", [a, ellipseFace({ ...left, cx: left.cx + 150 })]],
    ["rozmiar", [a, ellipseFace({ ...right, size: 100 })]],
    ["brzeg-kadru", [a, ellipseFace({ ...right, cx: 1200 })]],
  ];
  const profile = ellipseFace(right);
  profile[2] = faceBox(profile).maxX - 10; // nos przy prawym brzegu obrysu
  cases.push(["profil", [a, profile]]);
  for (const [problem, pair] of cases) {
    assert.equal(pairProblem(pair[0], pair[1], W, H), problem);
    const tracker = new PairTracker();
    for (let n = 0; n < SETTINGS.stableFrames; n += 1) tracker.update([a, b], W, H);
    // nagła zmiana (przeskok, inny rozmiar) wyłącza od razu; obrót głowy po wygładzeniu najwyżej w 3 klatkach
    let state = tracker.update(pair, W, H);
    for (let n = 1; n < 3 && state.status !== "niepewne"; n += 1) state = tracker.update(pair, W, H);
    if (problem !== "profil") assert.equal(tracker.update([a, b], W, H).status, "czeka", `${problem}: od razu`);
    else assert.equal(state.status, "niepewne", problem);
    state = tracker.update(pair, W, H);
    assert.equal(state.status, "niepewne", problem);
    assert.equal(state.hint, TEXTS.faceForward);
    assert.equal(state.pair, null);
    assert.equal(tracker.active, false);
  }
  assert.equal(pairProblem(a, b, W, H), null);
  assert.ok(turnRatio(a) > 0.9);
});

test("przeskok pary (inne dwie osoby w innym miejscu) liczy dobre klatki od nowa", () => {
  const tracker = new PairTracker();
  for (let n = 0; n < SETTINGS.stableFrames; n += 1) tracker.update([ellipseFace(left), ellipseFace(right)], W, H);
  assert.equal(tracker.active, true);
  const state = tracker.update(
    [ellipseFace({ cx: 250, cy: 200, size: 200 }), ellipseFace({ cx: 1000, cy: 560, size: 200 })],
    W,
    H,
  );
  assert.equal(state.status, "czeka");
});

test("dwie twarze z siatki kanonicznej i z obrotem: zamiana działa i jest pewna", needsMesh, () => {
  const tracker = new PairTracker();
  const a = canonicalFace({ cx: 330, cy: 380, size: 320, angle: -8 });
  const b = canonicalFace({ cx: 930, cy: 350, size: 280, angle: 10 });
  let state;
  for (let n = 0; n < SETTINGS.stableFrames; n += 1) state = tracker.update([b, a], W, H);
  assert.equal(state.status, "dziala");
  const swap = buildSwap(MESH, state.pair, W, H, createSwapBuffers());
  assert.ok(swap.ok);
  assert.ok(swap.rejectedShare < 0.01, `odrzucone: ${swap.rejectedShare}`);
});

// ---------- barwa ----------

test("barwa skóry: mediana próbek z policzków, odporna na jeden znacznik", needsMesh, () => {
  const face = canonicalFace({ cx: 640, cy: 360, size: 400 });
  const pixels = new Uint8ClampedArray(W * H * 4);
  for (let p = 0; p < W * H; p += 1) pixels.set([200, 150, 120, 255], 4 * p);
  // czerwony znacznik na jednym punkcie pomiarowym
  const [mx, my] = [face[2 * CHEEK_SAMPLES[0]], face[2 * CHEEK_SAMPLES[0] + 1]];
  for (let y = Math.round(my) - 6; y <= Math.round(my) + 6; y += 1) {
    for (let x = Math.round(mx) - 6; x <= Math.round(mx) + 6; x += 1) pixels.set([255, 0, 0, 255], 4 * (y * W + x));
  }
  assert.deepEqual(patchMean(pixels, W, H, mx, my, 4), [255, 0, 0]);
  assert.deepEqual(skinColor(pixels, W, H, face, 1), [200, 150, 120]);
  assert.equal(patchMean(pixels, W, H, -50, -50, 5), null);
});

test("dopasowanie barwy: jasność w granicach, barwa delikatnie, wygładzanie w czasie", () => {
  const same = colorGain([180, 140, 120], [180, 140, 120]);
  same.forEach((gain) => close(gain, 1, 1e-9, "ta sama barwa"));
  // cel ciemniejszy o 30% → obraz źródła przyciemniony o 30%; dwa razy ciemniejszy → najwyżej do granicy 0,6
  colorGain([180, 140, 120], [126, 98, 84]).forEach((gain) => close(gain, 0.7, 0.01, "ciemniej"));
  colorGain([180, 140, 120], [90, 70, 60]).forEach((gain) => close(gain, SETTINGS.lumaGain[0], 0.01, "granica"));
  // cel cztery razy jaśniejszy → najwyżej granica lumaGain
  colorGain([40, 30, 25], [160, 120, 100]).forEach((gain) => assert.ok(gain <= SETTINGS.lumaGain[1] * SETTINGS.chromaGain[1] + 1e-9));
  // inna barwa przy tej samej jasności → korekta kanałów najwyżej o 10%
  const tint = colorGain([150, 150, 150], [200, 140, 110]);
  const lumaRatio = (0.299 * 200 + 0.587 * 140 + 0.114 * 110) / 150;
  tint.forEach((gain) => assert.ok(gain / lumaRatio >= 0.9 - 1e-9 && gain / lumaRatio <= 1.1 + 1e-9, `kanał: ${gain}`));
  assert.ok(tint[0] > 1 && tint[2] < 1);
  // zbyt ciemno, żeby mierzyć → bez zmian
  assert.deepEqual(colorGain([2, 2, 2], [100, 100, 100]), [1, 1, 1]);
  assert.deepEqual(colorGain(null, [100, 100, 100]), [1, 1, 1]);
  // wygładzanie
  assert.deepEqual(smoothGain(null, [0.5, 0.5, 0.5]), [0.5, 0.5, 0.5]);
  smoothGain([1, 1, 1], [0.5, 0.5, 0.5]).forEach((gain) => close(gain, 1 - 0.5 * SETTINGS.colorSmoothing, 1e-9, "krok"));
});
