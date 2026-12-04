/**
 * Tryb „Zamiana twarzy”: dwie osoby przed kamerą widzą się z zamienionymi twarzami, na żywo.
 * Moduł trybu dla aplikacja.js (opis wspólnego interfejsu jest tam); liczenie bez przeglądarki
 * (siatka, maska, para twarzy, odrzucanie trójkątów, barwa) jest w zamiana.js — tam też opis metody.
 *
 * POCHODZENIE
 *   Wczytanie modelu i wykrywanie na klatce wideo jak w oficjalnym przykładzie MediaPipe Face Landmarker
 *   dla web (https://github.com/google-ai-edge/mediapipe-samples-web, commit
 *   776b1878bd972de5ec85f96a4588cba840f5a1cc, src/workers/face_landmarker.worker.ts i base-worker.ts;
 *   Copyright 2026 The MediaPipe Authors, Apache-2.0 — tekst: LICENSE-mediapipe.txt): FaceLandmarker
 *   z @mediapipe/tasks-vision 1.2.3 (ta sama biblioteka co w trybie Palce), tryb VIDEO, progi 0,5,
 *   próba GPU z przejściem na CPU. Model face_landmarker.task (float16/1, Apache-2.0) i siatka
 *   canonical_face_model.obj są pobierane przez uruchom-przegladarka.sh (przypięte adresy, SHA-256).
 *   Rysowanie w WebGL 2 jest napisane tu (2026-12-04) według rozeznania R3.
 *
 * CO JEST INACZEJ NIŻ W PRZYKŁADZIE
 *   1. Bez workera i bez budowania (zwykły JS w wątku strony, jak tryb Palce).
 *   2. numFaces = 3: model musi zobaczyć trzecią osobę, żeby efekt mógł się wtedy wyłączyć
 *      (decyzja właściciela „A”: zamiana tylko przy dokładnie dwóch twarzach). Wyniki ruchów
 *      mimicznych i macierze położenia głowy są wyłączone (niepotrzebne).
 *   3. Zamiast rysowania punktów: zamiana twarzy (niżej).
 *
 * JAK RYSUJE
 *   Z kamery brana jest jedna klatka (ImageBitmap). Na niej liczy model i z niej powstaje wszystko,
 *   co widać: tło i obie twarze (A w miejscu B i B w miejscu A) rysuje WebGL 2 z tej samej tekstury,
 *   więc tło i twarze się nie rozjeżdżają. Póki efekt nie działa, płótno WebGL jest ukryte i widać
 *   zwykły obraz z kamery. Obraz jest odbijany lustrzanie raz, przez CSS (#obraz), razem z kamerą.
 *
 * PRYWATNOŚĆ
 *   Tylko bieżąca klatka w pamięci karty: bez wczytywania zdjęć i nagrań, bez zapisu, eksportu
 *   i wysyłki obrazu. Po wyjściu z trybu tekstura z klatką jest czyszczona. Telemetria biblioteki
 *   MediaPipe (odml.pa.googleapis.com) jest blokowana przez Content-Security-Policy (index.html).
 */
import {
  PairTracker,
  TEXTS,
  buildSwap,
  colorGain,
  createSwapBuffers,
  parseObj,
  prepareMesh,
  skinColor,
  smoothGain,
  toPixels,
} from "./zamiana.js";

const LIBRARY_URL = "./biblioteka/vision_bundle.mjs";
const WASM_DIR = new URL("./biblioteka/wasm", import.meta.url).href;
const MODEL_URL = "./modele/face_landmarker.task";
const MESH_URL = "./modele/canonical_face_model.obj";
const MAX_FRAME_SIDE = 1280; // większe klatki są przed analizą zmniejszane
const COLOR_SIDE = 320; // kolory skóry czytane z kopii klatki o takiej szerokości

const BACKGROUND_VERTEX = `#version 300 es
out vec2 vTexCoord;
void main() {
  // jeden trójkąt zakrywający cały ekran; v = 0 to górny wiersz klatki
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vTexCoord = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
const BACKGROUND_FRAGMENT = `#version 300 es
precision mediump float;
uniform sampler2D uFrame;
in vec2 vTexCoord;
out vec4 outColor;
void main() {
  outColor = vec4(texture(uFrame, vTexCoord).rgb, 1.0);
}`;
const FACE_VERTEX = `#version 300 es
layout(location = 0) in vec2 aPosition;
layout(location = 1) in vec2 aTexCoord;
layout(location = 2) in float aAlpha;
out vec2 vTexCoord;
out float vAlpha;
void main() {
  vTexCoord = aTexCoord;
  vAlpha = aAlpha;
  gl_Position = vec4(aPosition, 0.0, 1.0);
}`;
const FACE_FRAGMENT = `#version 300 es
precision mediump float;
uniform sampler2D uFrame;
uniform vec3 uGain;
in vec2 vTexCoord;
in float vAlpha;
out vec4 outColor;
void main() {
  outColor = vec4(clamp(texture(uFrame, vTexCoord).rgb * uGain, 0.0, 1.0), vAlpha);
}`;

function modeError(title, text, state) {
  return Object.assign(new Error(title), { userMessage: { title, text }, state });
}

/** WebGL 2: tło z klatki i dwie siatki twarzy z tej samej tekstury. */
function createRenderer(canvas) {
  const gl = canvas.getContext("webgl2", {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    premultipliedAlpha: false,
    preserveDrawingBuffer: false,
    powerPreference: "high-performance",
  });
  if (!gl) {
    throw modeError(
      "Ta przeglądarka nie daje dostępu do WebGL 2",
      [
        "Tryb Zamiana twarzy rysuje twarze kartą graficzną (WebGL 2). Obraz z kamery i pozostałe tryby działają dalej.",
        "Włącz w ustawieniach przeglądarki akcelerację sprzętową (w Brave: Ustawienia, System) i uruchom ją " +
          "ponownie. Stan WebGL 2 pokazuje strona brave://gpu (w Chromium chrome://gpu).",
      ],
      "blad-webgl",
    );
  }

  const compile = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  };
  const link = (vertex, fragment) => {
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  };
  const background = link(BACKGROUND_VERTEX, BACKGROUND_FRAGMENT);
  const face = link(FACE_VERTEX, FACE_FRAGMENT);
  const gainLocation = gl.getUniformLocation(face, "uGain");

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  let textureWidth = 0;
  let textureHeight = 0;
  const empty = () => {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    textureWidth = 1;
    textureHeight = 1;
  };
  empty();

  // dwa kierunki (A→B, B→A): bufory tworzone raz, w każdej klatce tylko podmieniana treść
  const meshes = [0, 1].map(() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vertexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, 468 * 5 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 20, 16);
    const indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, 898 * 3 * 2, gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, vertexBuffer };
  });

  return {
    /** Klatka jako tło i (opcjonalnie) dwie zamienione twarze. */
    draw(frame, width, height, directions) {
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, width, height);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      if (textureWidth !== width || textureHeight !== height) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame);
        textureWidth = width;
        textureHeight = height;
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, frame);
      }
      gl.disable(gl.BLEND);
      gl.useProgram(background);
      gl.bindVertexArray(null);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!directions) return;
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(face);
      directions.forEach((direction, n) => {
        if (direction.count === 0) return;
        gl.bindVertexArray(meshes[n].vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, meshes[n].vertexBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, direction.vertices);
        gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, direction.indices, 0, direction.count);
        gl.uniform3fv(gainLocation, direction.gain);
        gl.drawElements(gl.TRIANGLES, direction.count, gl.UNSIGNED_SHORT, 0);
      });
      gl.bindVertexArray(null);
    },

    /** Po wyjściu z trybu w teksturze i na płótnie nie zostaje żadna klatka z kamery. */
    clear() {
      empty();
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    },

    get lost() {
      return gl.isContextLost();
    },
  };
}

export function createMode({ video, overlay, readout }) {
  let landmarker;
  let mesh;
  let renderer;
  let running = false;
  let lastTimestampMs = 0;
  let analyses = 0;
  let gains = [null, null];
  const tracker = new PairTracker();
  const buffers = createSwapBuffers();

  // płótno WebGL między obrazem z kamery a płótnem rysunków, w tym samym odbiciu lustrzanym
  const canvas = document.createElement("canvas");
  canvas.id = "obraz-zamiany";
  canvas.hidden = true;
  overlay.before(canvas);
  // kopia klatki do odczytu barwy skóry (mała, czytana tylko przy działającej zamianie)
  const colorCanvas = document.createElement("canvas");
  const colorCtx = colorCanvas.getContext("2d", { willReadFrequently: true });

  const element = document.createElement("div");
  element.id = "zamiana";
  element.className = "tablica";
  element.hidden = true;
  const tile = document.createElement("span");
  tile.className = "kafel";
  const text = document.createElement("span");
  text.className = "opis";
  const title = document.createElement("span");
  title.className = "nazwa";
  title.textContent = TEXTS.title;
  const hint = document.createElement("span");
  hint.className = "podpowiedz";
  text.append(title, hint);
  element.append(tile, text);
  readout.append(element);

  function showState({ faces, status, hint: hintText, masks }) {
    const count = String(faces);
    if (tile.textContent !== count) tile.textContent = count;
    if (hint.textContent !== hintText) hint.textContent = hintText;
    element.dataset.twarze = count;
    element.dataset.stanZamiany = status;
    element.dataset.maski = String(masks);
    if (masks > 0) delete element.dataset.pusto;
    else element.dataset.pusto = "";
    const faceWord = faces === 1 ? "twarz" : faces >= 2 && faces <= 4 ? "twarze" : "twarzy";
    element.setAttribute("aria-label", `${TEXTS.title}: ${faces} ${faceWord} w kadrze. ${hintText}`);
  }

  function hideSwap() {
    canvas.hidden = true;
    gains = [null, null];
  }

  async function frameBitmap() {
    const shrink = Math.min(1, MAX_FRAME_SIDE / Math.max(video.videoWidth, video.videoHeight));
    if (shrink === 1) return createImageBitmap(video);
    return createImageBitmap(video, {
      resizeWidth: Math.round(video.videoWidth * shrink),
      resizeHeight: Math.round(video.videoHeight * shrink),
      resizeQuality: "medium",
    });
  }

  function measureGains(frame, pair, width, height) {
    const scale = Math.min(1, COLOR_SIDE / width);
    const w = Math.max(1, Math.round(width * scale));
    const h = Math.max(1, Math.round(height * scale));
    if (colorCanvas.width !== w || colorCanvas.height !== h) {
      colorCanvas.width = w;
      colorCanvas.height = h;
    }
    colorCtx.drawImage(frame, 0, 0, w, h);
    const pixels = colorCtx.getImageData(0, 0, w, h).data;
    const [colorA, colorB] = pair.map((points) => skinColor(pixels, w, h, points, scale));
    // kierunek 0: obraz twarzy A na miejscu B → do barwy B; kierunek 1 odwrotnie
    gains = [smoothGain(gains[0], colorGain(colorA, colorB)), smoothGain(gains[1], colorGain(colorB, colorA))];
  }

  return {
    id: "zamiana",
    minInterval: 0,
    engine: null,

    async load() {
      // WebGL 2 najpierw: bez niego nie ma po co wczytywać modelu (komunikat z przyczyną, kamera działa dalej)
      renderer ??= createRenderer(canvas);
      canvas.addEventListener("webglcontextlost", (event) => event.preventDefault(), { once: true });
      if (!mesh) {
        const response = await fetch(MESH_URL);
        if (!response.ok) throw new Error(`siatka twarzy: HTTP ${response.status}`);
        mesh = prepareMesh(parseObj(await response.text()));
      }
      if (!landmarker) {
        const vision = await import(LIBRARY_URL);
        const fileset = await vision.FilesetResolver.forVisionTasks(WASM_DIR);
        const options = (delegate) => ({
          baseOptions: { modelAssetPath: MODEL_URL, delegate },
          runningMode: "VIDEO",
          numFaces: 3,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
          outputFaceBlendshapes: false,
          outputFacialTransformationMatrixes: false,
        });
        try {
          landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options("GPU"));
          this.engine = "GPU";
        } catch (err) {
          // jak w przykładzie (base-worker.ts): GPU się nie uruchomiło → CPU
          console.warn("GPU niedostępne, liczę na CPU:", err);
          landmarker = await vision.FaceLandmarker.createFromOptions(fileset, options("CPU"));
          this.engine = "CPU";
        }
      }
    },

    start() {
      running = true;
      analyses = 0;
      tracker.reset();
      hideSwap();
      element.dataset.klatki = "0";
      showState({ faces: 0, status: "start", hint: "", masks: 0 });
      element.hidden = false;
    },

    stop() {
      running = false;
      tracker.reset();
      hideSwap();
      renderer?.clear();
      element.hidden = true;
    },

    async analyze(_video, now) {
      if (renderer.lost) throw new Error("WebGL: utracony kontekst karty graficznej");
      const frame = await frameBitmap();
      if (!running) {
        frame.close();
        return null;
      }
      const timestampMs = now > lastTimestampMs ? now : lastTimestampMs + 1;
      lastTimestampMs = timestampMs;
      const { width, height } = frame;
      const result = landmarker.detectForVideo(frame, timestampMs);
      const faces = (result.faceLandmarks ?? []).map((landmarks) => toPixels(landmarks, width, height));
      const state = tracker.update(faces, width, height);
      let swap = null;
      if (state.status === "dziala") {
        swap = buildSwap(mesh, state.pair, width, height, buffers);
        if (!swap.ok) {
          tracker.reset();
          Object.assign(state, { status: "niepewne", hint: TEXTS.faceForward, problem: "trojkaty" });
          swap = null;
        } else {
          measureGains(frame, state.pair, width, height);
          swap.directions.forEach((direction, n) => {
            direction.gain = gains[n];
          });
        }
      }
      return { frame, faces: faces.length, state, swap, width, height };
    },

    show(result) {
      if (!result) return;
      const { frame, faces, state, swap, width, height } = result;
      if (swap) {
        renderer.draw(frame, width, height, swap.directions);
        canvas.hidden = false;
      } else if (!canvas.hidden) {
        hideSwap();
      }
      frame.close();
      analyses += 1;
      element.dataset.klatki = String(analyses);
      showState({ faces, status: state.status, hint: state.hint, masks: swap ? 2 : 0 });
    },
  };
}
