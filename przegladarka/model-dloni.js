// Opcje Hand Landmarker z przykładu MediaPipe (pochodzenie w nagłówku tryb-palce.js).
const WASM_DIR = new URL("./biblioteka/wasm", import.meta.url).href;
const MODEL_URL = "./modele/hand_landmarker.task";

export async function loadHandLandmarker() {
  const vision = await import("./biblioteka/vision_bundle.mjs");
  const fileset = await vision.FilesetResolver.forVisionTasks(WASM_DIR);
  const create = (delegate) => vision.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    runningMode: "VIDEO",
  });
  let engine = "GPU";
  let detector;
  try {
    detector = await create(engine);
  } catch (err) {
    console.warn("GPU niedostępne, liczę na CPU:", err);
    engine = "CPU";
    detector = await create(engine);
  }
  return { detector, engine, vision };
}
