// Oba klasyfikatory używają tego samego lokalnego silnika WASM.
const LIBRARY_DIR = new URL("./biblioteka/ort/", import.meta.url).href;
export const WASM_OPTIONS = { executionProviders: ["wasm"], logSeverityLevel: 3 };

export async function loadOrt() {
  const ort = await import("./biblioteka/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = LIBRARY_DIR;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = "error";
  return ort;
}
