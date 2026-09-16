import * as ort from "onnxruntime-web/webgpu";
import wasm from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url";
import mjs from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs?url";
ort.env.logLevel="error";
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths={wasm,mjs};
export {ort};
