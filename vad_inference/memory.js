export const MEMORY_DEFINITIONS = {
  ua_specific_memory: "Chromium only. Page-level estimate from performance.measureUserAgentSpecificMemory, including same-origin workers and WASM. Requires cross-origin isolation.",
  manual_process_memory: "Entered by the user from Firefox or Zen about:processes or about:memory. Memory of the content process hosting this tab (JS heap, WASM, DOM and everything else in it). It is process memory, not model memory, and is not equivalent to ua_specific_memory.",
  js_heap_main: "performance.memory.usedJSHeapSize on the main thread. JS heap only; excludes WASM memory.",
  js_heap_worker: "performance.memory.usedJSHeapSize inside the worker. JS heap only; excludes WASM memory and model tensors.",
};

export const MANUAL_SOURCES = {
  processes: "about:processes, Memory column of the content process row for this tab",
  memory: "about:memory, Web Content process Explicit Allocations total for this tab",
};

export class MemoryProbe {
  constructor() {
    this.apiPresent = !!performance.measureUserAgentSpecificMemory;
    this.manualMode = !this.apiPresent;
  }

  unsupported(metric, method, reason) {
    return { metric, status: "unsupported", bytes: null, method, reason };
  }

  async process() {
    const metric = "ua_specific_memory";
    const method = "performance.measureUserAgentSpecificMemory (Chromium page-level memory incl. same-origin workers and WASM)";
    if (!this.apiPresent) return this.unsupported(metric, method, "API not implemented in this browser; use manual_process_memory");
    if (!crossOriginIsolated) return this.unsupported(metric, method, "page is not cross-origin isolated; start server.py without --no-isolation");
    try {
      const r = await Promise.race([
        performance.measureUserAgentSpecificMemory(),
        new Promise((_, reject) => setTimeout(() => reject(new Error("timed out after 60 s")), 60000)),
      ]);
      return { metric, status: "measured", bytes: r.bytes, method };
    } catch (e) {
      return { metric, status: "failed", bytes: null, method, reason: `${e.name}: ${e.message}` };
    }
  }

  mainHeap() {
    const metric = "js_heap_main";
    const method = "performance.memory.usedJSHeapSize (main thread JS heap only)";
    if (!performance.memory) return this.unsupported(metric, method, "performance.memory not implemented in this browser");
    return { metric, status: "measured", bytes: performance.memory.usedJSHeapSize, method };
  }

  blankManual() {
    const metric = "manual_process_memory";
    if (this.manualMode) return { metric, status: "not_provided", valueMB: null, method: null, reason: "no reading entered yet" };
    return { metric, status: "not_applicable", valueMB: null, method: null, reason: "measureUserAgentSpecificMemory is available in this browser" };
  }
}
