// Asks an agent for a move, in a worker so that the screen stays smooth.

let worker = null;
let local = null;
let count = 0;
const waiting = new Map();

function startWorker() {
  worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    const { resolve, reject } = waiting.get(data.id);
    waiting.delete(data.id);
    data.error ? reject(new Error(data.error)) : resolve(data.answer);
  };
  worker.onerror = () => {
    // Workers can be forbidden where the page is embedded: think on the page instead.
    local = import("./brain.js");
    for (const { question, resolve, reject } of waiting.values()) askHere(question).then(resolve, reject);
    waiting.clear();
  };
}

const askHere = async (question) => (await local).think(question);

export function ask(question) {
  if (local) return askHere(question);
  if (!worker) {
    try {
      startWorker();
    } catch {
      local = import("./brain.js");
      return askHere(question);
    }
  }
  return new Promise((resolve, reject) => {
    waiting.set(++count, { question, resolve, reject });
    worker.postMessage({ id: count, question });
  });
}
