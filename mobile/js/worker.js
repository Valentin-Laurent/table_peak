import { think } from "./brain.js";

self.onmessage = async ({ data: { id, question } }) => {
  try {
    self.postMessage({ id, answer: await think(question) });
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
};
