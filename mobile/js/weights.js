// Reads the files written by export.py: a JSON header, then float16 numbers.

export async function loadBytes(path) {
  const url = new URL(path, import.meta.url);
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`${path}: ${reply.status}`);
  return reply.arrayBuffer();
}

export function parseWeights(buffer) {
  const length = new Uint32Array(buffer, 0, 1)[0];
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const half = new Uint16Array(buffer, 4 + length);
  const values = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) values[i] = fromHalf(half[i]);
  return { header, values };
}

function fromHalf(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 31;
  const fraction = h & 1023;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}
