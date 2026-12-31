// Writes the app's file list and a version made from their contents into sw.js.
// Run it after any change: node stamp.mjs
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const at = (path) => new URL(path, import.meta.url);
const inside = (dir, ending) => readdirSync(at(dir)).filter((f) => f.endsWith(ending)).sort().map((f) => `${dir}${f}`);

export function stamped() {
  const files = [
    "index.html", "style.css", "manifest.webmanifest", "fonts/fredoka.woff2", "net/quoridor_net.wasm",
    ...inside("icons/", ".png"), ...inside("js/", ".js"), ...inside("weights/", ".bin"),
  ];
  const hash = createHash("sha256");
  for (const f of files) hash.update(f).update(readFileSync(at(f)));
  return readFileSync(at("sw.js"), "utf8")
    .replace(/^const VERSION = .*$/m, `const VERSION = "table-peak-${hash.digest("hex").slice(0, 12)}";`)
    .replace(/^const FILES = .*$/m, `const FILES = ${JSON.stringify(["./", ...files])};`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) writeFileSync(at("sw.js"), stamped());
