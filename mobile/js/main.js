// The home screen, and moving between screens. The phone's back button returns home.
import * as quoridor from "./quoridor-ui.js";
import * as skyjo from "./skyjo-ui.js";
import * as tictactoe from "./tictactoe.js";
import { load } from "./ui.js";

const root = document.getElementById("app");
const screens = { skyjo, quoridor, tictactoe };

const landscape = `<svg viewBox="0 0 400 800" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
  <circle cx="292" cy="262" r="46" fill="#fff1d6"/>
  <path d="M-20 420 40 330 130 330 168 420z" fill="#efa56a"/><path d="M250 420 296 352 420 352 420 420z" fill="#efa56a"/>
  <path d="M60 520 118 292 286 292 350 520z" fill="#c8553d"/><path d="M118 292h168l8 26H111z" fill="#e58a5a"/>
  <path d="M176 318 160 520h44l-6-202zM240 318l22 202h40l-46-202z" fill="#a9402e"/>
  <path d="M-10 470Q90 425 200 462T410 440V800H-10z" fill="#1b5661"/>
  <path d="M-10 520Q120 470 230 510T410 495V800H-10z" fill="#0f3d45"/></svg>`;

const pictures = {
  skyjo: `<svg viewBox="0 0 64 64" aria-hidden="true"><g font-family="Fredoka" font-weight="700" font-size="21" text-anchor="middle">
    <g transform="rotate(-14 32 60)"><rect x="8" y="10" width="30" height="42" rx="5" fill="#4051b5"/><text x="23" y="38" fill="#fff">−2</text></g>
    <g transform="rotate(12 32 60)"><rect x="27" y="10" width="30" height="42" rx="5" fill="#ffd34e"/><text x="42" y="38" fill="#4a3300">7</text></g></g></svg>`,
  quoridor: `<svg viewBox="0 0 64 64" aria-hidden="true">${[0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => `<rect x="${4 + c * 20}" y="${4 + r * 20}" width="16" height="16" rx="3" fill="#3b8794"/>`)).join("")}
    <rect x="4" y="20" width="36" height="4" rx="2" fill="#fff1d6"/><rect x="40" y="24" width="4" height="36" rx="2" fill="#ff7f50"/>
    <circle cx="32" cy="52" r="6" fill="#fff1d6"/><circle cx="32" cy="12" r="6" fill="#ff7f50"/></svg>`,
  tictactoe: `<svg viewBox="0 0 64 64" fill="none" stroke-width="6" stroke-linecap="round" aria-hidden="true"><path d="M23 6v52M41 6v52M6 23h52M6 41h52" stroke="#3b8794" stroke-width="4"/>
    <path d="M8 8l8 8M16 8l-8 8M28 28l8 8M36 28l-8 8" stroke="#fff1d6" stroke-width="5"/><circle cx="51" cy="51" r="5.5" stroke="#ff7f50" stroke-width="5"/></svg>`,
};

function drawHome() {
  const going = (key, text) => (load(key) ? "Continue your game" : text);
  const item = (id, name, about) => `<button data-go="${id}">${pictures[id]}<span><b>${name}</b><span>${about}</span></span></button>`;
  root.innerHTML = `<div class="home">${landscape}<h1>Table Peak</h1><nav>
    ${item("skyjo", "Skyjo", going("skyjo", "To 100 points, against one to seven agents"))}
    ${item("quoridor", "Quoridor", going("quoridor", "Three boards, three levels"))}
    ${item("tictactoe", "TicTacToe", "The agent never loses")}</nav></div>`;
}

let leave = null;

function show() {
  leave?.();
  const screen = screens[location.hash.slice(1)];
  leave = screen ? screen.mount(root, goHome) : (drawHome(), null);
}

let cameFromHome = false;

function goHome() {
  if (cameFromHome) history.back(); // so that back on the home screen leaves the app
  else location.hash = "";
}

root.addEventListener("click", (event) => {
  const game = event.target.closest("[data-go]")?.dataset.go;
  if (!game) return;
  cameFromHome = true;
  location.hash = game;
});
addEventListener("hashchange", show);
show();

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {}); // refused when embedded
