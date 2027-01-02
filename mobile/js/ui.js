// Small helpers shared by the screens.

export const icons = {
  back: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M15 5l-7 7 7 7"/></svg>',
};

export const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Games are kept on the phone only. Storage can be missing: play goes on without it. */
export function save(key, value) {
  try {
    if (value === null) localStorage.removeItem(`table-peak-${key}`);
    else localStorage.setItem(`table-peak-${key}`, JSON.stringify(value));
  } catch { /* nothing to do */ }
}

export function load(key) {
  try {
    return JSON.parse(localStorage.getItem(`table-peak-${key}`));
  } catch {
    return null;
  }
}

export function record(key, result) {
  const tally = load(`tally-${key}`) ?? { won: 0, lost: 0, drawn: 0 };
  tally[result]++;
  save(`tally-${key}`, tally);
}

export const tally = (key, who = "agent") => {
  const t = load(`tally-${key}`);
  return t ? `You ${t.won}, ${who} ${t.lost}${t.drawn ? `, drawn ${t.drawn}` : ""}` : "";
};

export const header = (title, action = "") =>
  `<header><button data-do="home" aria-label="Back to the games">${icons.back}</button><h1>${title}</h1>${action}</header>`;

/** Calls handlers[data-do](element) for taps inside root. Returns a function that stops it. */
export function onTap(root, handlers) {
  const listen = (event) => {
    const el = event.target.closest("[data-do]");
    if (el && !el.disabled) handlers[el.dataset.do]?.(el);
  };
  root.addEventListener("click", listen);
  return () => root.removeEventListener("click", listen);
}

export const FAILED = "The agent could not start. Check your connection the first time, then reopen the game.";
