// TicTacToe against perfect play.
import { header, onTap, record, tally, wait } from "./ui.js";

const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
const line = (b) => LINES.find(([x, y, z]) => b[x] && b[x] === b[y] && b[x] === b[z]);
const empty = (b) => b.flatMap((v, i) => (v ? [] : [i]));

/** 1 if `player`, about to move, wins with best play; 0 for a draw; -1 for a loss. */
function value(b, player) {
  if (line(b)) return -1;
  const free = empty(b);
  if (!free.length) return 0;
  return Math.max(...free.map((i) => outcome(b, i, player)));
}

const outcome = (b, i, player) => -value(b.with(i, player), 3 - player);

/** Every move that keeps the best result. */
export function bestMoves(b, player) {
  const scored = empty(b).map((i) => [i, outcome(b, i, player)]);
  const best = Math.max(...scored.map(([, v]) => v));
  return scored.filter(([, v]) => v === best).map(([i]) => i);
}

const MARKS = {
  1: '<svg viewBox="0 0 100 100" stroke="var(--ink)" aria-hidden="true"><path d="M15 15 85 85M85 15 15 85"/></svg>',
  2: '<svg viewBox="0 0 100 100" stroke="var(--clay)" aria-hidden="true"><circle cx="50" cy="50" r="37"/></svg>',
};

export function mount(root, home) {
  let board = Array(9).fill(0);
  let iStart = true;
  let mine = true;
  let alive = true;
  const over = () => line(board) || !empty(board).length;

  function draw() {
    if (!alive) return;
    const won = line(board);
    const text = won ? (board[won[0]] === 1 ? "You win!" : "The agent wins.") : over() ? "A draw. That is the best anyone can do." : mine ? "Your turn." : "The agent is thinking.";
    root.innerHTML = `<div class="game">${header("TicTacToe")}<div class="space"></div><div class="ttt">${board
      .map((v, i) => `<button data-do="play" data-i="${i}" class="${won?.includes(i) ? "win" : ""}" aria-label="square ${i + 1}${v ? (v === 1 ? ", you" : ", agent") : ""}" ${v || !mine || over() ? "disabled" : ""}>${MARKS[v] ?? ""}</button>`)
      .join("")}</div><p class="say" aria-live="polite">${text}</p><div class="actions">${over() ? '<button class="btn main" data-do="again">Play again</button>' : ""}</div>
      <div class="space"></div><p class="bar"><span>${tally("tictactoe")}</span></p></div>`;
  }

  function put(i, player) {
    board = board.with(i, player);
    mine = player === 2;
    const won = line(board);
    if (over()) record("tictactoe", !won ? "drawn" : board[won[0]] === 1 ? "won" : "lost");
    draw();
  }

  async function agentTurn() {
    await wait(500);
    const moves = bestMoves(board, 2);
    if (alive) put(moves[Math.floor(Math.random() * moves.length)], 2);
  }

  const stop = onTap(root, {
    home,
    play: (el) => {
      put(Number(el.dataset.i), 1);
      if (!over()) agentTurn();
    },
    again: () => {
      board = Array(9).fill(0);
      iStart = !iStart;
      mine = iStart;
      draw();
      if (!mine) agentTurn();
    },
  });
  draw();
  return () => {
    alive = false;
    stop();
  };
}
