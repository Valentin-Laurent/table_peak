// Loads each agent the first time it is needed, and answers questions from agents.js.
import { QuoridorNet, search } from "./quoridor-agent.js";
import { SkyjoAgent } from "./skyjo-agent.js";
import { loadBytes, parseWeights } from "./weights.js";

const loaded = new Map();

function once(name, load) {
  if (!loaded.has(name)) {
    loaded.set(name, load().catch((error) => {
      loaded.delete(name); // so that the next question tries again
      throw error;
    }));
  }
  return loaded.get(name);
}

const weights = async (name) => parseWeights(await loadBytes(`../weights/${name}.bin`));

const skyjo = (players) => {
  const name = players === 2 ? "skyjo" : "skyjo-many";
  return once(name, async () => new SkyjoAgent(await weights(name)));
};

const quoridor = (size) =>
  once(`quoridor${size}`, async () => {
    const [code, data] = await Promise.all([loadBytes("../net/quoridor_net.wasm"), weights(`quoridor${size}`)]);
    return new QuoridorNet((await WebAssembly.instantiate(code)).instance, data);
  });

export async function think({ game, state, sims, vary }) {
  if (game === "skyjo") return (await skyjo(state.val.length)).think(state);
  return search(await quoridor(state.n), state, sims, { vary });
}
