// Runs docs/assets/models.js in Node on trips read from stdin (used by parity_test.py).
import { readFileSync } from "node:fs";
import { CityModel } from "../docs/assets/models.js";

const dir = process.argv[2];
const ab = p => { const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const model = new CityModel(JSON.parse(readFileSync(`${dir}/meta.json`)), JSON.parse(readFileSync(`${dir}/venues.json`)),
  ab(`${dir}/crowd.bin`), ab(`${dir}/lstm.bin`));
const trips = JSON.parse(readFileSync(0, "utf8"));
const out = trips.map(({ trip, target }) => ({
  lstm: model.predict("lstm", trip, target, 10),
  bayes: model.predict("bayes", trip, target, 10),
  markov: model.predict("markov", trip, target, 10),
  ensemble: model.predict("ensemble", trip, target, 10),
}));
process.stdout.write(JSON.stringify(out));
