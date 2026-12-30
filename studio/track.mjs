// Explicit, offline-by-default inventory. npm run sync:labs fetches only new public IDs.
import { readFileSync, writeFileSync } from "node:fs";
const path = (file) => new URL(file, import.meta.url);
const md = readFileSync(path("../docs/local-models.md"), "utf8");
const dates = Object.fromEntries(
  JSON.parse(readFileSync(path("watchlist.json"), "utf8")).map((i) => [
    i.id,
    i.created,
  ]),
);
const items = md.split("\n").flatMap((line) => {
  const id = line.match(
    /^\| .*?\(https:\/\/huggingface.co\/([\w.-]+\/[\w.-]+)\)/,
  )?.[1];
  if (!id) return [];
  const [, , size, category, license] = line.split("|").map((s) => s.trim());
  if (!(Number(size) > 0)) throw Error("Check watchlist entry " + id);
  return [{ id, size: Number(size), category, license }];
});
if (!items.length) throw Error("No local model entries found");
items.push({
  id: "Qwen/Qwen4-35B-A3B",
  size: 56.823,
  category: "Reference checkpoint",
});
if (!items.length || new Set(items.map((i) => i.id)).size !== items.length)
  throw Error("Invalid watchlist");
for (const item of items) {
  if (!dates[item.id] && process.argv.includes("--sync")) {
    const response = await fetch(
      "https://huggingface.co/api/models/" + item.id + "?expand=createdAt",
    );
    if (!response.ok) throw Error("Hub metadata unavailable for " + item.id);
    dates[item.id] = new Date((await response.json()).createdAt)
      .toISOString()
      .slice(0, 10);
  }
  item.created = dates[item.id] || null;
}
const file = path("watchlist.json");
const content = JSON.stringify(items, null, 2) + "\n";
writeFileSync(file, content);
console.log(items.length + " public checkpoint records");
