// Only stage the explicitly public archived pilot. Never copy run directories.
import {
  readFileSync,
  writeFileSync,
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  rmSync,
} from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
const dir = fileURLToPath(new URL(".", import.meta.url));
const json = (file) => JSON.parse(readFileSync(file, "utf8"));
const out = join(dir, "public", "pilot"),
  root = join(dir, "..", "runs", "frontier_v2");
function check(path) {
  if (existsSync(path) && lstatSync(path).isSymbolicLink())
    throw Error("Unexpected symbolic link in pilot path");
}
for (const p of [
  join(dir, "public"),
  out,
  join(root, ".."),
  root,
  join(root, "manifest.json"),
])
  check(p);
if (existsSync(out) && !existsSync(join(out, ".generated")))
  throw Error("Refusing to replace an unmanaged pilot folder");
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
writeFileSync(join(out, ".generated"), "TensorBench public gallery");
const manifest = existsSync(join(root, "manifest.json"))
  ? json(join(root, "manifest.json"))
  : null;
const gallery = {},
  prompts = {};
if (
  manifest?.run_id === "frontier_v2" &&
  (manifest.split ?? "public") === "public"
) {
  for (const { slug, data } of json(join(dir, "public.json"))) {
    for (const { id } of data) {
      if (
        ![id, slug].every((s) => /^[\w][\w.-]+$/.test(s)) ||
        !manifest.models.includes(slug) ||
        !manifest.task_ids.includes(id)
      )
        continue;
      const task = join(root, slug, id),
        file = join(task, "result.json"),
        pic = join(task, "screenshot_desktop.png");
      for (const p of [join(root, slug), task, file, pic]) check(p);
      if (!existsSync(file)) continue;
      const r = json(file);
      if (
        (r.split ?? "public") !== "public" ||
        r.model_name !== slug ||
        r.task_id !== id
      )
        continue;
      const key = slug + "-" + id;
      if (typeof r.prompt_used === "string") {
        if (prompts[id] && prompts[id] !== r.prompt_used)
          throw Error("Inconsistent public prompt for " + id);
        prompts[id] = r.prompt_used;
      }
      const calls = (r.turns || []).flatMap((t) => t.tool_calls || []);
      const text =
        r.extracted_artifact ||
        r.raw_content ||
        (calls.length
          ? "Recorded tool calls\n" + JSON.stringify(calls, null, 2)
          : "");
      const hasImage = existsSync(pic) && r.browser_render?.rendered === true;
      if (hasImage) copyFileSync(pic, join(out, key + ".png"));
      if (text) writeFileSync(join(out, key + ".txt"), text);
      gallery[key] = { image: hasImage, text: Boolean(text) };
    }
  }
}
writeFileSync(join(out, "index.json"), JSON.stringify({ gallery, prompts }));
console.log("Public pilot outputs available:", Object.keys(gallery).length);
