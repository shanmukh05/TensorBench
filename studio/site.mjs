import { build } from "vite";
import { copyFileSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
const path = (name) => fileURLToPath(new URL(name, import.meta.url));
const { gallery } = JSON.parse(
  readFileSync(path("public/pilot/index.json"), "utf8"),
);
const models = JSON.parse(readFileSync(path("public.json"), "utf8"));
if (
  !models.length ||
  models.some((m) => m.data.some((t) => !gallery[m.slug + "-" + t.id]))
) {
  throw Error(
    "The hosted gallery requires the complete public Frontier v2 archive.",
  );
}
await build({ root: path("."), base: "/tensorbench/" });
copyFileSync(path("../docs/testsuite_catalog.html"), path("dist/catalog.html"));
copyFileSync(path("vercel.json"), path("dist/vercel.json"));
