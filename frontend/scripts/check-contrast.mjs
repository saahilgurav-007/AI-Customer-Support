import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const tokensPath = path.resolve(__dirname, "../src/styles/tokens.css");
const css = fs.readFileSync(tokensPath, "utf8");

function parseVars(block) {
  const vars = {};
  const re = /--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})/g;
  let m;
  while ((m = re.exec(block)) !== null) {
    vars[m[1]] = m[2];
  }
  return vars;
}

const [lightBlock, darkBlock = ""] = css.split("@media (prefers-color-scheme: dark)");
const light = parseVars(lightBlock);
const dark = parseVars(darkBlock);

function srgbToLinear(c) {
  const v = c / 255;
  return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function luminance(hex) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return 0.2126 * srgbToLinear(r) + 0.7152 * srgbToLinear(g) + 0.0722 * srgbToLinear(b);
}

function contrast(hex1, hex2) {
  const l1 = luminance(hex1);
  const l2 = luminance(hex2);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

const pairs = [
  ["text", "background"],
  ["text", "surface"],
  ["text", "surface-subtle"],
  ["text-muted", "background"],
  ["text-muted", "surface"],
  ["on-primary", "primary"],
  ["error-text", "error-bg"],
];

let failed = false;
for (const [modeName, palette] of [
  ["light", light],
  ["dark", dark],
]) {
  console.log(`\n=== ${modeName.toUpperCase()} MODE CONTRAST ===`);
  for (const [fg, bg] of pairs) {
    const ratio = contrast(palette[fg], palette[bg]);
    const ok = ratio >= 4.5;
    if (!ok) failed = true;
    console.log(
      `${ok ? "PASS" : "FAIL"} ${fg} (${palette[fg]}) on ${bg} (${palette[bg]}): ${ratio.toFixed(2)}:1`
    );
  }
}

if (failed) {
  console.error("\nOne or more pairs failed 4.5:1 WCAG AA contrast!");
  process.exit(1);
}
console.log("\nAll text contrast pairs pass >= 4.5:1.");
