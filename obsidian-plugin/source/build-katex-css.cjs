// A complete KaTeX layout requires the upstream rules AND its font metrics.
// Obsidian injects plugin styles as inline CSS, so relative font URLs do not
// resolve beside the plugin file. Embed only WOFF2 (supported by iOS Safari)
// directly, avoiding CDN and cross-vault resource resolution.
const fs = require("node:fs");
const path = require("node:path");
const dir = path.dirname(require.resolve("katex/dist/katex.min.css"));
const stylesheet = path.join(__dirname, "dist/styles.css");
const source = fs.readFileSync(path.join(dir, "katex.min.css"), "utf8");
const face = /src:url\(fonts\/(KaTeX_[^)]+)\.woff2\) format\("woff2"\),url\(fonts\/\1\.woff\) format\("woff"\),url\(fonts\/\1\.ttf\) format\("truetype"\)/g;
let bundled = 0;
const css = source.replace(face, (_match, font) => {
  const buffer = fs.readFileSync(path.join(dir, "fonts", font + ".woff2"));
  bundled++;
  return `src:url(data:font/woff2;base64,${buffer.toString("base64")}) format("woff2")`;
});
if (bundled !== 20 || css.includes("url(fonts/")) {
  throw new Error(`KaTeX CSS font mismatch: ${bundled} embedded; refusing broken style`);
}
fs.appendFileSync(stylesheet, "\n/* Official KaTeX CSS with self-contained WOFF2 fonts */\n" + css + "\n");
// Preserve the original calculator UI's accessibility and responsive theme
// when rebuilding the math parser. The theme is part of the source of truth.
const classicTheme = fs.readFileSync(path.join(__dirname, "classic-ui.css"), "utf8");
if (!classicTheme.includes(".dcalc-shell") || !classicTheme.includes(".dcalc-result-value")) {
  throw new Error("Classic calculator theme missing; refusing incomplete build");
}
fs.appendFileSync(stylesheet, "\n" + classicTheme);
console.log("Bundled complete KaTeX CSS and", bundled, "fonts and classic UI theme into", stylesheet);
