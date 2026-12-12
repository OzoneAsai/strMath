"use strict";
const fs = require("node:fs");
const crypto = require("node:crypto");
const file = process.argv[2];
if (!file) throw new Error("usage: node apply-right-sidebar.cjs <main.js>");
const oldSha = "32e927114474d36bbb49e58db84b0767af2a02e18e3d5ad8eb57d1075ba400e2";
const newSha = "1c8cef49b10b82b4a544c88d6e50ca341d2176aa79ad3c65a71005f8411a730d";
const sha = text => crypto.createHash("sha256").update(text).digest("hex");
let source = fs.readFileSync(file, "utf8");
if (sha(source) !== oldSha) throw new Error("Refusing to patch an unknown calculator binary");
const oldImport = 'var { Plugin, ItemView, Platform } = require("obsidian");';
const newImport = 'var { Plugin, ItemView, Notice } = require("obsidian");';
const oldOpen = `  async openCalculator() {
    const existing = this.app.workspace.getLeavesOfType(VIEW_TYPE);
    const phone = Platform.isPhone || document.body.classList.contains("is-phone");
    const leaf = existing[0] || (phone ? this.app.workspace.getLeaf("tab") : this.app.workspace.getRightLeaf(false) || this.app.workspace.getLeaf(true));
    await leaf.setViewState({ type: VIEW_TYPE, active: true });
    this.app.workspace.revealLeaf(leaf);
  }`;
const newOpen = `  async openCalculator() {
    const workspace = this.app.workspace;
    const existing = workspace.getLeavesOfType(VIEW_TYPE);
    const sidebarLeaf = existing.find((leaf2) => leaf2.getRoot?.() === workspace.rightSplit);
    if (sidebarLeaf) {
      await workspace.revealLeaf(sidebarLeaf);
      return;
    }
    const leaf = workspace.getRightLeaf(false) || workspace.getRightLeaf(true);
    if (!leaf) {
      new Notice("記述式計算機の右サイドペインを開けませんでした");
      return;
    }
    await leaf.setViewState({ type: VIEW_TYPE, active: true });
    for (const oldLeaf of existing) {
      if (oldLeaf !== leaf) oldLeaf.detach();
    }
    await workspace.revealLeaf(leaf);
  }`;
for (const [a,b] of [[oldImport,newImport],[oldOpen,newOpen]]) {
  if (source.split(a).length !== 2) throw new Error("Unexpected calculator layout: patch anchor not unique");
  source = source.replace(a,b);
}
if (sha(source) !== newSha) throw new Error("Patched calculator binary SHA-256 mismatch");
fs.writeFileSync(file,source,"utf8");
console.log("Right-sidebar-only patch applied and verified:",newSha);
