const { Plugin, ItemView, Notice } = require('obsidian');
const React = require('react');
const { createRoot } = require('react-dom/client');
const Calculator = require('./Original.jsx').default;
const VIEW_TYPE = 'descriptive-calculator';

class DescriptiveCalculatorView extends ItemView {
  getViewType() { return VIEW_TYPE; }
  getDisplayText() { return '記述式計算機'; }
  getIcon() { return 'calculator'; }
  async onOpen() {
    this.contentEl.empty();
    this.contentEl.addClass('descriptive-calc-root');
    this.root = createRoot(this.contentEl);
    this.root.render(React.createElement(Calculator));
  }
  async onClose() {
    if (this.root) { this.root.unmount(); this.root = null; }
    this.contentEl.removeClass('descriptive-calc-root');
  }
}
module.exports = class DescriptiveCalculatorPlugin extends Plugin {
  async onload() {
    this.registerView(VIEW_TYPE, leaf => new DescriptiveCalculatorView(leaf));
    this.addRibbonIcon('calculator', '記述式計算機を開く', () => this.openCalculator());
    this.addCommand({id:'open-descriptive-calculator', name:'記述式計算機を開く', callback:()=>this.openCalculator()});
  }
  async openCalculator() {
    const workspace = this.app.workspace;
    const existing = workspace.getLeavesOfType(VIEW_TYPE);
    // Both iPhone and desktop use the right sidebar; do not create a main tab.
    const sidebarLeaf = existing.find(leaf => leaf.getRoot?.() === workspace.rightSplit);
    if (sidebarLeaf) {
      await workspace.revealLeaf(sidebarLeaf);
      return;
    }
    // An empty mobile sidebar can return null for false: create its leaf.
    const leaf = workspace.getRightLeaf(false) || workspace.getRightLeaf(true);
    if (!leaf) {
      new Notice('記述式計算機の右サイドペインを開けませんでした');
      return;
    }
    await leaf.setViewState({type:VIEW_TYPE,active:true});
    // After successfully opening the sidebar, close old main-tab instances.
    for (const oldLeaf of existing) {
      if (oldLeaf !== leaf) oldLeaf.detach();
    }
    await workspace.revealLeaf(leaf);
  }
  onunload() {this.app.workspace.detachLeavesOfType(VIEW_TYPE);}
};
