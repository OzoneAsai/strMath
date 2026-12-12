const { Plugin, ItemView, Platform } = require('obsidian');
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
    const existing=this.app.workspace.getLeavesOfType(VIEW_TYPE);
    // iPhone has no visible right sidebar: open the calculator as a main tab.
    const phone = Platform.isPhone || document.body.classList.contains('is-phone');
    const leaf = existing[0] || (phone
      ? this.app.workspace.getLeaf('tab')
      : this.app.workspace.getRightLeaf(false) || this.app.workspace.getLeaf(true));
    await leaf.setViewState({type:VIEW_TYPE,active:true});
    this.app.workspace.revealLeaf(leaf);
  }
  onunload() {this.app.workspace.detachLeavesOfType(VIEW_TYPE);}
};
