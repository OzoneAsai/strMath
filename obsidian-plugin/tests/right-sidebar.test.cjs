"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const code = fs.readFileSync(process.argv[2],"utf8");
if (!code) throw new Error("Provide compiled main.js");
class Plugin { constructor(app) { this.app=app; } }
class ItemView {}
const notices=[];
class Notice { constructor(text) { notices.push(text); } }
const sandbox={module:{exports:{}},exports:{},require:(name)=>{
  if (name==="obsidian") return {Plugin,ItemView,Notice};
  throw new Error("Unexpected require: "+name);
},process,console,setTimeout,clearTimeout};
vm.runInNewContext(code,sandbox,{filename:"main.js",timeout:12000});
const Calculator = sandbox.module.exports;
(async()=>{
  let reveals=[], rightCreated=0, mainTabs=0, attached=[];
  const sidebar={};
  const rightLeaf={getRoot:()=>sidebar,setViewState:async s=>attached.push(s)};
  const workspace={rightSplit:sidebar,getLeavesOfType:()=>[],getRightLeaf:flag=>{if(flag){rightCreated++;return rightLeaf;}return null;},getLeaf:()=>{mainTabs++;throw new Error("Do not create a main tab");},revealLeaf:async leaf=>reveals.push(leaf)};
  const calc=new Calculator({workspace});
  await calc.openCalculator();
  assert.equal(rightCreated,1);assert.equal(mainTabs,0);assert.equal(reveals[0],rightLeaf);
  assert.equal(attached[0].type,"descriptive-calculator");
  reveals=[];attached=[];rightCreated=0;
  workspace.getLeavesOfType=()=>[rightLeaf];
  await calc.openCalculator();
  assert.equal(reveals[0],rightLeaf);assert.equal(rightCreated,0);assert.equal(attached.length,0);
  let detached=0;reveals=[];attached=[];
  const oldMain={getRoot:()=>({}),detach:()=>detached++};
  workspace.getLeavesOfType=()=>[oldMain];
  await calc.openCalculator();
  assert.equal(detached,1);assert.equal(reveals[0],rightLeaf);assert.equal(mainTabs,0);
  const failingLeaf={getRoot:()=>sidebar,setViewState:async()=>{throw new Error("denied")}};
  workspace.getRightLeaf=()=>failingLeaf; workspace.getLeavesOfType=()=>[oldMain];
  await assert.rejects(calc.openCalculator(),/denied/);
  assert.equal(detached,1,"existing tab survives failed sidebar opening");
  workspace.getRightLeaf=()=>null;
  await calc.openCalculator();
  assert.equal(detached,1,"existing tab survives missing sidebar");
  assert.equal(notices.length,1);
  console.log("PASS: creates right sidebar, reuses it, migrates main tab, preserves existing tab on failure, and never opens a main tab");
})().catch(e=>{console.error(e);process.exitCode=1;});
