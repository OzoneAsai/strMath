const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const cases=[["\\frac{\\frac{1}{2}\\cdot 1.030 \\cdot 0.87}{1.030\\cdot9.8}",0.044387755102040814],["\\frac{\\frac{1}{2}\\cdot 1.030 \\cdot 0.87^{2}}{1.030\\cdot9.8}",0.038617346938775506],["\\frac{1}{\\frac{2}{3}}",1.5],["\\frac{\\sqrt{\\frac{9}{4}}}{\\frac{3}{4}}",2],["\\dfrac {1+\\tfrac{1}{2}} {3}",0.5],["2^{\\frac{1}{2}}",1.4142135623730951],["\\left(\\frac{1}{2}\\right)^{2}",0.25],["\\int_{3}^{10}(x+2)\\,dx",59.5],["\\frac{1}{3}",0.3333333333333333],["0.9/1.030",0.8737864077669902],["(3+2)*6+4",34],["\\pi",3.141592653589793],["\\sqrt{3}",1.7320508075688772],["Math.sqrt(2)",1.4142135623730951]];
const bad=["\\frac{1}{}","\\frac{\\frac{1}{2}}{","\\frac{1}","\\frac{1}{2}}","\\unknown{1}"];
cases.push(
  ["\\arctan{\\frac{1.125}{9.8}}",Math.atan(1.125/9.8)],
  ["\\atan{0.114795918367}",Math.atan(0.114795918367)],
  ["\\arctan\\left(\\frac{1.125}{9.8}\\right)",Math.atan(1.125/9.8)],
  ["\\arctan(1.125/9.8)",Math.atan(1.125/9.8)],
  ["\\arctan{\\frac{1.125}{9.8}}\\cdot\\frac{180}{\\pi}",Math.atan(1.125/9.8)*180/Math.PI],
  ["\\frac{\\arctan{1}}{\\pi}",0.25],
  ["Math.atan(1.125/9.8)",Math.atan(1.125/9.8)],
);
bad.push("\\arctan{}","\\atan{\\frac{1}{}}");
const options={preferFraction:false,approximationMode:false,approximationSetEnabled:true};
for(const file of process.argv.slice(2)){
  const src=fs.readFileSync(file,'utf8');
  const start=src.indexOf('function gcd(');
  const end=src.indexOf('function renderLatexToHtml',start);
  const preset=src.match(/approximationPresets\s*=\s*(\[[\s\S]*?\n\s*\]);/);
  assert(start>=0&&end>start&&preset);
  const ctx=vm.createContext({});
  vm.runInContext('const approximationPresets = '+preset[1]+';\n'+src.slice(start,end),ctx);
  for(const [expr,expected] of cases){
    const r=ctx.evaluateExpression(expr,options);
    assert(r.ok,expr+' => '+JSON.stringify(r));
    assert(Math.abs(Number(r.value)-expected)<1e-10,expr+' => '+r.value);
    console.log('PASS',expr,'=',r.value);
  }
  for(const expr of bad){
    const r=ctx.evaluateExpression(expr,options);
    assert(!r.ok,expr+' unexpectedly accepted');
    console.log('PASS reject',expr,r.value);
  }
  assert.equal(ctx.evaluateExpression('6.3[g]/126[g/mol]',options).value,'0.05 [mol]');
  assert.equal(ctx.evaluateExpression('0.5',{...options,preferFraction:true}).value,'1/2\n≈ 0.5');
  assert.equal(ctx.evaluateExpression('Math.sqrt(3)',{...options,approximationMode:true}).value,'1.73');
  assert.match(ctx.evaluateExpression('\\atan{0.5}',options).latex,/\\arctan/);
  assert.match(ctx.evaluateExpression('\\arctan{0.5}',options).latex,/\\arctan/);
  console.log('ALL PASS',cases.length+bad.length+5,file);
}
