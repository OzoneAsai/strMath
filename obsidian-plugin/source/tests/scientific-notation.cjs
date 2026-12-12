// Scientific result mode contract for source, built bundle and live plugin.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const standard = { preferFraction: false, scientificNotation: false, approximationMode: false, approximationSetEnabled: true };
const scientific = { ...standard, scientificNotation: true };
const examples = [
  ['4.186666666666666e-9', '4.18666666667 × 10⁻⁹'],
  ['(4*Math.PI/3)*(1e-3)^3', '4.18879020479 × 10⁻⁹'],
  ['1e-50', '1 × 10⁻⁵⁰'],
  ['100000', '1 × 10⁵'],
  ['-0.02', '-2 × 10⁻²'],
  ['1', '1 × 10⁰'],
  ['0', '0'],
  ['1/3', '3.33333333333 × 10⁻¹'],
  ['6.3[g]/126[g/mol]', '5 × 10⁻² [mol]'],
  ['\\int_{0}^{1}x\\,dx', '5 × 10⁻¹'],
];
for (const file of process.argv.slice(2)) {
  const code = fs.readFileSync(file, 'utf8');
  assert(!code.startsWith('\uFEFF'), `${file}: BOM forbidden`);
  const start = code.indexOf('function gcd(');
  const end = code.indexOf('function renderLatexToHtml', start);
  const preset = code.match(/approximationPresets\s*=\s*(\[[\s\S]*?\n\s*\]);/);
  assert(start >= 0 && end > start && preset, `Cannot load math functions from ${file}`);
  const context = vm.createContext({});
  vm.runInContext(`const approximationPresets = ${preset[1]};\n${code.slice(start, end)}`, context);
  for (const [expression, expected] of examples) {
    const out = context.evaluateExpression(expression, scientific);
    assert(out.ok, `Failed ${expression}: ${JSON.stringify(out)}`);
    assert.equal(out.value, expected, `${file}: ${expression}`);
  }
  assert.equal(context.evaluateExpression('1/2', {...scientific, preferFraction: true}).value, '5 × 10⁻¹');
  assert.equal(context.evaluateExpression('1/2', {...standard, preferFraction: true}).value, '1/2\n≈ 0.5');
  assert.equal(context.evaluateExpression('1/0', scientific).value, 'Infinity');
  assert.equal(context.evaluateExpression('Math.sqrt(3)', {...scientific, approximationMode: true}).value, '1.73 × 10⁰');
  assert.equal(context.evaluateExpression('2+2', standard).value, '4');
  // Also test that the UI actually sends the option to the evaluator and persists it.
  assert(code.includes('descriptive-calculator:scientific-notation'));
  assert(code.includes('scientificNotation }'));
  console.log(`PASS ${examples.length+5} checks: ${file}`);
}
