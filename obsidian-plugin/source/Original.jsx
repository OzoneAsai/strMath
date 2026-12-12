import React, { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import {
  Calculator,
  Send,
  Bot,
  User,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Trash2,
  Copy,
  Sparkles,
  SplitSquareVertical,
  Sigma,
  FunctionSquare,
  Ruler,
} from "lucide-react";

const quickExamples = [
  "5+3",
  "(3+2)*6+4",
  "1200*0.85",
  "Math.sqrt(2)",
  "Math.sqrt(3)",
  "Math.PI*25^2",
  "2*Math.PI*12*1500/60",
  "Math.log(10)",
  "1/3",
  "1/7",
  "6.3[g]/126[g/mol]",
  "250[mL]*0.20[mol/L]",
  "3[m]*4[m]",
  "10[N]/2[m^2]",
  "\\int_{3}^{10}(x+2)\\,dx",
  "\\int^{10}_{3}{x+2}",
];

const helpGroups = [
  {
    title: "日常・工業・科学",
    rows: [
      ["1200*0.85", "割合計算", "1200*0.85"],
      ["Math.PI*r*r", "円の面積", "Math.PI*25*25"],
      ["2*Math.PI*r*n/60", "周速・回転系", "2*Math.PI*12*1500/60"],
      ["(3+2)*6+4", "普通の式", "(3+2)*6+4"],
      ["6.3[g]/126[g/mol]", "モル計算", "6.3[g]/126[g/mol]"],
      ["250[mL]*0.20[mol/L]", "濃度計算", "250[mL]*0.20[mol/L]"],
    ],
  },
  {
    title: "近似と分数",
    rows: [
      ["1/3", "分数入力", "1/3"],
      ["Math.sqrt(3)", "近似セット対象", "Math.sqrt(3)"],
      ["Math.PI", "定数", "Math.PI"],
      ["1e-3", "指数表記", "1e-3"],
    ],
  },
  {
    title: "単位つき入力",
    rows: [
      ["数値[単位]", "基本構文", "6.3[g]"],
      ["[g/mol]", "複合単位", "126[g/mol]"],
      ["[m^2]", "べき付き単位", "2[m^2]"],
      ["* と /", "掛け算と割り算で単位合成", "10[N]/2[m^2]"],
    ],
  },
  {
    title: "LaTeXっぽい入力",
    rows: [
      ["\\frac{1}{3}", "分数", "\\frac{1}{3}"],
      ["\\sqrt{3}", "平方根", "\\sqrt{3}"],
      ["\\pi r^2", "定数とべき", "\\pi r^2"],
      ["\\int_{3}^{10}(x+2)\\,dx", "積分して計算", "\\int_{3}^{10}(x+2)\\,dx"],
      ["\\int^{10}_{3}{x+2}", "見た目だけ確認", "\\int^{10}_{3}{x+2}"],
    ],
  },
];

const errorGuide = [
  ["undefined", "値が存在しない"],
  ["NaN", "数値ではない"],
  ["Infinity", "0で割るなどで発生"],
  ["構文エラー", "関数名や括弧の対応を確認"],
  ["単位構文エラー", "[g], [mol/L], [m^2] の形を確認"],
  ["LaTeX入力", "積分を計算したいなら dx が要る。例: \\int_{3}^{10}(x+2)\\,dx"],
];

const approximationPresets = [
  { label: "sqrt(2)", matchers: ["Math.sqrt(2)", "sqrt(2)", "\\sqrt{2}"], value: 1.41 },
  { label: "sqrt(3)", matchers: ["Math.sqrt(3)", "sqrt(3)", "\\sqrt{3}"], value: 1.73 },
  { label: "sqrt(5)", matchers: ["Math.sqrt(5)", "sqrt(5)", "\\sqrt{5}"], value: 2.24 },
  { label: "pi", matchers: ["Math.PI", "pi", "\\pi"], value: 3.14 },
  { label: "e", matchers: ["Math.E", "e"], value: 2.72 },
];



function gcd(a, b) {
  let x = Math.abs(a);
  let y = Math.abs(b);
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x || 1;
}

function toFraction(value, maxDenominator = 100000, tolerance = 1e-10) {
  if (!Number.isFinite(value)) return null;
  if (Number.isInteger(value)) return `${value}`;

  const sign = value < 0 ? -1 : 1;
  const x = Math.abs(value);
  let h1 = 1;
  let h0 = 0;
  let k1 = 0;
  let k0 = 1;
  let b = x;

  for (let i = 0; i < 32; i += 1) {
    const a = Math.floor(b);
    const h2 = a * h1 + h0;
    const k2 = a * k1 + k0;

    if (k2 > maxDenominator) break;

    const approx = h2 / k2;
    h0 = h1;
    h1 = h2;
    k0 = k1;
    k1 = k2;

    if (Math.abs(approx - x) < tolerance) break;
    const frac = b - a;
    if (frac === 0) break;
    b = 1 / frac;
  }

  if (k1 === 0) return null;

  const numerator = sign * h1;
  const denominator = k1;
  const g = gcd(numerator, denominator);
  return `${numerator / g}/${denominator / g}`;
}

function normalizeLatexToJs(input) {
  // Parse balanced TeX groups recursively; never match nested braces with a flat regex.
  let cursor = 0;
  const commands = {
    cdot: "*", times: "*", div: "/", pi: "Math.PI",
    left: "", right: "", ",": "", ";": "", ":": "", "!": "", " ": " "
  };
  const functionCommands = {
    arctan: "Math.atan",
    atan: "Math.atan",
  };
  const skipSpace = () => {
    while (cursor < input.length && /\s/.test(input[cursor])) cursor++;
  };
  const group = (depth) => {
    skipSpace();
    if (input[cursor] !== "{") throw new Error("LaTeX: 中括弧で引数を指定してください");
    cursor++;
    const value = sequence(true, depth + 1);
    if (!value.trim()) throw new Error("LaTeX: 空の引数です");
    return value;
  };
  function sequence(inGroup, depth) {
    if (depth > 128) throw new Error("LaTeX: 入れ子が深すぎます");
    let out = "";
    while (cursor < input.length) {
      const ch = input[cursor++];
      if (ch === "}") {
        if (!inGroup) throw new Error("LaTeX: 余分な閉じ中括弧");
        return out;
      }
      if (ch === "{") {
        cursor--;
        out += "(" + group(depth) + ")";
      } else if (ch === "\\") {
        const match = input.slice(cursor).match(/^[a-zA-Z]+|^./);
        if (!match) throw new Error("LaTeX: 不完全なコマンド");
        const name = match[0];
        cursor += name.length;
        if (name === "frac" || name === "dfrac" || name === "tfrac") {
          const numerator = group(depth);
          const denominator = group(depth);
          out += "((" + numerator + ")/(" + denominator + "))";
        } else if (name === "sqrt") {
          out += "Math.sqrt(" + group(depth) + ")";
        } else if (Object.prototype.hasOwnProperty.call(functionCommands, name)) {
          // Braces are grouped; parenthesized arguments are parsed as ordinary
          // expression characters (including \left and \right).
          skipSpace();
          out += functionCommands[name];
          if (input[cursor] === "{") {
            out += "(" + group(depth) + ")";
          }
        } else if (Object.prototype.hasOwnProperty.call(commands, name)) {
          out += commands[name];
        } else {
          // Preserve unsupported commands so the caller can offer preview-only mode.
          out += "\\" + name;
        }
      } else if (ch === "\u00f7") {
        out += "/";
      } else {
        out += ch;
      }
    }
    if (inGroup) throw new Error("LaTeX: 中括弧が閉じられていません");
    return out;
  }
  return sequence(false, 0);
}

function detectIntegralVariable(expression) {
  const match = expression.match(/[a-zA-Z]/g);
  if (!match || match.length === 0) return "x";
  const preferred = ["x", "t", "u", "y"];
  for (const symbol of preferred) {
    if (match.includes(symbol)) return symbol;
  }
  return match[0];
}

function parseLatexIntegral(input) {
  const compact = input.replace(/\s+/g, "").replace(/\\,/g, "");
  const form1 = compact.match(/^\\int_\{?([^{}]+)\}?\^\{?([^{}]+)\}?\(?\{?(.+?)\}?\)?d([a-zA-Z])$/);
  const form2 = compact.match(/^\\int\^\{?([^{}]+)\}?_\{?([^{}]+)\}?\(?\{?(.+?)\}?\)?d([a-zA-Z])$/);
  const match = form1 || form2;
  if (!match) return null;
  const lower = match[1];
  const upper = match[2];
  const body = match[3].replace(/^\{/, "").replace(/\}$/, "");
  const variable = match[4];
  return { lower, upper, body, variable };
}

function latexToPrettyPreview(input) {
  let out = input.trim();
  if (!out) return "";

  const parsedIntegral = parseLatexIntegral(out);
  if (!parsedIntegral && /\\int/.test(out) && !/d[a-zA-Z]/.test(out.replace(/\s+/g, "").replace(/\\,/g, ""))) {
    const variable = detectIntegralVariable(out);
    out = `${out} \\, d${variable}`;
  }

  out = out
    .replace(/\\atan\b/g, "\\arctan")
    .replace(/Math\.sqrt\(([^()]+)\)/g, "\\sqrt{$1}")
    .replace(/Math\.pow\(([^,]+),([^\)]+)\)/g, "($1)^{$2}")
    .replace(/Math\.PI/g, "\\pi")
    .replace(/Math\.log\(([^()]+)\)/g, "\\log\\left($1\\right)")
    .replace(/Math\.sin\(([^()]+)\)/g, "\\sin\\left($1\\right)")
    .replace(/Math\.cos\(([^()]+)\)/g, "\\cos\\left($1\\right)")
    .replace(/Math\.tan\(([^()]+)\)/g, "\\tan\\left($1\\right)")
    .replace(/Math\.atan\(([^()]+)\)/g, "\\arctan\\left($1\\right)")
    .replace(/\bpi\b/g, "\\pi");

  if (parsedIntegral) {
    return `\\int_{${parsedIntegral.lower}}^{${parsedIntegral.upper}} ${parsedIntegral.body} \\, d${parsedIntegral.variable}`;
  }

  return out;
}

function looksLikeLatexOrAdvanced(input) {
  return /\\[a-zA-Z]+|\^|_|sqrt\(|Math\.sqrt\(|Math\.pow\(|\[[^\]]+\]/.test(input);
}

function applyApproximationPresets(expression, usePresets) {
  if (!usePresets) return expression;
  let out = expression;
  for (const preset of approximationPresets) {
    for (const matcher of preset.matchers) {
      const escaped = matcher.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      out = out.replace(new RegExp(escaped, "g"), `(${preset.value})`);
    }
  }
  return out;
}

function cleanDisplayNumber(value) {
  if (!Number.isFinite(value)) return String(value);

  const scale = Math.max(1, Math.abs(value));
  const epsilon = 1e-12 * scale;
  const roundedInteger = Math.round(value);
  if (Math.abs(value - roundedInteger) < epsilon) {
    return String(roundedInteger);
  }

  const candidates = [
    Number(value.toPrecision(12)),
    Number(value.toPrecision(14)),
    Number(value.toPrecision(15)),
    Number(value.toFixed(12)),
  ].filter((candidate) => Number.isFinite(candidate));

  for (const candidate of candidates) {
    if (Math.abs(value - candidate) < epsilon) {
      return String(candidate);
    }
  }

  return String(value);
}

function formatScientificNotation(value) {
  if (!Number.isFinite(value)) return String(value);
  if (value === 0) return "0";

  const [significand, power] = value.toExponential(11).split("e");
  const superscript = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  const exponent = String(Number(power)).replace(/[-0-9]/g, (digit) => superscript[digit]);
  return `${Number(significand)} × 10${exponent}`;
}

function formatResultValue(rawValue, preferFraction, scientificNotation = false) {
  if (typeof rawValue === "number") {
    if (!Number.isFinite(rawValue)) return String(rawValue);
    if (scientificNotation) return formatScientificNotation(rawValue);
    if (preferFraction) {
      const fraction = toFraction(rawValue);
      if (fraction) {
        if (fraction.includes("/") && !Number.isInteger(rawValue)) {
          return `${fraction}\n≈ ${cleanDisplayNumber(rawValue)}`;
        }
        return fraction;
      }
    }
    return cleanDisplayNumber(rawValue);
  }
  return typeof rawValue === "undefined" ? "undefined" : String(rawValue);
}

function parseUnitToken(unitText) {
  const clean = unitText.replace(/\s+/g, "");
  if (!clean) return {};
  const parts = clean.split("/");
  const result = {};

  const applySide = (text, sign) => {
    if (!text) return;
    for (const piece of text.split("*")) {
      if (!piece) continue;
      const match = piece.match(/^([A-Za-z%°μΩ]+)(?:\^(-?\d+))?$/);
      if (!match) continue;
      const symbol = match[1];
      const power = match[2] ? Number(match[2]) : 1;
      result[symbol] = (result[symbol] || 0) + sign * power;
      if (result[symbol] === 0) delete result[symbol];
    }
  };

  applySide(parts[0], 1);
  for (let i = 1; i < parts.length; i += 1) {
    applySide(parts[i], -1);
  }
  return result;
}

function mergeUnitMaps(base, next, sign = 1) {
  const out = { ...base };
  for (const [key, value] of Object.entries(next)) {
    out[key] = (out[key] || 0) + sign * value;
    if (out[key] === 0) delete out[key];
  }
  return out;
}

function formatUnitMap(unitMap) {
  const entries = Object.entries(unitMap);
  if (entries.length === 0) return "";
  const positive = [];
  const negative = [];

  for (const [symbol, power] of entries) {
    const abs = Math.abs(power);
    const text = abs === 1 ? symbol : `${symbol}^${abs}`;
    if (power > 0) positive.push(text);
    else negative.push(text);
  }

  positive.sort();
  negative.sort();

  if (negative.length === 0) return positive.join("*");
  return `${positive.length ? positive.join("*") : "1"}/${negative.join("*")}`;
}

function extractUnitAwareExpression(input) {
  const tokenRegex = /(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\[([^\]]+)\]/gi;
  let numericExpression = "";
  let lastIndex = 0;
  const unitFactors = [];
  let match;

  while ((match = tokenRegex.exec(input)) !== null) {
    numericExpression += input.slice(lastIndex, match.index);
    numericExpression += match[1];
    unitFactors.push({ index: match.index, units: parseUnitToken(match[2]) });
    lastIndex = tokenRegex.lastIndex;
  }

  numericExpression += input.slice(lastIndex);
  return { numericExpression, unitFactors };
}

function inferCombinedUnits(input, unitFactors) {
  if (unitFactors.length === 0) return "";

  const current = {};
  const factorIndices = unitFactors.map((f) => f.index);

  unitFactors.forEach((factor, idx) => {
    let sign = 1;
    if (idx > 0) {
      const between = input.slice(factorIndices[idx - 1], factor.index);
      const lastMul = between.lastIndexOf("*");
      const lastDiv = between.lastIndexOf("/");
      sign = lastDiv > lastMul ? -1 : 1;
    }
    const merged = mergeUnitMaps(current, factor.units, sign);
    Object.keys(current).forEach((key) => delete current[key]);
    Object.assign(current, merged);
  });

  return formatUnitMap(current);
}

function renderValueWithUnit(text, unitText) {
  return unitText ? `${text} [${unitText}]` : text;
}

function safeEvaluate(input, scope = {}) {
  const js = input.replace(/\^/g, "**");
  const argNames = Object.keys(scope);
  const argValues = Object.values(scope);
  return Function(...argNames, `"use strict"; return (${js});`)(...argValues);
}

function numericIntegrate(expression, variable, lower, upper) {
  const normalizedExpression = normalizeLatexToJs(expression);
  const a = safeEvaluate(normalizeLatexToJs(lower), { Math });
  const b = safeEvaluate(normalizeLatexToJs(upper), { Math });
  const n = 1000;
  const h = (b - a) / n;

  const f = (x) => safeEvaluate(normalizedExpression, { [variable]: x, Math });

  let sum = f(a) + f(b);
  for (let i = 1; i < n; i += 1) {
    const x = a + i * h;
    sum += (i % 2 === 0 ? 2 : 4) * f(x);
  }
  return (h / 3) * sum;
}

function getLatexHelpMessage(input) {
  if (/\\int/.test(input)) {
    const variable = detectIntegralVariable(input);
    return `LaTeXプレビューとしては表示した。計算したいなら d${variable} が要る。例: \\int_{3}^{10}(x+2)\\,d${variable}`;
  }
  return "LaTeXプレビューとしては表示した。計算したいなら通常式で入れてくれ。";
}

function containsUnparsedLatex(input) {
  return /\\[a-zA-Z]+/.test(input);
}

function evaluateExpression(expression, options) {
  const { preferFraction, approximationMode, approximationSetEnabled, scientificNotation = false } = options;
  const trimmed = expression.trim();
  if (!trimmed) {
    return { ok: false, value: "式を入力", latex: "" };
  }

  const previewLatex = latexToPrettyPreview(trimmed);
  const parsedIntegral = parseLatexIntegral(trimmed);

  if (/\\int/.test(trimmed) && !parsedIntegral) {
    return {
      ok: false,
      value: getLatexHelpMessage(trimmed),
      latex: previewLatex,
    };
  }

  if (parsedIntegral) {
    try {
      const result = numericIntegrate(
        parsedIntegral.body,
        parsedIntegral.variable,
        parsedIntegral.lower,
        parsedIntegral.upper,
      );
      return {
        ok: true,
        value: formatResultValue(result, preferFraction, scientificNotation),
        latex: previewLatex,
      };
    } catch (error) {
      return {
        ok: false,
        value: error instanceof Error ? error.message : "積分計算エラー",
        latex: previewLatex,
      };
    }
  }

  let normalized;
  try {
    normalized = normalizeLatexToJs(trimmed);
  } catch (error) {
    return { ok: false, value: error instanceof Error ? error.message : "LaTeX構文エラー", latex: previewLatex };
  }
  const sourceForEval = approximationMode
    ? applyApproximationPresets(normalized, approximationSetEnabled)
    : normalized;

  if (containsUnparsedLatex(sourceForEval)) {
    return {
      ok: false,
      value: getLatexHelpMessage(trimmed),
      latex: previewLatex,
    };
  }

  const { numericExpression, unitFactors } = extractUnitAwareExpression(sourceForEval);
  const unitText = inferCombinedUnits(sourceForEval, unitFactors);

  try {
    const result = safeEvaluate(numericExpression, { Math });
    return {
      ok: true,
      value: renderValueWithUnit(formatResultValue(result, preferFraction, scientificNotation), unitText),
      latex: previewLatex,
    };
  } catch {
    try {
      const result = Function(`"use strict"; ${numericExpression}`)();
      return {
        ok: true,
        value: renderValueWithUnit(formatResultValue(result, preferFraction, scientificNotation), unitText),
        latex: previewLatex,
      };
    } catch (secondError) {
      return {
        ok: false,
        value: secondError instanceof Error ? secondError.message : "計算エラー",
        latex: previewLatex,
      };
    }
  }
}

function renderLatexToHtml(latex, displayMode = true) {
  if (!latex) return "";
  try {
    return katex.renderToString(latex, {
      throwOnError: false,
      displayMode,
      strict: "ignore",
      trust: false,
      output: "html",
    });
  } catch {
    return "";
  }
}

function LatexRender({ latex, inline = false }) {
  if (!latex) return null;
  const html = renderLatexToHtml(latex, !inline);
  if (!html) {
    return (
      <div className="whitespace-pre-wrap break-all font-mono text-[11px] text-[var(--text-muted,#9ca3af)]">
        {latex}
      </div>
    );
  }
  return <div dangerouslySetInnerHTML={{ __html: html }} />;
}

function runSelfTests() {
  const tests = [
    {
      name: "unit cancellation",
      actual: evaluateExpression("6.3[g]/126[g/mol]", {
        preferFraction: false,
        approximationMode: false,
        approximationSetEnabled: true,
      }).value,
      expected: "0.05 [mol]",
    },
    {
      name: "fraction mode",
      actual: evaluateExpression("0.5", {
        preferFraction: true,
        approximationMode: false,
        approximationSetEnabled: true,
      }).value,
      expected: "1/2\n≈ 0.5",
    },
    {
      name: "latex preview conversion",
      actual: latexToPrettyPreview("Math.sqrt(3)"),
      expected: "\\sqrt{3}",
    },
    {
      name: "render latex html",
      actual: renderLatexToHtml("\\frac{1}{3}").includes("katex"),
      expected: true,
    },
    {
      name: "floating cleanup",
      actual: cleanDisplayNumber(0.049999999999999996),
      expected: "0.05",
    },
    {
      name: "latex integral parses",
      actual: Boolean(parseLatexIntegral("\\int_{3}^{10}(x+2)\\,dx")),
      expected: true,
    },
    {
      name: "latex integral computes",
      actual: evaluateExpression("\\int_{3}^{10}(x+2)\\,dx", {
        preferFraction: false,
        approximationMode: false,
        approximationSetEnabled: true,
      }).value,
      expected: "59.5",
    },
    {
      name: "latex integral missing dx help",
      actual: evaluateExpression("\\int^{10}_{3}{x+2}", {
        preferFraction: false,
        approximationMode: false,
        approximationSetEnabled: true,
      }).value.includes("dx"),
      expected: true,
    },
    {
      name: "katex cssless render still returns html",
      actual: renderLatexToHtml("x^2+1").startsWith("<span"),
      expected: true,
    },
  ];

  const failed = tests.filter((test) => test.actual !== test.expected);
  if (failed.length > 0) {
    console.error("Self-tests failed", failed);
    return false;
  }
  console.info("Self-tests passed", tests.length);
  return true;
}

function MessageBubble({ item, onReuse, onCopy, onCopyLatex }) {
  if (item.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[88%] items-end gap-2">
          <button
            onClick={() => onReuse(item.text)}
            className="rounded-full border border-[var(--background-modifier-border,rgba(255,255,255,0.12))] bg-[var(--background-secondary,rgba(255,255,255,0.04))] p-2 text-[var(--text-muted,#9ca3af)] transition hover:text-[var(--text-normal,#e5e7eb)]"
            aria-label="この式を再利用"
            title="この式を再利用"
          >
            <Copy className="h-3.5 w-3.5" />
          </button>
          <div className="rounded-2xl rounded-br-md border border-[var(--background-modifier-border,rgba(255,255,255,0.12))] bg-[var(--interactive-accent,rgba(120,120,255,0.18))] px-3 py-2 text-sm text-[var(--text-normal,#e5e7eb)] shadow-sm backdrop-blur-sm">
            <div className="mb-1 flex items-center gap-2 text-[11px] text-[var(--text-muted,#9ca3af)]">
              <User className="h-3.5 w-3.5" />
              <span>入力</span>
            </div>
            <div className="whitespace-pre-wrap break-all font-mono">{item.text}</div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div className="flex max-w-[92%] items-end gap-2">
        <div className="rounded-2xl rounded-bl-md border border-[var(--background-modifier-border,rgba(255,255,255,0.12))] bg-[var(--background-secondary,rgba(255,255,255,0.04))] px-3 py-2 text-sm text-[var(--text-normal,#e5e7eb)] shadow-sm backdrop-blur-sm">
          <div className="mb-1 flex items-center gap-2 text-[11px] text-[var(--text-muted,#9ca3af)]">
            <Bot className="h-3.5 w-3.5" />
            <span>{item.ok ? "結果" : "エラー"}</span>
          </div>
          {item.latex ? (
            <div className="mb-2 rounded-lg border border-[var(--background-modifier-border,rgba(255,255,255,0.08))] bg-[var(--background-primary-alt,rgba(255,255,255,0.03))] px-2 py-2 overflow-x-auto">
              <div className="mb-1 text-[10px] text-[var(--text-faint,#6b7280)]">LaTeX</div>
              <div className="text-[var(--text-normal,#e5e7eb)]">
                <LatexRender latex={item.latex} />
              </div>
            </div>
          ) : null}
          <div
            className={`whitespace-pre-wrap break-all font-mono ${
              item.ok
                ? "text-[var(--text-normal,#e5e7eb)]"
                : "text-[var(--text-error,#f87171)]"
            }`}
          >
            {item.text}
          </div>
        </div>
        <div className="flex flex-col gap-2">
          <button
            onClick={() => onCopy(item.text)}
            className="rounded-full border border-[var(--background-modifier-border,rgba(255,255,255,0.12))] bg-[var(--background-secondary,rgba(255,255,255,0.04))] p-2 text-[var(--text-muted,#9ca3af)] transition hover:text-[var(--text-normal,#e5e7eb)]"
            aria-label="結果をコピー"
            title="結果をコピー"
          >
            <Copy className="h-3.5 w-3.5" />
          </button>
          {item.latex ? (
            <button
              onClick={() => onCopyLatex(item.latex)}
              className="rounded-full border border-[var(--background-modifier-border,rgba(255,255,255,0.12))] bg-[var(--background-secondary,rgba(255,255,255,0.04))] p-2 text-[var(--text-muted,#9ca3af)] transition hover:text-[var(--text-normal,#e5e7eb)]"
              aria-label="LaTeXをコピー"
              title="LaTeXをコピー"
            >
              <Sigma className="h-3.5 w-3.5" />
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export default function ImprovedExpressionCalculator() {
  const h = React.createElement;
  const [expression, setExpression] = React.useState("");
  const [calculations, setCalculations] = React.useState([]);
  const [preferFraction, setPreferFraction] = React.useState(false);
  const [scientificNotation, setScientificNotation] = React.useState(() => {
    try {
      return window.localStorage.getItem("descriptive-calculator:scientific-notation") === "true";
    } catch {
      return false;
    }
  });
  const [approximationMode, setApproximationMode] = React.useState(false);
  const [approximationSetEnabled, setApproximationSetEnabled] = React.useState(true);
  const [settingsOpen, setSettingsOpen] = React.useState(false);
  const [historyOpen, setHistoryOpen] = React.useState(false);
  const [confirmClear, setConfirmClear] = React.useState(false);
  const [announcement, setAnnouncement] = React.useState("");
  const [copyState, setCopyState] = React.useState("");
  const inputRef = React.useRef(null);
  const contentRef = React.useRef(null);
  const historyRef = React.useRef(null);
  const copyTimer = React.useRef(null);
  const inputId = React.useId();
  const resultId = React.useId();
  const historyId = React.useId();
  const settingsId = React.useId();
  const hintId = React.useId();
  const latest = calculations[calculations.length - 1] || null;
  const previous = calculations.slice(0, -1).reverse();
  const historyExists = previous.length > 0 || (historyOpen && latest !== null);
  const visibleHistory = historyOpen ? calculations.slice().reverse() : previous.slice(0, 3);
  const liveLatex = React.useMemo(() =>
    looksLikeLatexOrAdvanced(expression) ? latexToPrettyPreview(expression) : "", [expression]
  );
  React.useEffect(() => {
    runSelfTests();
    return () => {
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
    };
  }, []);

  React.useEffect(() => {
    try {
      window.localStorage.setItem("descriptive-calculator:scientific-notation", scientificNotation ? "true" : "false");
    } catch {
      // Browsers that block storage can still use the option for this session.
    }
  }, [scientificNotation]);

  React.useEffect(() => {
    if (contentRef.current) contentRef.current.scrollTop = 0;
  }, [settingsOpen]);
  React.useEffect(() => {
    if (historyOpen) historyRef.current?.scrollIntoView?.({ block: "nearest", behavior: "auto" });
  }, [historyOpen]);
  const announce = (message) => setAnnouncement(message);
  const reuse = (source) => {
    setExpression(source);
    inputRef.current?.focus();
    announce("式を入力欄に移しました");
  };
  const calculate = () => {
    const source = expression.trim();
    if (!source) {
      inputRef.current?.focus();
      return;
    }
    const result = evaluateExpression(source, { preferFraction, approximationMode, approximationSetEnabled, scientificNotation });
    setCalculations((items) => [...items, { id: crypto.randomUUID(), source, result }]);
    setExpression("");
    setHistoryOpen(false);
    announce(`${result.ok ? "計算結果" : "計算エラー"}: ${result.value}`);
    inputRef.current?.focus();
  };
  const copy = async (text, description) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopyState(description);
      announce(`${description}をコピーしました`);
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopyState(""), 1600);
    } catch {
      announce("コピーできませんでした。クリップボード権限を確認してください");
    }
  };
  const clear = () => {
    if (!confirmClear) {
      setConfirmClear(true);
      announce("履歴を消去するにはもう一度確認してください");
      return;
    }
    setCalculations([]);
    setConfirmClear(false);
    setHistoryOpen(false);
    announce("計算履歴を消去しました");
  };
  const examples = (values) => h("div", { className: "dcalc-example-list" },
    values.map((source) => h("button", {
      key: source, type: "button", className: "dcalc-example",
      onClick: () => reuse(source), title: `${source} を入力欄に挿入`
    }, source))
  );
  const headerButton = (label, onClick, active, controls) => h("button", {
    type: "button", className: "dcalc-header-button", title: label, "aria-label": label,
    "aria-expanded": controls ? active : void 0,
    "aria-controls": controls || void 0,
    onClick
  }, label);
  return h("div", { className: "dcalc-shell dcalc-minimal", lang: "ja" },
    h("div", { role: "status", "aria-live": "polite", "aria-atomic": "true", className: "dcalc-sr-only" }, announcement),
    h("header", { className: "dcalc-minimal-header" },
      h("h1", { className: "dcalc-minimal-title" }, "記述式計算機"),
      h("div", { className: "dcalc-minimal-header-actions" },
        headerButton("履歴", () => {
          setHistoryOpen((open) => !open);
          setSettingsOpen(false);
        }, historyOpen, historyId),
        headerButton("設定", () => {
          setSettingsOpen((open) => !open);
          setHistoryOpen(false);
          setConfirmClear(false);
        }, settingsOpen, settingsId)
      )
    ),
    h("div", { className: "dcalc-minimal-content", ref: contentRef },
      h("div", { className: "dcalc-workspace", hidden: settingsOpen },
      h("section", { className: "dcalc-entry", "aria-labelledby": inputId + "-label" },
        h("label", { id: inputId + "-label", htmlFor: inputId, className: "dcalc-section-label" }, "計算式"),
        h("div", { className: "dcalc-entry-row" },
          h("input", {
            ref: inputRef, id: inputId, type: "text", className: "dcalc-entry-input",
            value: expression, onChange: (event) => setExpression(event.target.value),
            onKeyDown: (event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.isComposing &&
                  !event.nativeEvent?.isComposing && event.keyCode !== 229) {
                event.preventDefault();
                calculate();
              }
            },
            "aria-describedby": hintId,
            placeholder: "例: 6.3[g]/126[g/mol]",
            autoComplete: "off", autoCorrect: "off", spellCheck: false
          }),
          h("button", { type: "button", className: "dcalc-run-button", onClick: calculate,
            "aria-label": "計算する", title: "計算する" },
            h(Send, { size: 19, "aria-hidden": true })
          )
        ),
        h("p", { id: hintId, className: "dcalc-input-hint" }, "Enterで計算。分数・近似は設定から切り替え"),
        liveLatex ? h("details", { className: "dcalc-disclosure dcalc-preview" },
          h("summary", null, "LaTeXプレビュー"),
          h("div", { className: "dcalc-preview-content" },
            h(LatexRender, { latex: liveLatex }),
            h("button", { type: "button", className: "dcalc-secondary-button", onClick: () => copy(liveLatex, "LaTeX") }, "LaTeXをコピー")
          )
        ) : null
      ),
      h("section", { className: "dcalc-result-panel", "aria-labelledby": resultId },
        h("div", { className: "dcalc-section-heading" },
          h("h2", { id: resultId, className: "dcalc-section-label" }, "結果"),
          latest ? h("button", { type: "button", className: "dcalc-icon-button dcalc-copy-button",
            onClick: () => copy(latest.result.value, "計算結果"),
            title: "結果をコピー", "aria-label": "結果をコピー" },
            h(Copy, { size: 18, "aria-hidden": true })) : null
        ),
        latest ? h("div", { className: "dcalc-result-detail" },
          h("output", { className: "dcalc-result-value" + (latest.result.ok ? "" : " dcalc-result-error") }, latest.result.value),
          h("div", { className: "dcalc-result-source" }, latest.source),
          latest.result.latex && looksLikeLatexOrAdvanced(latest.source) ? h("details", { className: "dcalc-disclosure dcalc-result-math" },
            h("summary", null, "数式を表示"),
            h("div", { className: "dcalc-preview-content" },
              h(LatexRender, { latex: latest.result.latex }),
              h("button", { type: "button", className: "dcalc-secondary-button",
                onClick: () => copy(latest.result.latex, "LaTeX") }, "LaTeXをコピー")
            )
          ) : null
        ) : h("p", { className: "dcalc-empty-result" }, "入力した式の計算結果がここに表示されます")
      ),
      h("section", { className: "dcalc-history-section", ref: historyRef, id: historyId, "aria-labelledby": historyId + "-heading" },
        h("div", { className: "dcalc-section-heading" },
          h("h2", { id: historyId + "-heading", className: "dcalc-section-label" }, "履歴"),
          calculations.length > 3 ? h("button", { type: "button", className: "dcalc-text-button",
            "aria-expanded": historyOpen,
            onClick: () => setHistoryOpen((open) => !open) },
            historyOpen ? "最近の3件" : `すべて表示 (${calculations.length})`) : null
        ),
        historyExists ? h("ol", { className: "dcalc-history-list" },
          visibleHistory.map((item) => h("li", { key: item.id, className: "dcalc-history-item" },
            h("button", { type: "button", className: "dcalc-history-reuse", onClick: () => reuse(item.source),
              "aria-label": `${item.source} を入力欄に再利用` },
              h("span", { className: "dcalc-history-expression" }, item.source),
              h("span", { className: "dcalc-history-result" }, item.result.value)
            ),
            h("button", { type: "button", className: "dcalc-icon-button dcalc-history-copy",
              title: "履歴の結果をコピー", "aria-label": `${item.source} の結果をコピー`,
              onClick: () => copy(item.result.value, "履歴の結果") }, h(Copy, { size: 16, "aria-hidden": true }))
          ))
        ) : h("p", { className: "dcalc-empty-history" }, "以前の計算はまだありません")
      )),
      h("section", { className: "dcalc-settings-section", id: settingsId, "aria-label": "計算機の設定", hidden: !settingsOpen },
        h("div", { className: "dcalc-section-heading" },
          h("h2", { className: "dcalc-section-label" }, "設定"),
          h("button", { type: "button", className: "dcalc-text-button",
            onClick: () => { setSettingsOpen(false); setConfirmClear(false); } }, "閉じる")
        ),
        h("label", { className: "dcalc-option" },
          h("input", { type: "checkbox", checked: preferFraction,
            onChange: (e) => {
              setPreferFraction(e.target.checked);
              if (e.target.checked) setScientificNotation(false);
            } }), "分数表示"),
        h("label", { className: "dcalc-option" },
          h("input", { type: "checkbox", checked: scientificNotation,
            onChange: (e) => {
              setScientificNotation(e.target.checked);
              if (e.target.checked) setPreferFraction(false);
            } }), "科学的表記を強制（×10ⁿ）"),
        h("label", { className: "dcalc-option" },
          h("input", { type: "checkbox", checked: approximationMode,
            onChange: (e) => setApproximationMode(e.target.checked) }), "近似モード"),
        h("label", { className: "dcalc-option" },
          h("input", { type: "checkbox", checked: approximationSetEnabled,
            onChange: (e) => setApproximationSetEnabled(e.target.checked) }), "定義済み近似セットを使う"),
        h("details", { className: "dcalc-disclosure" },
          h("summary", null, "使い方と入力例"),
          h("p", null, "単位は [g], [mol/L], [m^2] のように書けます。積分は dx が必要です。"),
          ...helpGroups.map((group) => h("details", { key: group.title, className: "dcalc-help-group" },
            h("summary", null, group.title),
            examples(group.rows.map((row) => row[2]))
          ))
        ),
        h("details", { className: "dcalc-disclosure" },
          h("summary", null, "エラーの説明"),
          h("dl", { className: "dcalc-error-help" },
            ...errorGuide.map(([name, description]) => h("div", { key: name }, h("dt", null, name), h("dd", null, description)))
          )
        ),
        h("div", { className: "dcalc-destructive-row" },
          h("button", { type: "button", className: "dcalc-secondary-button", onClick: clear },
            confirmClear ? "消去を確定する" : "計算履歴を消去"),
          confirmClear ? h("button", { type: "button", className: "dcalc-text-button",
            onClick: () => setConfirmClear(false) }, "キャンセル") : null
        )
      ),
      copyState ? h("span", { className: "dcalc-copy-feedback" }, `${copyState}をコピーしました`) : null
    )
  );
}
