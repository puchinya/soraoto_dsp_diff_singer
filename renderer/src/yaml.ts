/** Lightweight YAML subset parser for OpenUtau DiffSinger config/dictionary files
 *  (dsconfig.yaml, character.yaml, vocoder.yaml, dsdict-*.yaml). */

export type YamlValue = string | number | boolean | null | YamlValue[] | { [key: string]: YamlValue };

interface Line {
  indent: number;
  text: string;
}

/** A quote mark opens a quoted text only where a value starts, so the one in don't is a letter. */
function opensQuote(text: string, i: number): boolean {
  return (text[i] === '"' || text[i] === "'") && (i === 0 || /[\s[{,:]/.test(text[i - 1]));
}

/** Whether the character after `i` belongs to the quoted text: after a backslash in "...", or the second of '' in '...'. */
function escapes(text: string, i: number, quote: string): boolean {
  return quote === '"' ? text[i] === "\\" : text[i] === "'" && text[i + 1] === "'";
}

function stripComment(line: string): string {
  let quote: string | null = null;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quote) {
      if (escapes(line, i, quote)) {
        i++;
      } else if (ch === quote) {
        quote = null;
      }
    } else if (opensQuote(line, i)) {
      quote = ch;
    } else if (ch === "#" && (i === 0 || line[i - 1] === " " || line[i - 1] === "\t")) {
      return line.slice(0, i).trimEnd();
    }
  }
  return line.trimEnd();
}

function splitInline(inner: string): string[] {
  const out: string[] = [];
  let cur = "";
  let quote: string | null = null;
  let depth = 0;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (quote) {
      cur += ch;
      if (escapes(inner, i, quote) && i + 1 < inner.length) cur += inner[++i];
      else if (ch === quote) quote = null;
    } else if (opensQuote(inner, i)) {
      quote = ch;
      cur += ch;
    } else if (ch === "[" || ch === "{") {
      depth++;
      cur += ch;
    } else if (ch === "]" || ch === "}") {
      depth--;
      cur += ch;
    } else if (ch === "," && depth === 0) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim() !== "") out.push(cur.trim());
  return out;
}

function parseScalar(raw: string, asText: boolean): YamlValue {
  const s = raw.trim();
  if (s === "" || s === "null" || s === "~") return null;
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    if (s.startsWith('"')) {
      try {
        return JSON.parse(s);
      } catch {
        return s.slice(1, -1);
      }
    }
    return s.slice(1, -1).replaceAll("''", "'");
  }
  if (s.startsWith("[") && s.endsWith("]")) {
    const inner = s.slice(1, -1).trim();
    return inner ? splitInline(inner).map((item) => parseScalar(item, asText)) : [];
  }
  if (s.startsWith("{") && s.endsWith("}")) {
    const inner = s.slice(1, -1).trim();
    const obj: Record<string, YamlValue> = {};
    if (inner) {
      for (const pair of splitInline(inner)) {
        const colon = findKeyColon(pair);
        if (colon > 0) {
          const k = String(parseScalar(pair.slice(0, colon), asText));
          obj[k] = parseScalar(pair.slice(colon + 1), asText);
        }
      }
    }
    return obj;
  }
  if (asText) return s;
  if (s === "true" || s === "True" || s === "TRUE") return true;
  if (s === "false" || s === "False" || s === "FALSE") return false;
  if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(s)) {
    const n = Number(s);
    if (Number.isFinite(n)) return n;
  }
  return s;
}

function findKeyColon(text: string): number {
  let quote: string | null = null;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote) {
      if (escapes(text, i, quote)) i++;
      else if (ch === quote) quote = null;
    } else if (opensQuote(text, i)) {
      quote = ch;
    } else if (ch === ":" && (i + 1 === text.length || text[i + 1] === " " || text[i + 1] === "\t")) {
      return i;
    }
  }
  return -1;
}

/** Reads one line of a value that starts with a quote mark or bracket, and tells whether the value goes on. */
function staysOpen(line: string, state: { quote: string | null; depth: number }): boolean {
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (state.quote) {
      if (escapes(line, i, state.quote)) i++;
      else if (ch === state.quote) state.quote = null;
    } else if (opensQuote(line, i)) state.quote = ch;
    else if (ch === "[" || ch === "{") state.depth++;
    else if (ch === "]" || ch === "}") state.depth--;
  }
  return state.quote !== null || state.depth > 0;
}

/** Puts each value that spans several lines into the line where it starts. */
function joinValues(lines: Line[]): Line[] {
  const out: Line[] = [];
  for (let i = 0; i < lines.length; ) {
    let { indent, text } = lines[i++];
    const dash = /^-\s+/.exec(text)?.[0].length ?? 0;
    const body = text.slice(dash);
    const colon = /^[[{]/.test(body) ? -1 : findKeyColon(body);
    const start = dash + colon + 1;
    const value = text.slice(start).trim();
    // The lines of a value are further in than its key, or than the dash of a list item.
    const parent = colon < 0 ? indent : indent + dash;
    const goesOn = () => i < lines.length && lines[i].indent > parent;
    if (/^[|>][-+\d]*$/.test(value)) {
      const content: string[] = [];
      while (goesOn()) content.push(lines[i++].text);
      text = `${text.slice(0, start)} ${JSON.stringify(content.join(value[0] === "|" ? "\n" : " "))}`;
    } else if (/^[[{"']/.test(value)) {
      const state = { quote: null, depth: 0 };
      for (let open = staysOpen(value, state); open && i < lines.length; i++) {
        text += ` ${lines[i].text}`;
        open = staysOpen(lines[i].text, state);
      }
    } else if (value && (dash > 0 || colon >= 0)) {
      while (goesOn() && findKeyColon(lines[i].text) < 0) text += ` ${lines[i++].text}`;
    }
    out.push({ indent, text });
  }
  return out;
}

export function parseYaml(source: string, asText = false): YamlValue {
  const rawLines: Line[] = [];
  for (const rawLine of source.split(/\r?\n/)) {
    const clean = stripComment(rawLine);
    const trimmed = clean.trimStart();
    if (!trimmed || trimmed === "---" || trimmed === "...") continue;
    const indent = clean.length - trimmed.length;
    rawLines.push({ indent, text: trimmed });
  }
  const lines = joinValues(rawLines);
  if (!lines.length) return {};

  let idx = 0;
  function parseBlock(minIndent: number): YamlValue {
    const first = lines[idx];
    if (!first || first.indent < minIndent) return null;
    const baseIndent = first.indent;
    if (minIndent > 0 && !/^-(?:\s|$)/.test(first.text) && (/^[[{]/.test(first.text) || findKeyColon(first.text) < 0)) {
      idx++;
      return parseScalar(first.text, asText); // a value below its key
    }

    if (first.text === "-" || first.text.startsWith("- ")) {
      const arr: YamlValue[] = [];
      while (idx < lines.length && lines[idx].indent === baseIndent && (lines[idx].text === "-" || lines[idx].text.startsWith("- "))) {
        const rest = lines[idx].text.slice(1).trim();
        const keyIndent = baseIndent + lines[idx].text.length - rest.length;
        idx++;
        if (!rest) {
          arr.push(idx < lines.length && lines[idx].indent > baseIndent ? parseBlock(baseIndent + 1) : null);
        } else {
          const colon = findKeyColon(rest);
          if (colon > 0 && !rest.startsWith("{") && !rest.startsWith("[")) {
            // Inline object item inside list (e.g. `- grapheme: a\n  phonemes: [a]`)
            const obj: Record<string, YamlValue> = {};
            const k = String(parseScalar(rest.slice(0, colon), asText));
            const vRaw = rest.slice(colon + 1).trim();
            // Without a value of its own, the key takes the lines below it, but not the next keys of the item.
            const next = lines[idx];
            const nested = next && (next.indent > keyIndent || (next.indent === keyIndent && /^-(?:\s|$)/.test(next.text)));
            obj[k] = vRaw ? parseScalar(vRaw, asText) : nested ? parseBlock(keyIndent) : null;
            if (idx < lines.length && lines[idx].indent > baseIndent) {
              const extra = parseBlock(baseIndent + 1);
              if (extra && typeof extra === "object" && !Array.isArray(extra)) Object.assign(obj, extra);
            }
            arr.push(obj);
          } else {
            arr.push(parseScalar(rest, asText));
          }
        }
      }
      return arr;
    }

    const obj: Record<string, YamlValue> = {};
    while (idx < lines.length && lines[idx].indent === baseIndent) {
      const line = lines[idx];
      if (line.text === "-" || line.text.startsWith("- ")) break;
      const colon = findKeyColon(line.text);
      if (colon < 0) {
        idx++;
        continue;
      }
      const key = String(parseScalar(line.text.slice(0, colon), asText));
      const rest = line.text.slice(colon + 1).trim();
      idx++;
      if (rest !== "") {
        obj[key] = parseScalar(rest, asText);
      } else if (idx < lines.length && lines[idx].indent > baseIndent) {
        obj[key] = parseBlock(baseIndent + 1);
      } else if (idx < lines.length && lines[idx].indent === baseIndent && (lines[idx].text === "-" || lines[idx].text.startsWith("- "))) {
        // YAML allows sequence items at the same indent as the mapping key.
        obj[key] = parseBlock(baseIndent);
      } else {
        obj[key] = null;
      }
    }
    return obj;
  }

  return parseBlock(0);
}
