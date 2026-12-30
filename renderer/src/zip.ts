/** Streaming Blob-backed ZIP reader for OpenUtau DiffSinger voicebanks (.zip / .ouvb).
 *  Reads only EOCD + Central Directory upfront; individual entries are sliced & inflated on demand. */

export interface ZipEntry {
  path: string;
  rawPath: string;
  method: number;
  packed: number;
  size: number;
  localHeaderOffset: number;
}

async function inflateRaw(raw: Blob, expectedSize: number): Promise<Uint8Array> {
  const ds = new DecompressionStream("deflate-raw");
  const reader = raw.stream().pipeThrough(ds).getReader();
  const out = new Uint8Array(expectedSize);
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return at === expectedSize ? out : out.subarray(0, at);
    if (at + value.length > expectedSize) {
      await reader.cancel();
      throw new RangeError("ZIP entry expanded larger than declared size");
    }
    out.set(value, at);
    at += value.length;
  }
}

export class ZipArchive {
  readonly #blob: Blob;
  readonly #entries = new Map<string, ZipEntry>();
  readonly #lower = new Map<string, ZipEntry>();

  private constructor(blob: Blob, entries: ZipEntry[]) {
    this.#blob = blob;
    for (const e of entries) {
      this.#entries.set(e.path, e);
      this.#lower.set(e.path.toLowerCase(), e);
    }
  }

  static async open(blob: Blob): Promise<ZipArchive> {
    const bytes = async (from: number, to: number) =>
      new DataView(await blob.slice(from, to).arrayBuffer());
    const start = Math.max(0, blob.size - 65_557);
    const tail = await bytes(start, blob.size);
    let end = tail.byteLength - 22;
    while (end >= 0 && tail.getUint32(end, true) !== 0x06054b50) end--;
    if (end < 0) throw new TypeError("Archive is not a valid ZIP file");

    const count = tail.getUint16(end + 10, true);
    const cdSize = tail.getUint32(end + 12, true);
    const cdOffset = tail.getUint32(end + 16, true);
    if (cdOffset + cdSize > blob.size) throw new RangeError("ZIP central directory is truncated");

    const cd = await bytes(cdOffset, cdOffset + cdSize);
    const decoder = new TextDecoder("utf-8", { fatal: false });
    const rawEntries: ZipEntry[] = [];

    for (let i = 0, at = 0; i < count; i++) {
      if (at + 46 > cd.byteLength || cd.getUint32(at, true) !== 0x02014b50) {
        throw new TypeError("ZIP central directory entry is corrupted");
      }
      const flags = cd.getUint16(at + 8, true);
      const method = cd.getUint16(at + 10, true);
      const packed = cd.getUint32(at + 20, true);
      const size = cd.getUint32(at + 24, true);
      const nameLen = cd.getUint16(at + 28, true);
      const extraLen = cd.getUint16(at + 30, true);
      const commentLen = cd.getUint16(at + 32, true);
      const localHeaderOffset = cd.getUint32(at + 42, true);
      const rawPath = decoder
        .decode(new Uint8Array(cd.buffer, cd.byteOffset + at + 46, nameLen))
        .replaceAll("\\", "/")
        .replace(/^\/+/, "");
      at += 46 + nameLen + extraLen + commentLen;

      if (!rawPath || rawPath.endsWith("/") || rawPath.startsWith("__MACOSX/")) continue;
      if (flags & 1) throw new TypeError(`Encrypted ZIP entry is not supported: ${rawPath}`);
      if (method !== 0 && method !== 8) {
        throw new TypeError(`Unsupported ZIP compression method ${method} for ${rawPath}`);
      }
      rawEntries.push({ path: rawPath, rawPath, method, packed, size, localHeaderOffset });
    }

    // Strip a single common top-level directory if all entries share it (standard OpenUtau packaging).
    const roots = new Set(rawEntries.map((e) => (e.rawPath.includes("/") ? e.rawPath.split("/")[0] : "")));
    const singleRoot = roots.size === 1 ? [...roots][0] : "";
    const normalized = singleRoot
      ? rawEntries.map((e) => ({ ...e, path: e.rawPath.slice(singleRoot.length + 1) }))
      : rawEntries;

    return new ZipArchive(blob, normalized);
  }

  list(): ZipEntry[] {
    return [...this.#entries.values()];
  }

  find(path: string): ZipEntry | undefined {
    const clean = path.replaceAll("\\", "/").replace(/^\.\/+/, "").replace(/^\/+/, "");
    return this.#entries.get(clean) ?? this.#lower.get(clean.toLowerCase());
  }

  has(path: string): boolean {
    return this.find(path) !== undefined;
  }

  async readBytes(path: string): Promise<Uint8Array> {
    const entry = this.find(path);
    if (!entry) throw new Error(`Entry not found in archive: ${path}`);
    const head = new DataView(await this.#blob.slice(entry.localHeaderOffset, entry.localHeaderOffset + 30).arrayBuffer());
    if (head.byteLength < 30 || head.getUint32(0, true) !== 0x04034b50) {
      throw new TypeError(`Corrupted ZIP local header for ${entry.path}`);
    }
    const dataStart = entry.localHeaderOffset + 30 + head.getUint16(26, true) + head.getUint16(28, true);
    const slice = this.#blob.slice(dataStart, dataStart + entry.packed);
    if (entry.method === 0) return new Uint8Array(await slice.arrayBuffer());
    return inflateRaw(slice, entry.size);
  }

  async readText(path: string): Promise<string> {
    const bytes = await this.readBytes(path);
    // Strip UTF-8 BOM if present.
    const clean = bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf ? bytes.subarray(3) : bytes;
    return new TextDecoder("utf-8").decode(clean);
  }
}
