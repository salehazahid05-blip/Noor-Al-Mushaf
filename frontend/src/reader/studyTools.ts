import type { SurahSummary } from "../api/contracts.ts";

export const EDITION = "https://cdn.jsdelivr.net/npm/quran-json@3.1.2/dist";
export const HADITH = "https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions";
export const QARIS = { Alafasy_128kbps: "Mishary Rashid Alafasy", Husary_128kbps: "Mahmoud Khalil Al-Husary" };

export function recordingUrl(qari: keyof typeof QARIS, surah: number, ayah: number) {
  const pad = (n: number) => String(n).padStart(3, "0");
  return "https://everyayah.com/data/" + qari + "/" + pad(surah) + pad(ayah) + ".mp3";
}

export async function readJson(path: string, signal?: AbortSignal) {
  const r = await fetch(path, { signal, credentials: "omit", referrerPolicy: "no-referrer" });
  if (!r.ok) throw new Error("Could not retrieve this source");
  return r.json();
}

let names: Promise<unknown> | undefined;
type Chapter = { id: number; total_verses: number; name: string; transliteration: string };
export async function withNames(rows: SurahSummary[]): Promise<SurahSummary[]> {
  if (rows.length !== 114 || rows.every(s => s.name_arabic)) return rows;
  const key = "noor.chapterNames.3.1.2";
  if (!names) {
    try {
      const cached = localStorage.getItem(key);
      if (cached) names = Promise.resolve(JSON.parse(cached));
    } catch { /* Storage may be disabled. */ }
  }
  try {
    if (!names) {
      try {
        const local = await readJson("/api/v1/surahs", AbortSignal.timeout(2500));
        if (local.surahs?.length === 114 && rows.every((s,i) =>
          local.surahs[i].surah_number === s.surah_number &&
          local.surahs[i].ayah_count === s.ayah_count && local.surahs[i].name_arabic))
          return local.surahs;
      } catch { /* The bundled reader can also work without a backend. */ }
    }
    const chapters = await (names ??= readJson(EDITION + "/chapters/index.json", AbortSignal.timeout(4500))) as Chapter[];
    if (!Array.isArray(chapters) || chapters.length !== 114 || !rows.every((s,i) =>
        chapters[i].id === s.surah_number && chapters[i].total_verses === s.ayah_count &&
        typeof chapters[i].name === "string" && typeof chapters[i].transliteration === "string")) {
      names = undefined;
      try { localStorage.removeItem(key); } catch { /* Optional metadata cache. */ }
      return rows;
    }
    try { localStorage.setItem(key, JSON.stringify(chapters)); } catch { /* Labels still work in memory. */ }
    return rows.map((s,i) => ({ ...s, name_transliterated: chapters[i].transliteration, name_arabic: chapters[i].name }));
  } catch { names = undefined; return rows; }
}

const commands: Record<string,string> = {
  "چلاؤ": "play", "چلاو": "play", "تلاوت چلائیں": "play", "تلاوت سنائیں": "play",
  "روکو": "pause", "رک جائیں": "pause", "روکیں": "pause", "بند کرو":"pause",
  "اگلی آیت": "next", "پچھلی آیت": "previous", "دہرائیں": "repeat",
  "دوبارہ": "repeat", "دوبارہ سنائیں": "repeat", "آیت دہرائیں": "repeat",
  "سورہ فاتحہ": "surah:1", "سورۃ الفاتحہ": "surah:1", "سورہ اخلاص": "surah:112",
  "سورہ الناس": "surah:114", "سورہ فلق": "surah:113",
};
export function urduAction(input: string) {
  const s = input.normalize("NFC").toLowerCase().trim()
    .replace(/[\u064b-\u065f\u200c\u200d]/gu,"").replace(/ي/g,"ی").replace(/ك/g,"ک")
    .replace(/[۔؟!.,?،]+$/u,"").trim().replace(/\s+/g," ")
    .replace(/[۰-۹]/g, d => String(d.charCodeAt(0)-1776))
    .replace(/[٠-٩]/g, d => String(d.charCodeAt(0)-1632));
  if (/^(next|ag[lL]i|اگلی|اگلا|نیکسٹ) (ayat|ayah|aayat|آیت|ایت)( پر جائیں| چلائیں| سنائیں)?$/u.test(s)) return "next";
  if (/^(previous|pichli|پچھلی|پچھلا|گزشتہ|پہلی والی) (ayat|ayah|aayat|آیت|ایت)( پر جائیں| چلائیں| سنائیں)?$/u.test(s)) return "previous";
  if (/^(repeat|دوبارہ چلائیں|پھر سنائیں|دہراؤ|ریپیٹ)$/u.test(s)) return "repeat";
  if (/^(play|چلائیں|شروع کریں|پلے)$/u.test(s)) return "play";
  if (/^(pause|stop|بس|روک دو|رکیں)$/u.test(s)) return "pause";
  const number = /^(?:سورہ|سورۃ|سورت) (?:نمبر )?(\d{1,3})$/.exec(s);
  if (number && +number[1] >= 1 && +number[1] <= 114) return "surah:" + Number(number[1]);
  return Object.hasOwn(commands,s) ? commands[s] : null;
}
