/** Limited to locally matching words or the beginning of the immediate next word. Never changes the tracker, scores, or saved position. */
function fold(word: string) {
  return word.normalize("NFC").replace(/[^\u0621-\u063a\u0641-\u064a\u0671]/gu, "")
    .replace(/[\u0622\u0623\u0625\u0671]/gu,"\u0627").replace(/\u0649/gu,"\u064a");
}

export function previewOffset(text: string, upcoming: string[]): number | null {
  const spoken = text.trim().split(/\s+/).slice(-6).map(fold).filter(Boolean);
  const expected = upcoming.map(fold);
  // Match the suffix of the revisable window, always anchored at the next word.
  for (let size = Math.min(spoken.length,expected.length); size > 0; size--) {
    const suffix = spoken.slice(-size);
    if (suffix[0].length >= 2 && suffix.every((token, i) => token === expected[i]))
      return size - 1;
  }
  // The first short chunk often contains only an onset. A prefix may indicate
  // the next word while listening, but cannot jump past it or confirm anything.
  const token = spoken.at(-1);
  if (token && token.length >= 2 && expected[0]?.startsWith(token)) return 0;
  return null;
}
