import assert from "node:assert/strict";
import {test} from "node:test";
import {urduAction, recordingUrl} from "./studyTools.ts";

test("zero-padded ayah audio follows the EveryAyah naming scheme", ()=>{
  assert.equal(recordingUrl("Alafasy_128kbps",1,1),"https://everyayah.com/data/Alafasy_128kbps/001001.mp3");
  assert.ok(recordingUrl("Husary_128kbps",2,255).endsWith("/002255.mp3"));
});
test("Urdu actions require a supported phrase or a valid Surah",()=>{
  assert.equal(urduAction("سورہ ۱۱۲"),"surah:112");
  assert.equal(urduAction("اگلی آیت"),"next");
  assert.equal(urduAction("دہرائیں"),"repeat");
  for(const bad of ["سورہ ۰","سورہ 115","نہ چلاؤ","constructor",""])assert.equal(urduAction(bad),null);
});

import {previewOffset} from "./wordGuide.ts";
import {indexText} from "./studyText.ts";

test("voice commands accept common English, Urdu and mixed dictation",()=>{
  for(const phrase of ["Next Ayat.", "next ayah", "اگلی آیت۔", "اگلی آیت پر جائیں", "نیکسٹ آیت","اگلی ایت","agli ayat"])
    assert.equal(urduAction(phrase),"next",phrase);
  assert.equal(urduAction("پچھلی آیت"),"previous");
  assert.equal(urduAction("do not play next ayat"),null);
  assert.equal(urduAction("اگلی آیت مت چلائیں"),null);
});
test("interim word boxes use a contiguous match at the current position",()=>{
  const words=["ٱلْأَوَّلُ","ثَانِي","ثَالِث"];
  assert.equal(previewOffset("الاول",words),0);
  assert.equal(previewOffset("صوت الاول ثاني",words),1);
  assert.equal(previewOffset("ثاني",words),null);
  assert.equal(previewOffset("الاول ثالث",words),null);
  assert.equal(previewOffset("",words),null);
  assert.equal(previewOffset("الاو",words),0);
  assert.equal(previewOffset("ا",words),null);
  assert.equal(previewOffset("ثا",words),null);
});
test("practice text refuses incomplete or out-of-order data",()=>{
  assert.throws(()=>indexText("1|1|a"),/Incomplete/);
  assert.throws(()=>indexText("1|2|b"),/order/);
  const raw=Array.from({length:114},(_,i)=>Array.from({length: i<80?55:54},(_,j)=>
    [i+1,j+1,"verbatim "+(j+1)].join("|")).join("\n")).join("\n");
  const result=indexText(raw);
  assert.equal(result.chapters.length,114);
  assert.equal(result.verses.size,6236);
  assert.equal(result.verses.get("9:24"),"verbatim 24");
});
