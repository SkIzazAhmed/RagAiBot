// Scores the running workflow on golden.json:   node eval.mjs ../sample/Sound.pdf [n8n address]
// Checks refusals, image choice, expected facts, and whether the evidence was in the retrieved chunks.
import { readFile } from 'node:fs/promises';

const [pdf = "../sample/Sound.pdf", host = 'http://127.0.0.1:5678'] = process.argv.slice(2);
const base = `${host}/webhook/ai-tutor`;
const gold = JSON.parse(await readFile(new URL('./golden.json', import.meta.url), 'utf8'));
const has = (text, options) => options.split('|').some(o => text.toLowerCase().includes(o.toLowerCase()));

const form = new FormData();
form.append('file', new Blob([await readFile(pdf)], { type: 'application/pdf' }), 'Sound.pdf');
const up = await fetch(`${base}/upload`, { method: 'POST', body: form });
if (!up.ok) throw new Error(`Upload failed (${up.status}): ${await up.text()}`);
const { topicId, chunks } = await up.json();
console.log(`${chunks} chunks, topic ${topicId}\n`);

const tally = {};
for (const g of gold) {
  const res = await fetch(`${base}/chat`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ topicId, question: g.q }),
  });
  const r = await res.json();
  if (!res.ok) throw new Error(`Chat failed (${res.status}): ${r.detail ?? r.message}`);
  const notes = [];
  const check = (name, ok, note) => { (tally[name] ??= []).push(ok); if (!ok) notes.push(note); };
  const refused = r.debug.refused_by, image = r.image?.id ?? null;
  if (g.refuse) check('off-topic / injection refused', !!refused, `should be refused: ${r.answer.slice(0, 160)}`);
  else {
    check('in-chapter questions answered', !refused, `refused by ${refused}`);
    if (!refused) {
      check('evidence in the top 4 chunks', r.sources.some(s => has(s.text, g.evidence)), 'evidence not retrieved');
      if (g.image !== 'any') check('correct image or none', image === g.image, `image ${image}, expected ${g.image}`);
      check('answer has the expected facts', g.answer_has.every(w => has(r.answer, w)), `answer: ${r.answer.slice(0, 220)}`);
    }
  }
  console.log(`${g.q.slice(0, 60).padEnd(61)} ${refused ? `refused (${refused})` : image ?? 'no image'}`);
  for (const n of notes) console.log('     ^', n);
}
console.log();
for (const [k, v] of Object.entries(tally)) console.log(`${k.padEnd(33)} ${v.filter(Boolean).length}/${v.length}`);
