// Past exams page: one card per exam, view in the site's PDF viewer or download, questions mapped to parts.
import { DOCS, EXAMS } from './docs.js';

const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
async function main() {
  const course = await fetch('data/course.json').then(r => r.json());
  const parts = Object.fromEntries(course.chapters.flatMap(c => c.parts).map(p => [p.id, p]));
  const dl = id => `<a class="btn" href="${DOCS[id].file}" download="${DOCS[id].file.split('/').pop()}">Download</a>`;
  document.getElementById('exams').innerHTML = EXAMS.map(e => `<section class="exam">
    <div class="ck">${esc(e.term)}</div>
    <h2>${esc(e.name)}</h2>
    <div class="ex-meta"><span>${esc(e.date)}</span><span>${esc(e.duration)}</span><span>${e.points} points</span><span>${e.questions.length} questions</span></div>
    <div class="ex-docs">
      <div class="ex-doc"><b>Exam paper</b><div class="ex-btns"><a class="btn pri" href="pdf.html?doc=${e.exam}">View</a>${dl(e.exam)}</div></div>
      <div class="ex-doc"><b>Worked solutions</b><div class="ex-btns"><a class="btn pri" href="pdf.html?doc=${e.solutions}">View</a>${dl(e.solutions)}</div>${e.solNote ? `<small>${esc(e.solNote)}</small>` : ''}</div>
    </div>
    <table class="ex-q"><thead><tr><th>Q</th><th>Topic</th><th>Points</th><th>In the notes</th></tr></thead><tbody>
      ${e.questions.map(q => `<tr><td>${q.q}</td><td>${esc(q.topic)}</td><td>${q.pts}</td><td>${q.parts.length ? q.parts.filter(id => parts[id]).map(id => `<a href="part.html?p=${id}">${id} ${esc(parts[id].title)}</a>`).join('') : '<span class="none">not covered in the notes yet</span>'}</td></tr>`).join('')}
    </tbody></table>
  </section>`).join('');
}
main();
