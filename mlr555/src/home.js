// Course map: chapters -> parts -> sections, each opening the notes PDF at its page.
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const INTRO = {
  1: 'What an agent is, how to describe its environment, and how to turn a goal into a search problem.',
  2: 'BFS, UCS, DFS, IDS, greedy, A*, and local search when only the final state matters.',
  3: 'Variables, domains, constraints: backtracking, MRV, forward checking and AC-3.',
  4: 'Minimax, alpha-beta pruning, cut-offs and expectimax.',
  5: 'Probability, Naive Bayes, Bayesian networks, d-separation, exact and approximate inference.',
};
const pg = n => `pdf.html?doc=notes&page=${n}`;
async function main() {
  const course = await fetch('data/course.json').then(r => r.json());
  const parts = course.chapters.flatMap(c => c.parts);
  document.getElementById('stat').innerHTML = `<div><div class="big">${course.chapters.length}</div><div class="lab">chapters</div></div>
    <div><div class="big">${parts.length}</div><div class="lab">parts</div></div>
    <div><div class="big">${course.pages}</div><div class="lab">pages</div></div>
    <a class="btn pri" href="${pg(parts[0].page)}">Start with 1.1 ${esc(parts[0].title)} →</a>`;
  document.getElementById('journey').innerHTML = course.chapters.map(c => `<section class="chap">
    <div class="ck">Chapter ${c.n}</div><h2>${c.n} · ${esc(c.title)}</h2><p>${esc(INTRO[c.n] || '')}</p>
    <div class="pcards">${c.parts.map(p => `<div class="pcard">
        <div class="pk"><span>PART ${p.id}</span></div>
        <h3><a href="${pg(p.page)}">${esc(p.title)}</a></h3>
        <ul>${p.sections.map(s => `<li><a href="${pg(s.page)}"><span>${s.n}</span>${esc(s.title)}</a></li>`).join('')}</ul>
        <div class="pm"><a href="${pg(p.page)}">pp. ${p.page}–${p.end} →</a></div>
      </div>`).join('')}</div></section>`).join('');
}
main();
