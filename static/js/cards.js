// A run of flashcards. Missed cards come back a few cards later.
import { h, toast, plural, calm } from './lib.js';
import { chalk } from './chalk.js';

export function cardDeck(root, cards, { grade, hear, finish, label, step }) {
  const deck = [...cards], total = new Set(cards.map(c => c.id)).size;
  let flipped = false, knewCount = 0, missed = 0, busy = false, card, flash, actions;
  const side = (text, hint) => h('span', {}, h('span', { class: 'face' }, text), h('span', { class: 'hint' }, hint));
  function draw(focus) {
    flipped = false;
    if (!deck[0]) { root.replaceChildren(h('div', { class: 'finish' }, finish(knewCount, missed))); return; }
    const front = side(deck[0].front, label ? label(deck[0]) : 'Answer in your head, then turn it over'), back = side(deck[0].back, deck[0].front);
    back.setAttribute('aria-hidden', 'true');
    card = h('button', { class: 'card', onclick: flip }, front, back);
    flash = h('div', { class: `flash ${deck.length < 2 ? 'last' : ''}` }, card);
    actions = h('div', { class: 'row card-actions' });
    root.replaceChildren(h('p', { class: 'left' }, `${plural(deck.length, 'card')} left`), flash, actions);
    if (deck[0].front.length < 90) chalk(front.firstChild); // longer questions stay in type, which is easier to read
    buttons();
    if (focus) card.focus({ preventScroll: true });
  }
  function buttons() {
    actions.replaceChildren(...(flipped ? [h('button', { class: 'btn line', onclick: () => answer(false) }, 'Missed it'), h('button', { class: 'btn main', onclick: () => answer(true) }, 'Knew it'), hear?.(deck[0])].filter(Boolean)
      : [h('button', { class: 'btn main', onclick: flip }, 'Turn over')]));
  }
  function flip() {
    if (busy) return;
    flipped = !flipped;
    card.classList.toggle('back', flipped);
    card.firstChild.toggleAttribute('aria-hidden', flipped); card.lastChild.toggleAttribute('aria-hidden', !flipped);
    for (const s of card.children) if (s.hasAttribute('aria-hidden')) s.setAttribute('aria-hidden', 'true');
    buttons();
    card.focus({ preventScroll: true });
  }
  async function answer(knew) {
    if (busy) return;
    busy = true;
    const current = deck[0];
    try {
      await grade(current, knew);
      if (!calm()) { flash.classList.add(knew ? 'gone-right' : 'gone-left'); await new Promise(r => setTimeout(r, 340)); }
      deck.shift();
      if (knew) knewCount++; else { missed++; deck.splice(Math.min(3, deck.length), 0, current); }
      step?.(knewCount / Math.max(1, total), knew);
      draw(true);
    } catch (error) { toast(`That answer wasn’t saved. ${error.message}`); }
    finally { busy = false; }
  }
  draw();
  return { key(k) { if (flipped && k === '1') answer(false); if (flipped && k === '2') answer(true); } };
}
