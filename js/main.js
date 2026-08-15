/* ═══════════════════════════════════════════════════════════════════════
   Abyssal — page orchestration.
   Scroll drives the descent; everything else follows the active chapter.
   ═══════════════════════════════════════════════════════════════════════ */

import Abyss from './scene.js';

const root = document.documentElement;
const reduceQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
let reduced = reduceQuery.matches;

const clamp = (v, a = 0, b = 1) => (v < a ? a : v > b ? b : v);
const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0 || 1e-6));
  return t * t * (3 - 2 * t);
};

/* ── boot ──────────────────────────────────────────────────────────────── */

window.clearTimeout(window.__abyssalFallback);

const chapters = Array.from(document.querySelectorAll('.chapter'));
const fgLayers = new Map();
document.querySelectorAll('.fg').forEach((el) => fgLayers.set(el.dataset.fg, el));
const railItems = new Map();
document.querySelectorAll('[data-rail]').forEach((el) => railItems.set(el.dataset.rail, el));
const navLinks = new Map();
document.querySelectorAll('[data-nav]').forEach((el) => navLinks.set(el.dataset.nav, el));

const depthValue = document.getElementById('depth-value');
const pressureValue = document.getElementById('pressure-value');
const masthead = document.querySelector('.masthead');

/* ── heading reveal: a wave passing through the words ──────────────────── */

function splitHeading(el) {
  const source = el.textContent.replace(/\s+/g, ' ').trim();
  el.textContent = '';
  const words = source.split(' ');
  words.forEach((word, i) => {
    const outer = document.createElement('span');
    outer.className = 'word';
    const inner = document.createElement('span');
    inner.className = 'word__in';
    inner.textContent = word;
    // a sine ripple over a linear stagger reads as a swell, not a queue
    const d = i * 78 + Math.sin(i * 0.85) * 52 + 40;
    inner.style.setProperty('--d', `${Math.max(0, Math.round(d))}ms`);
    outer.appendChild(inner);
    el.appendChild(outer);
    if (i < words.length - 1) el.appendChild(document.createTextNode(' '));
  });
}

document.querySelectorAll('[data-split]').forEach(splitHeading);

document.querySelectorAll('[data-reveal-group]').forEach((group) => {
  Array.from(group.children).forEach((child, i) => {
    child.style.setProperty('--d', `${i * 110}ms`);
  });
});

/* ── reveal on approach ────────────────────────────────────────────────── */

const revealTargets = document.querySelectorAll('[data-reveal], [data-reveal-group], [data-split]');

if ('IntersectionObserver' in window) {
  const io = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add('is-in');
      io.unobserve(entry.target);
    }
  }, { rootMargin: '0px 0px -12% 0px', threshold: 0.12 });
  revealTargets.forEach((el) => io.observe(el));
} else {
  revealTargets.forEach((el) => el.classList.add('is-in'));
}

/* ── the environmental layer ───────────────────────────────────────────── */

let abyss = null;
const canvas = document.getElementById('abyss-canvas');

function bootScene() {
  try {
    abyss = new Abyss(canvas, { reducedMotion: reduced });
    abyss.setProgress(docProgress);
    abyss.start();
  } catch (err) {
    // A dead GPU context must never take the reading experience with it.
    console.warn('Abyssal: WebGL unavailable, falling back to the static gradient.', err);
    canvas.setAttribute('data-failed', 'true');
    abyss = null;
  }
}

if ('requestIdleCallback' in window) {
  window.requestIdleCallback(bootScene, { timeout: 900 });
} else {
  window.setTimeout(bootScene, 60);
}

document.addEventListener('visibilitychange', () => {
  if (!abyss) return;
  if (document.hidden) abyss.stop();
  else abyss.start();
});

/* ── scroll state ──────────────────────────────────────────────────────── */

let vh = window.innerHeight;
let docProgress = 0;
let activeChapter = '01';
let ticking = false;

function measure() {
  vh = window.innerHeight;
  update();
}

function update() {
  const scrollY = window.scrollY || window.pageYOffset;
  const max = Math.max(1, document.documentElement.scrollHeight - vh);
  docProgress = clamp(scrollY / max);

  if (abyss) abyss.setProgress(docProgress);

  // masthead veil once we are off the surface
  const veil = smoothstep(0, vh * 0.45, scrollY);
  masthead.style.setProperty('--mast-bg', veil.toFixed(3));

  let best = null;
  let bestScore = -Infinity;
  let depth = 0;

  for (const section of chapters) {
    const rect = section.getBoundingClientRect();
    const id = section.dataset.chapter;
    const height = rect.height || 1;

    // 0 as the section enters from below, 1 as it clears the top
    const sp = clamp((vh - rect.top) / (vh + height));

    // foreground: arrive, hold while the chapter is on stage, then hand off
    const layer = fgLayers.get(id);
    if (layer) {
      const arrive = smoothstep(0.03, 0.24, sp);
      const leave = smoothstep(0.70, 0.97, sp);
      const opacity = arrive * (1 - leave);
      layer.style.setProperty('--fg-o', opacity.toFixed(3));
      layer.style.setProperty('--fg-b', reduced ? '0px' : `${(leave * 16).toFixed(2)}px`);
      layer.style.setProperty('--fg-y', reduced ? '0px' : `${((sp - 0.5) * 54).toFixed(1)}px`);
      layer.style.visibility = opacity < 0.004 ? 'hidden' : 'visible';
    }

    // the chapter closest to the centre of the port owns the frame
    const centre = rect.top + height / 2;
    const score = -Math.abs(centre - vh / 2);
    if (score > bestScore) {
      bestScore = score;
      best = section;
      const from = parseFloat(section.dataset.depthFrom || '0');
      const to = parseFloat(section.dataset.depthTo || '0');
      // how far the reader has travelled through this chapter, so the
      // tracker reads 0 m at the surface and the floor depth at the end
      const inner = clamp(-rect.top / Math.max(1, height - vh));
      depth = from + (to - from) * inner;
    }
  }

  if (best && best.dataset.chapter !== activeChapter) {
    activeChapter = best.dataset.chapter;
    railItems.forEach((el, key) => {
      el.dataset.active = String(key === activeChapter);
      el.dataset.passed = String(Number(key) < Number(activeChapter));
    });
    navLinks.forEach((el, key) => {
      if (key === activeChapter) el.setAttribute('aria-current', 'true');
      else el.removeAttribute('aria-current');
    });
  }

  const d = Math.round(clamp(depth, 0, 4186));
  depthValue.textContent = String(d).padStart(4, '0');
  pressureValue.textContent = (0.101 + d * 0.01005).toFixed(2);

  ticking = false;
}

function onScroll() {
  if (ticking) return;
  ticking = true;
  requestAnimationFrame(update);
}

window.addEventListener('scroll', onScroll, { passive: true });
window.addEventListener('resize', measure, { passive: true });
window.addEventListener('orientationchange', measure, { passive: true });
update();

/* ── mobile navigation ─────────────────────────────────────────────────── */

const navToggle = document.querySelector('.nav-toggle');
const mobileNav = document.getElementById('mobile-nav');

function setNav(open) {
  navToggle.setAttribute('aria-expanded', String(open));
  mobileNav.hidden = !open;
  document.body.style.overflow = open ? 'hidden' : '';
  if (open) {
    const first = mobileNav.querySelector('a');
    if (first) first.focus({ preventScroll: true });
  }
}

navToggle.addEventListener('click', () => {
  setNav(navToggle.getAttribute('aria-expanded') !== 'true');
});

mobileNav.addEventListener('click', (e) => {
  if (e.target.closest('a')) {
    setNav(false);
    navToggle.focus({ preventScroll: true });
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && navToggle.getAttribute('aria-expanded') === 'true') {
    setNav(false);
    navToggle.focus({ preventScroll: true });
  }
});

/* ── dive footage toggles ──────────────────────────────────────────────── */

document.querySelectorAll('.play').forEach((btn) => {
  const frame = btn.closest('.card__frame');
  const label = btn.getAttribute('aria-label') || 'dive footage';
  const code = document.createElement('span');
  code.className = 'timecode';
  code.setAttribute('aria-hidden', 'true');
  frame.appendChild(code);

  let playing = false;
  let t0 = 0;
  let raf = 0;

  const tick = () => {
    const s = (performance.now() - t0) / 1000;
    const mm = String(Math.floor(s / 60)).padStart(2, '0');
    const ss = String(Math.floor(s % 60)).padStart(2, '0');
    const ff = String(Math.floor((s % 1) * 25)).padStart(2, '0');
    code.textContent = `REC ${mm}:${ss}:${ff}`;
    raf = requestAnimationFrame(tick);
  };

  btn.setAttribute('aria-pressed', 'false');
  btn.addEventListener('click', () => {
    playing = !playing;
    btn.dataset.playing = String(playing);
    btn.setAttribute('aria-pressed', String(playing));
    btn.setAttribute('aria-label', playing ? label.replace(/^Play/, 'Pause') : label);
    frame.dataset.playing = String(playing);
    if (playing) {
      t0 = performance.now();
      if (!reduced) tick();
      else code.textContent = 'REC 00:00:00';
    } else {
      cancelAnimationFrame(raf);
      code.textContent = '';
    }
  });
});

/* ── sonar cursor (fine pointers only) ─────────────────────────────────── */

const cursorEl = document.querySelector('.cursor');
const finePointer = window.matchMedia('(pointer: fine) and (hover: hover)');

function initCursor() {
  if (!finePointer.matches || reduced) return;
  let x = window.innerWidth / 2;
  let y = window.innerHeight / 2;
  let cx = x;
  let cy = y;
  let visible = false;
  let raf = 0;

  const render = () => {
    cx += (x - cx) * 0.22;
    cy += (y - cy) * 0.22;
    cursorEl.style.transform = `translate3d(${cx.toFixed(1)}px, ${cy.toFixed(1)}px, 0)`;
    raf = requestAnimationFrame(render);
  };

  window.addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse') return;
    x = e.clientX;
    y = e.clientY;
    if (!visible) {
      visible = true;
      cursorEl.dataset.visible = 'true';
      cx = x; cy = y;
      raf = requestAnimationFrame(render);
    }
    const hot = e.target instanceof Element && e.target.closest('a, button, [role="button"]');
    cursorEl.dataset.hot = String(!!hot);
  }, { passive: true });

  window.addEventListener('pointerdown', (e) => {
    if (e.pointerType !== 'mouse') return;
    cursorEl.dataset.ping = 'false';
    // force the ping animation to restart
    void cursorEl.offsetWidth;
    cursorEl.dataset.ping = 'true';
  }, { passive: true });

  document.addEventListener('pointerleave', () => {
    visible = false;
    cursorEl.dataset.visible = 'false';
    cancelAnimationFrame(raf);
  });
}

initCursor();

/* ── reduced-motion changes mid-session ────────────────────────────────── */

const onMotionChange = () => {
  reduced = reduceQuery.matches;
  if (abyss) {
    abyss.reduced = reduced;
    abyss.needsRender = true;
  }
  if (reduced) {
    cursorEl.dataset.visible = 'false';
    document.querySelectorAll('.fg').forEach((el) => {
      el.style.setProperty('--fg-b', '0px');
      el.style.setProperty('--fg-y', '0px');
    });
  }
  update();
};

if (typeof reduceQuery.addEventListener === 'function') {
  reduceQuery.addEventListener('change', onMotionChange);
} else if (typeof reduceQuery.addListener === 'function') {
  reduceQuery.addListener(onMotionChange);
}

/* ── anchor navigation keeps focus with the reader ─────────────────────── */

document.querySelectorAll('a[href^="#"]').forEach((link) => {
  link.addEventListener('click', (e) => {
    const id = link.getAttribute('href');
    if (!id || id === '#') return;
    const target = document.querySelector(id);
    if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
    // move focus without stealing the scroll animation
    window.setTimeout(() => {
      target.setAttribute('tabindex', '-1');
      target.focus({ preventScroll: true });
    }, reduced ? 0 : 700);
    if (history.replaceState) history.replaceState(null, '', id);
  });
});

root.classList.add('is-ready');
