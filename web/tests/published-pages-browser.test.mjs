import {afterAll, beforeAll, expect, test} from 'bun:test';
import {copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {suiteBrowser} from '../../tools/browser/launch.mjs';
import {staticPublication} from '../serve/static-publication.mjs';
import {webPublisher} from './support/browser.mjs';

const root = resolve(import.meta.dir, '../..');
let browser, dir;

beforeAll(async () => {
  dir = mkdtempSync(join(tmpdir(), 'exact-published-pages-'));
  browser = await suiteBrowser();
});
afterAll(async () => {
  await browser?.close();
  if (dir) rmSync(dir, {recursive: true, force: true});
});

function publish(name, source, dev, flags = []) {
  const app = join(dir, name), out = join(app, dev ? 'development' : 'release');
  mkdirSync(app, {recursive: true});
  copyFileSync(join(root, 'apps/hello/app.json'), join(app, 'app.json'));
  writeFileSync(join(app, 'app.contract'), source);
  const build = Bun.spawnSync([webPublisher(process.env.EXACT_WEB_PUBLISHER), '--static-web', 'build', app,
    '--out', out, '--json', ...(dev ? ['--dev'] : []), ...flags], {cwd: root});
  expect(build.exitCode, build.stdout.toString() + build.stderr.toString()).toBe(0);
  writeFileSync(out + '.json', build.stdout);
  return out;
}

// Publishes `source` in both modes and runs `check` on the page at `path`, or on a blank page if
// `path` is null. A page may not report an error.
function published(title, name, source, path, check) {
  test(title, async () => {
    for (const dev of [false, true]) {
      const site = publish(name, source, dev);
      const server = Bun.serve({hostname: '127.0.0.1', port: 0, async fetch(request) {
        const {pathname} = new URL(request.url);
        const file = Bun.file(join(site, /\.\w+$/.test(pathname) ? pathname : join(pathname, 'index.html')));
        return await file.exists() ? new Response(file) : new Response(null, {status: 404});
      }});
      const context = await browser.newContext(), page = await context.newPage(), errors = [];
      page.setDefaultTimeout(5000);
      page.on('pageerror', error => errors.push(error.message));
      try {
        if (path) await page.goto(new URL(path, server.url).href);
        await check(page, dev ? 'development' : 'release', server.url.href);
        expect(errors).toEqual([]);
      } finally {
        await context.close();
        server.stop(true);
      }
    }
  }, 120000);
}

const text = (page, id) => page.getByTestId(id).textContent();
const press = (page, name) => page.getByRole('button', {name, exact: true}).click();
const heading = (page, name) => page.getByRole('heading', {name, exact: true}).waitFor();
const rows = page => page.getByTestId('row').allTextContents();

// A release gives a route its own file only when that saves enough.
const prose = Array.from({length: 45}, (_, i) =>
  `        text "Paragraph ${i}, long enough for a route to get a file of its own."`).join('\n');
const sections = (shared, second) => `
component App:
  state count = 0
  action next:
    count = count + 1
  action follow(url: string):
    nav = go(nav, url)
  view:
    column navigationKey=\`\${top(nav).id}\` navigate=follow:
${shared}
      if top(nav).name == "home":
        h1 "Home"
        link "Second" href="/second"
        button "Next" press=next
        text \`\${count}\` testId="count"
${prose}
      if top(nav).name == "second":
        h1 "Second"
        link "Home" href="/"
        button "Next" press=next
${second}
${prose}
`;
const requested = `routes nav:
  home "/"
  second "/second" render=request
  notfound render=build
`;
const depth = '      text `Depth ${depth(nav)}`';
const repeated = `        for i in range(3) key=i:
          text \`\${count}\` testId="row"`;

const boxed = `        column:\n${repeated.replaceAll(/^/gm, '  ')}`;
const tabbed = routes => routes.replace('home', 'tab home').replace('second', 'tab second');
const doubled = source => source.replace('  action next', '  derive double = count * 2\n  action next');
const mark = `component Mark(words: string):
  view:
    text words testId="row"
`;
for (const [what, name, source, before, after] of [
  ['a loop', 'request-loop', requested + sections(depth, boxed), ['0', '0', '0'], ['1', '1', '1']],
  ['tabs', 'request-tabs', doubled(tabbed(requested) + sections(depth, '        text `${double}` testId="row"')),
    ['0'], ['2']],
  ['a component', 'request-component', requested + sections(depth,
    '        Mark(words="still")\n        Mark(words=`${count}`)') + mark, ['still', '0'], ['still', '1']],
]) published(`a link shows its page on a site with a request-rendered route, a depth and ${what}`,
  name, source, '/',
  async page => {
    await page.getByRole('link', {name: 'Second'}).click();
    await heading(page, 'Second');
    expect(await rows(page)).toEqual(before);
    await page.getByRole('button', {name: 'Next'}).click();
    expect(await rows(page)).toEqual(after);
    await page.getByRole('link', {name: 'Home'}).click();
    await heading(page, 'Home');
    expect(new URL(page.url()).pathname).toBe('/');
  });

published('typed text stays in its component when the one before it goes',
  'typed-components', tabbed(requested).replace(' render=request', '') + sections('', `${boxed}
        if count == 0:
          Entry()
        Entry()`) + `component Entry():
  view:
    column:
      input aria-label="Entry"
`, '/second',
  async page => {
    const fields = page.getByRole('textbox');
    await fields.nth(0).fill('first');
    await fields.nth(1).fill('second');
    await page.getByRole('button', {name: 'Next'}).click();
    expect(await rows(page)).toEqual(['1', '1', '1']);
    expect(await fields.evaluateAll(nodes => nodes.map(node => node.value))).toEqual(['second']);
  });

// The compiler inlines a component with one use.
const still = `component Still():
  view:
    text "beside" testId="row"
`;
published('a loop over fixed values keeps the components beside its text',
  'tab-loop', tabbed(requested).replace(' render=request', '') + sections(`      column:
        for i in range(3) key=i:
          text \`\${count}\` testId="row"
          Still()
          Still()`, '') + still, '/',
  async page => {
    await page.getByRole('button', {name: 'Next'}).click();
    await page.getByTestId('count').filter({hasText: '1'}).waitFor();
    expect(await rows(page)).toEqual(Array(3).fill(['1', 'beside', 'beside']).flat());
  });

published('loops on a site with tabs keep one selected row and the components after them',
  'tab-selection', tabbed(requested).replace(' render=request', '') + sections(`      column:
        for i in range(size) key=i:
          text (count == i ? "Selected" : "Other") testId="choice"
      column:
        for i in range(size) key=i:
          text (count == i ? "Selected" : "Other")
        Still()
        Still()`, '').replace('  action next', '  state size = 5\n  action next') + still, '/',
  async page => {
    const selected = async () => (await page.getByTestId('choice').allTextContents())
      .flatMap((text, i) => text === 'Selected' ? [i] : []);
    expect(await rows(page)).toEqual(['beside', 'beside']);
    for (const [i, name] of ['Second', 'Home', null].entries()) {
      await page.getByRole('button', {name: 'Next'}).click();
      expect(await selected()).toEqual([i + 1]);
      if (!name) break;
      await page.getByRole('link', {name}).click();
      await heading(page, name);
    }
  });

published('a press stays on the page that a link from a request-rendered route opened',
  'request-return', requested + sections('', repeated), '/second',
  async page => {
    await page.getByRole('link', {name: 'Home'}).click();
    await heading(page, 'Home');
    const entries = await page.evaluate(() => history.length);
    await page.getByRole('button', {name: 'Next'}).click();
    await page.waitForFunction(() => document.querySelector('[data-testid=count]')?.textContent === '1');
    expect(new URL(page.url()).pathname).toBe('/');
    expect(await page.evaluate(() => history.length)).toBe(entries);
  });

published('keyed rows that read the address appear once',
  'address-rows', `routes nav:
  home "/" render=build
  item "/item/:id" render=build pages=["p1", "p2"]
component App:
  view:
    column:
      for i in [1, 2, 3] key=i:
        text top(nav).url testId="row" opacity=(top(nav).fragment == "dim" ? 0.5 : 1)
        Mark(words=top(nav).fragment)
        Mark(words="still")
      box overflow="hidden" height=20 scrollTop=10:
        text "A box that opens scrolled" height=80
component Mark(words: string):
  view:
    text words testId="mark"
`, '/item/p1',
  async (page, mode) => {
    const opacity = () => page.getByTestId('row')
      .evaluateAll(nodes => nodes.map(node => getComputedStyle(node).opacity));
    expect(await rows(page)).toEqual(['/item/p1', '/item/p1', '/item/p1']);
    if (mode === 'development') return; // Its session does not follow a new fragment.
    await page.evaluate(() => new Promise(done => {
      addEventListener('hashchange', done, {once: true});
      location.hash = 'dim';
    }));
    expect(await opacity()).toEqual(['0.5', '0.5', '0.5']);
    expect(await rows(page)).toEqual(['/item/p1', '/item/p1', '/item/p1']);
    expect(await page.getByTestId('mark').allTextContents())
      .toEqual(['dim', 'still', 'dim', 'still', 'dim', 'still']);
  });

published('a component that a condition removes starts afresh when it returns',
  'fresh-component', `component App:
  state shown = true
  action toggle:
    shown = !shown
  view:
    column:
      button "Toggle" press=toggle
      if shown:
        Counter()

component Counter:
  state count = 0
  action add:
    count = count + 1
  view:
    column:
      button "Add" press=add
      text \`\${count}\` testId="count"
`, '/',
  async page => {
    await press(page, 'Add');
    expect(await text(page, 'count')).toBe('1');
    await press(page, 'Toggle');
    await page.getByTestId('count').waitFor({state: 'detached'});
    await press(page, 'Toggle');
    expect(await text(page, 'count')).toBe('0');
  });

published('a text in a grouped list with a changing role follows its state',
  'grouped-text', `component App:
  state word = "a"
  state on = false
  action next:
    word = word + "b"
  action turn:
    on = !on
  view:
    column:
      for w in ["p", "q"] key=w:
        text word
      list listStyle="plain" role=(on ? "list" : "group"):
        section:
          text word testId="grouped"
          text "Other"
      button "Next" press=next
      button "Turn" press=turn
`, '/',
  async page => {
    await press(page, 'Next');
    expect(await text(page, 'grouped')).toBe('ab');
    await press(page, 'Turn');
    await press(page, 'Next');
    expect(await text(page, 'grouped')).toBe('abb');
  });

test('a moved row keeps the focus in a fragment, also in a shadow root', async () => {
  const source = `component App:
  state flipped = false
  action swap(key: string):
    flipped = !flipped
  view:
    column:
      for name in (flipped ? ["b", "a", "c"] : ["a", "b", "c"]) key=name:
        input aria-label=name keydown=swap
`;
  for (const dev of [false, true]) {
    const site = publish('moved-row', source, dev, ['--fragment', 'mount']);
    const html = await Bun.file(join(site, 'index.html')).text();
    for (const mount of [html, `<template shadowrootmode="open">${html}</template>`]) {
      const page = await browser.newPage();
      try {
        await page.setContent(`<!doctype html><div id="mount">${mount}</div>`);
        const field = page.getByRole('textbox', {name: 'b', exact: true});
        await field.focus();
        await page.keyboard.press('x');
        await page.waitForFunction(() => {
          const host = document.getElementById('mount');
          return (host.shadowRoot ?? host).querySelector('input').ariaLabel === 'b';
        });
        expect(await field.evaluate(node => node.getRootNode().activeElement === node)).toBe(true);
      } finally {
        await page.close();
      }
    }
  }
}, 120000);

published('a tab that opened the site keeps the label of its button',
  'returning-tab', doubled(tabbed(requested).replace(' render=request', '')
    + sections('', '        text `${double}` testId="row"')), '/',
  async page => {
    await page.getByRole('link', {name: 'Second'}).click();
    await heading(page, 'Second');
    await page.getByRole('link', {name: 'Home'}).click();
    await heading(page, 'Home');
    await page.getByRole('button', {name: 'Next', exact: true}).click();
    await page.getByRole('link', {name: 'Second'}).click();
    await heading(page, 'Second');
    expect(await rows(page)).toEqual(['2']);
  });

published('typed text in a component that two pages share stays after a link when a page shows its fragment',
  'shared-entry', requested.replace(' render=request', '') + sections(`      text top(nav).fragment
      Entry(label="One")
      Entry(label="Two")`, '') + `component Entry(label: string):
  view:
    column:
      text label
      input aria-label=label
`, '/',
  async page => {
    const fields = page.getByRole('textbox');
    await fields.nth(0).fill('first');
    await fields.nth(1).fill('second');
    for (const name of ['Second', 'Home']) {
      await page.getByRole('link', {name}).click();
      await heading(page, name);
      expect(await fields.evaluateAll(nodes => nodes.map(node => node.value)))
        .toEqual(['first', 'second']);
    }
  });

const opened = (page, id) => page.getByTestId(id)
  .evaluate(node => node.matches(':popover-open'));

published('Tab closes a menu that was opened before the script arrived',
  'early-menu', `component App:
  state count = 0
  action pick:
    count = count + 1
  view:
    column:
      button "Menu" popovertarget="menu"
      column id="more" popover="auto" role="menu" aria-label="More" testId="more":
        button "Three" role="menuitem" press=pick
      column id="menu" popover="auto" role="menu" aria-label="Menu" testId="menu":
        button "One" role="menuitem" press=pick
        button "More" role="menuitem" popovertarget="more"
      button "After" press=pick
`, null,
  async (page, mode, url) => {
    const html = await (await fetch(url)).text();
    const at = html.lastIndexOf('<script', html.indexOf("addEventListener('beforetoggle'"));
    expect(at).toBeGreaterThan(0);
    for (const early of [false, true]) {
      // The rest of the document arrives once the menu is open.
      let rest;
      const server = Bun.serve({hostname: '127.0.0.1', port: 0, fetch: () => new Response(
        new ReadableStream({async start(stream) {
          const send = part => stream.enqueue(new TextEncoder().encode(part));
          send(html.slice(0, at) + ' '.repeat(4096));
          if (early) await new Promise(done => { rest = done; });
          send(html.slice(at));
          stream.close();
        }}), {headers: {'content-type': 'text/html'}})});
      try {
        await page.goto(server.url.href, {waitUntil: early ? 'commit' : 'load'});
        await press(page, 'Menu');
        await page.getByRole('menuitem', {name: 'More'}).click();
        rest?.();
        await page.waitForLoadState('load');
        // The inner menu comes first in the document.
        await page.waitForFunction(() =>
          document.querySelector('[data-testid=more] [role=menuitem]').tabIndex === 0);
        await page.getByRole('menuitem', {name: 'More'}).focus();
        await page.keyboard.press('Tab');
        expect([await opened(page, 'menu'), await opened(page, 'more')]).toEqual([true, true]);
        await page.getByRole('menuitem', {name: 'One'}).focus();
        await page.keyboard.press('Shift+Tab');
        expect(await opened(page, 'menu'), early ? 'early' : 'late').toBe(false);
      } finally {
        server.stop(true);
      }
    }
  });

published('a press changes a symbol and its name',
  'changing-symbol', `component App:
  state on = false
  action toggle:
    on = !on
  view:
    column:
      button "Toggle" press=toggle
      image (on ? "symbol:more" : "symbol:add") alt=(on ? "More" : "Add") testId="symbol"
`, '/',
  async page => {
    const drawn = () => page.getByTestId('symbol').innerHTML();
    const before = await drawn();
    await press(page, 'Toggle');
    await page.getByRole('img', {name: 'More', exact: true}).waitFor();
    expect(await drawn()).not.toBe(before);
    await press(page, 'Toggle');
    await page.getByRole('img', {name: 'Add', exact: true}).waitFor();
    expect(await drawn()).toBe(before);
  });

published('a page without routes changes the names and states of its controls',
  'changing-attributes', `component App:
  state open = false
  action toggle:
    open = !open
  view:
    column:
      button press=toggle aria-label=(open ? "Hide" : "Show") aria-expanded=open title=(open ? "Less" : "More"):
        image "symbol:add" alt=""
      button "Save" press=toggle disabled=!open
      input aria-label="Name" placeholder=(open ? "Full name" : "Name")
      row aria-hidden=!open:
        button "Inside" press=toggle
`, '/',
  async page => {
    const seen = async name => {
      const toggle = page.getByRole('button', {name, exact: true});
      return [await toggle.getAttribute('aria-expanded'), await toggle.getAttribute('title'),
        await page.getByRole('button', {name: 'Save'}).isDisabled(),
        await page.getByRole('textbox').getAttribute('placeholder'),
        await page.getByRole('button', {name: 'Inside'}).count()];
    };
    expect(await seen('Show')).toEqual(['false', 'More', true, 'Name', 0]);
    await press(page, 'Show');
    expect(await seen('Hide')).toEqual(['true', 'Less', false, 'Full name', 1]);
    await press(page, 'Save');
    expect(await seen('Show')).toEqual(['false', 'More', true, 'Name', 0]);
  });

published('a loop over fixed values takes a press in each row',
  'fixed-loop', `component App:
  state chosen = 1
  action choose(n: number):
    chosen = n
  view:
    column:
      for n in [1, 2, 3] key=n:
        button \`Item \${n}\` press=choose(n) aria-pressed=(chosen == n)
      text \`\${chosen}\` testId="chosen"
`, '/',
  async page => {
    await press(page, 'Item 3');
    expect(await text(page, 'chosen')).toBe('3');
    expect(await page.getByRole('button', {pressed: true}).allTextContents()).toEqual(['Item 3']);
  });

published('a virtualized list shows a text that its rows share, and keeps their icons',
  'shared-row-text', `component App:
  state word = "a"
  action next:
    word = word + "b"
  view:
    column:
      list virtualized=true height=360 estimated-item-height=36 testId="list":
        for i in range(200) key=i:
          row height=36:
            text \`\${i}\` testId="number"
            text word testId="word"
            image "symbol:add" alt="" testId="icon"
      button "Next" press=next
`, '/',
  async page => {
    const words = async () => [...new Set(await page.getByTestId('word').allTextContents())];
    expect(await words()).toEqual(['a']);
    await press(page, 'Next');
    expect(await words()).toEqual(['ab']);
    await page.getByTestId('list').evaluate(node => { node.scrollTop = 3600; });
    await page.getByTestId('number').filter({hasText: /^105$/}).waitFor();
    expect(await words()).toEqual(['ab']);
    const empty = nodes => nodes.filter(node => !node.childElementCount).length;
    expect(await page.getByTestId('icon').evaluateAll(empty)).toBe(0);
    await press(page, 'Next');
    expect(await words()).toEqual(['abb']);
  });

published('a link keeps a fragment that arrives through a prop',
  'prop-fragment', `routes nav:
  home "/"
  item "/items/:id"
  notfound render=build

component App:
  view:
    column:
      Go(to="/items/3#top", label="Three")
      Go(to="/items/4#end", label="Four")
      text top(nav).url testId="address"

component Go(to: string, label: string):
  view:
    link label href=to
`, '/',
  async page => {
    expect(await page.getByRole('link').evaluateAll(nodes => nodes.map(node => node.getAttribute('href'))))
      .toEqual(['/items/3#top', '/items/4#end']);
    await page.getByRole('link', {name: 'Three'}).click();
    await page.waitForFunction(() => document.querySelector('[data-testid=address]')?.textContent === '/items/3');
    expect(new URL(page.url()).hash).toBe('#top');
  });

test('a site of fixed pages answers its redirects and keeps its other addresses', async () => {
  const source = `routes nav:
  home "/" render=build:
    guide "/guide" render=build
    article "/articles/:slug" render=build pages=["intro"]
  redirect "/old" -> guide
  redirect "/posts/:slug" -> article
  notfound render=build

component App:
  view:
    text top(nav).name
`;
  for (const dev of [false, true]) {
    const answer = staticPublication(publish('fixed-redirects', source, dev));
    const seen = [];
    for (const target of ['/old?from=x', '/posts/intro?from=x', '/guide', '/guide/', '/guide/index.html',
      '/articles/intro?from=x', '/articles/other']) {
      const {status, redirect, found} = await answer(target);
      seen.push([status, redirect ?? found.route]);
    }
    expect(seen).toEqual([
      [302, '/guide?from=x'], [302, '/articles/intro?from=x'], [200, '/guide/index.html'],
      [200, '/guide/index.html'], [200, '/guide/index.html'], [200, '/articles/intro/index.html'],
      [404, '/404.html'],
    ]);
  }
}, 120000);

const marked = (routes, link, value = 'top(nav).fragment') => `routes nav:
  home "/"${routes}
  notfound render=build

component App:
  view:
    column:
      Mark(words=${value})
      Mark(words="fixed")
${link}
component Mark(words: string):
  view:
    text words testId="mark"
`;
const marks = words => page => page.waitForFunction(words =>
  [...document.querySelectorAll('[data-testid=mark]')].map(node => node.textContent).join() === words, words);

published('a component shows the fragment of the address', 'shown-fragment',
  marked(' render=build', ''), '/#part', marks('part,fixed'));

published('a component shows the fragment beside a page that a server renders', 'shown-fragment-request',
  marked(' render=build\n  other "/other" render=request', '      link "Other" href="/other"\n'),
  '/#part', marks('part,fixed'));

published('a component shows a query value', 'shown-query',
  marked(' ?word: string = "none" render=build', '', 'searchParam(top(nav), "word")'),
  '/?word=part', marks('part,fixed'));

published('a component follows a press on a page that a server renders', 'opened-request',
  requested + sections('', `        text \`\${count}\` testId="row"
        Mark(words=\`\${count}\`)
        Mark(words="still")`) + mark, '/second',
  async page => {
    await page.getByRole('button', {name: 'Next'}).click();
    await page.getByTestId('row').filter({hasText: '1'}).first().waitFor();
    expect(await rows(page)).toEqual(['1', '1', 'still']);
  });
