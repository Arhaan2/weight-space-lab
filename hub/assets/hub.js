/* All research links and project pages also work as ordinary static documents. */
(() => {
  'use strict';

  const select = (node, selector) => node.querySelector(selector);

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(className, text) {
    const node = element('button', className, text);
    node.type = 'button';
    return node;
  }

  function link(className, text, href) {
    const node = element('a', className, text);
    node.href = href;
    return node;
  }

  function setupNavigation() {
    const header = select(document, '.masthead');
    const nav = header && select(header, '.site-nav');
    if (!nav) return;
    nav.id ||= 'site-navigation';
    const toggle = button('nav-toggle', 'Menu');
    toggle.setAttribute('aria-controls', nav.id);
    const mark = element('span', 'nav-toggle-mark');
    mark.setAttribute('aria-hidden', 'true');
    toggle.append(mark);
    nav.before(toggle);
    const phone = matchMedia('(max-width: 760px)');

    function close() {
      toggle.setAttribute('aria-expanded', 'false');
      nav.hidden = phone.matches;
    }

    toggle.addEventListener('click', () => {
      const open = toggle.getAttribute('aria-expanded') !== 'true';
      toggle.setAttribute('aria-expanded', String(open));
      nav.hidden = !open;
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
        close();
        toggle.focus();
      }
    });
    document.addEventListener('pointerdown', event => {
      if (!header.contains(event.target)) close();
    });
    header.addEventListener('focusout', event => {
      if (event.relatedTarget && !header.contains(event.relatedTarget)) close();
    });
    phone.addEventListener('change', close);
    window.addEventListener('pageshow', close);
    close();
  }

  const fields = [
    ['area', 'Research area', p => p.areas],
    ['kind', 'Artifact kind', p => [p.kind]],
    ['stage', 'Stage', p => [p.stage]],
    ['contributor', 'Contributor', p => p.contributors.map(c => c.name)],
    ['relationship', 'Relationship to the lab', p => [p.relationship]]
  ];
  const themes = ['Learning and reasoning', 'Agents and evaluation', 'Embodied systems',
    'Computing and infrastructure', 'Formal methods', 'Applied studies'];
  const plural = (count, word) => count + ' ' + word + (count === 1 ? '' : 's');
  const sentenceCase = value => value.charAt(0).toUpperCase() + value.slice(1);
  const normalize = value => value.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
  const unique = items => [...new Set(items.filter(Boolean))].sort((a,b) => a.localeCompare(b));

  function setupExplorer(root) {
    const source = select(root, '[data-projects]');
    const controls = select(root, '[data-controls]');
    const map = select(root, '[data-map]');
    if (!source || !controls || !map) return;
    const projects = JSON.parse(source.textContent);
    if (!Array.isArray(projects) || !projects.length) return;

    const home = root.dataset.explorer === 'home';
    const bySlug = new Map(projects.map(p => [p.slug, p]));
    const index = projects.map(p => ({
      project: p,
      text: normalize([p.title, p.summary, p.question, ...(p.tags || []),
        ...fields.flatMap(([, , values]) => values(p))].filter(Boolean).join(' '))
    }));
    const values = Object.fromEntries(fields.map(([key,,get]) => [key, unique(projects.flatMap(get))]));
    const areas = [...themes.filter(t => values.area.includes(t)),
      ...values.area.filter(t => !themes.includes(t))];
    const defaultView = home ? 'map' : 'list';
    const owned = ['q', ...fields.map(([key]) => key), 'view', 'project'];
    const inputs = new Map();
    let editing = false;
    let state = {};

    function readState() {
      const params = new URL(location.href).searchParams;
      const next = {q: params.get('q') || '', view: params.get('view') || defaultView,
        project: params.get('project') || ''};
      if (!['list','map'].includes(next.view)) next.view = defaultView;
      if (!bySlug.has(next.project)) next.project = '';
      for (const [key] of fields) {
        next[key] = values[key].includes(params.get(key)) ? params.get(key) : '';
      }
      return next;
    }

    function update(changes, replace = false) {
      state = {...state, ...changes};
      const url = new URL(location.href);
      for (const key of owned) {
        if (state[key] && !(key === 'view' && state[key] === defaultView)) {
          url.searchParams.set(key, state[key]);
        } else {
          url.searchParams.delete(key);
        }
      }
      if (url.href !== location.href) history[replace ? 'replaceState' : 'pushState'](null, '', url);
      render();
    }

    const toolbar = element('div', 'explorer-toolbar');
    const views = element('div', 'view-switch');
    views.setAttribute('role', 'group');
    views.setAttribute('aria-label', 'Research view');
    const viewButtons = new Map(['list', 'map'].map(view => {
      const btn = button('view-' + view, sentenceCase(view));
      btn.addEventListener('click', () => { editing = false; update({view}); });
      views.append(btn);
      return [view, btn];
    }));
    const count = element('p', 'explorer-count');
    count.setAttribute('role', 'status');

    if (!home) {
      const searchLabel = element('label', 'search-box');
      searchLabel.append(element('span', 'sr-only', 'Search the research catalog'));
      const input = element('input');
      input.type = 'search';
      input.name = 'q';
      input.placeholder = 'Search projects, people, or topics';
      input.addEventListener('input', () => {
        update({q: input.value, project: ''}, editing);
        editing = true;
      });
      input.addEventListener('blur', () => { editing = false; });
      searchLabel.append(input);
      inputs.set('q', input);
      toolbar.append(searchLabel);
    } else {
      toolbar.append(count);
    }
    toolbar.append(views);
    controls.append(toolbar);

    const reset = button('reset-control', 'Reset');
    reset.setAttribute('aria-label', 'Reset research filters and selection');
    reset.addEventListener('click', () => {
      editing = false;
      update(Object.fromEntries(owned.filter(k => k !== 'view').map(key => [key, ''])));
    });
    if (!home) {
      const filters = element('details', 'filter-panel');
      filters.open = !matchMedia('(max-width: 760px)').matches;
      const summary = element('summary', '', 'Filters');
      const activeCount = element('span', 'filter-count');
      summary.append(activeCount);
      const grid = element('div', 'filter-grid');
      for (const [key, label] of fields) {
        const field = element('label', 'filter-field');
        const input = element('select');
        input.name = key;
        input.append(new Option('All', ''));
        for (const value of values[key]) input.append(new Option(sentenceCase(value), value));
        input.addEventListener('change', () => {
          editing = false;
          update({[key]: input.value, project: ''});
        });
        inputs.set(key, input);
        field.append(element('span', '', label), input);
        grid.append(field);
      }
      filters.append(summary, grid);
      const results = element('div', 'results-line');
      results.append(count, reset);
      controls.append(filters, results);
    } else {
      toolbar.append(reset);
    }

    let list = select(root, '[data-list]');
    if (!list) {
      list = element('div', 'catalog-list');
      list.dataset.list = '';
      for (const p of projects) {
        const row = element('article', 'catalog-row');
        row.dataset.slug = p.slug;
        const title = element('h3');
        title.append(link('', p.title, p.href));
        const body = element('div');
        body.append(title, element('p', '', p.question));
        row.append(element('span', 'row-kind', sentenceCase(p.kind)), body,
          element('span', 'row-meta', sentenceCase(p.stage)));
        list.append(row);
      }
      map.after(list);
    }

    const atlas = element('div', 'atlas');
    const field = element('div', 'atlas-field');
    const heading = element('div', 'atlas-heading');
    heading.append(element('h3', '', 'Theme map'), element('span', '', plural(areas.length, 'theme')));
    const lanes = element('div', 'atlas-lanes');
    lanes.style.setProperty('--project-count', projects.length);
    const columns = new Map(projects.map((p, i) => [p.slug, i + 1]));
    const groups = [];
    const nodes = [];

    for (const area of areas) {
      const members = projects.filter(p => p.areas.includes(area));
      const lane = element('div', 'atlas-lane');
      const theme = button('atlas-theme', area);
      theme.setAttribute('aria-label', 'Filter by ' + area);
      theme.addEventListener('click', () => {
        editing = false;
        update({area: state.area === area ? '' : area, project: ''});
      });
      const total = element('span', 'theme-size', plural(members.length, 'project'));
      theme.append(total);
      lane.append(theme);
      const track = element('div', 'atlas-track');
      for (const p of members) {
        const point = button('atlas-point');
        point.setAttribute('aria-label', p.title + ' in ' + area);
        point.dataset.title = p.title;
        point.style.gridColumn = columns.get(p.slug);
        point.append(element('span', 'point-label', p.title));
        point.addEventListener('click', () => {
          update({project: p.slug});
          if (matchMedia('(max-width: 760px)').matches) {
            const heading = select(preview, 'h3');
            heading.tabIndex = -1;
            heading.focus({preventScroll: true});
            inspector.scrollIntoView({block: 'nearest'});
          }
        });
        track.append(point);
        nodes.push({point, slug: p.slug});
      }
      lane.append(track);
      lanes.append(lane);
      groups.push({lane, theme, area});
    }
    const picker = element('label', 'atlas-picker');
    const pick = element('select');
    pick.addEventListener('change', () => update({project: pick.value}));
    picker.append(element('span', '', 'Inspect a project'), pick);
    const explanation = element('p', 'atlas-key',
      'Each point is a project. A project can appear in more than one theme.');
    field.append(heading, lanes, explanation);
    const inspector = element('div', 'atlas-inspector');
    const preview = element('div', 'atlas-preview');
    inspector.append(picker, preview);
    atlas.append(field, inspector);
    map.append(atlas);

    // Align projects across themes only when every column has room for a pointer target.
    const track = lanes.querySelector('.atlas-track');
    if (track && 'ResizeObserver' in window) {
      new ResizeObserver(([entry]) => {
        lanes.classList.toggle('aligned', entry.contentRect.width >= projects.length * 24);
      }).observe(track);
    }

    let shownProject = '';
    const rows = [...list.querySelectorAll('[data-slug]')];
    const empty = select(root, '[data-empty]') || element('p', 'catalog-empty', 'No projects match these filters.');
    if (!empty.parentNode) root.append(empty);

    function showDetails(p) {
      if (!p || shownProject === p.slug) return;
      shownProject = p.slug;
      const heading = element('h3');
      heading.append(link('', p.title, p.href));
      const meta = element('p', 'atlas-meta', sentenceCase(p.stage) + ' · ' + p.kind);
      const details = element('dl', 'atlas-facts');
      if (p.contributors.length) {
        details.append(element('dt', '', 'Project credits'), element('dd', '',
          p.contributors.map(c => c.name + (c.role ? ' — ' + c.role : '')).join(' · ')));
      }
      if (p.artifacts.length) {
        const dd = element('dd', 'atlas-artifacts');
        for (const item of p.artifacts.slice(0, 2)) dd.append(link('', item.title, item.url));
        if (p.artifacts.length > 2) {
          const more = element('details', 'more-artifacts');
          more.append(element('summary', '', plural(p.artifacts.length - 2, 'more artifact')));
          for (const item of p.artifacts.slice(2)) more.append(link('', item.title, item.url));
          dd.append(more);
        }
        details.append(element('dt', '', 'Available artifacts'), dd);
      }
      preview.replaceChildren(meta, heading, element('p', 'atlas-question', p.question),
        link('atlas-open', 'Open project →', p.href), details);
    }

    function render() {
      const words = normalize(state.q.trim()).split(/\s+/).filter(Boolean);
      const matching = index.filter(({project, text}) => words.every(w => text.includes(w)) &&
        fields.every(([key,,get]) => !state[key] || get(project).includes(state[key]))).map(hit => hit.project);
      const visible = new Set(matching.map(p => p.slug));
      for (const [key, input] of inputs) if (input.value !== state[key]) input.value = state[key];
      for (const [view, btn] of viewButtons) btn.setAttribute('aria-pressed', String(state.view === view));
      for (const row of rows) row.hidden = !visible.has(row.dataset.slug);
      const n = matching.length;
      const filterCount = fields.filter(([key]) => state[key]).length;
      const badge = select(controls, '.filter-count');
      if (badge) badge.textContent = filterCount ? String(filterCount) : '';
      reset.disabled = !state.project && !state.q && !filterCount;
      count.textContent = n === projects.length ? plural(n, 'project') : n + ' of ' + plural(projects.length, 'project');
      list.hidden = state.view !== 'list' || !n;
      map.hidden = state.view !== 'map' || !n;
      empty.hidden = !!n;
      if (!n || map.hidden) return;
      const selected = visible.has(state.project) ? bySlug.get(state.project) : matching[0];
      lanes.style.setProperty('--selected-column', columns.get(selected.slug));
      for (const {theme, lane, area} of groups) {
        theme.setAttribute('aria-pressed', String(state.area === area));
        lane.classList.toggle('area-selected', state.area === area);
      }
      for (const {point, slug} of nodes) {
        point.disabled = !visible.has(slug);
        point.classList.toggle('is-match', visible.has(slug));
        point.setAttribute('aria-pressed', String(slug === selected.slug));
      }
      const signature = matching.map(p => p.slug).join('|');
      if (pick.dataset.items !== signature) {
        pick.replaceChildren(...matching.map(p => new Option(p.title, p.slug)));
        pick.dataset.items = signature;
      }
      pick.value = selected.slug;
      showDetails(selected);
    }

    window.addEventListener('popstate', () => { editing = false; state = readState(); render(); });
    state = readState();
    render();
  }

  setupNavigation();
  for (const root of document.querySelectorAll('[data-explorer]')) setupExplorer(root);
  if ('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        observer.unobserve(entry.target);
        entry.target.classList.add('arrived');
      }
    });
    for (const target of document.querySelectorAll('.section-head, .feature-row, .note-list > *, .join, .home-heading, .study-card, .paired-copy'))
      observer.observe(target);
  }
})();
