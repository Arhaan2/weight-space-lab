/* Local filtering only. The complete report is ordinary HTML without scripts. */
(() => {
  const filter = document.getElementById('outcome-filter');
  const controls = document.querySelector('.math-filter');
  const count = document.getElementById('outcome-count');
  const empty = document.getElementById('outcome-empty');
  const records = document.getElementById('problem-records');
  const rows = [...document.querySelectorAll('#problem-records tbody tr[data-outcome]')];
  if (!filter || !controls || !count || !empty || !records || !rows.length) return;
  controls.hidden = false;
  document.querySelectorAll('.outcome-key [data-show-outcome]').forEach(link => {
    link.href = '#problem-records';
  });
  const revealRecords = () => {
    if (location.hash === '#problem-records') records.open = true;
  };
  const filterRows = () => {
    let shown = 0;
    rows.forEach(row => {
      row.hidden = filter.value !== 'all' && row.dataset.outcome !== filter.value;
      shown += !row.hidden;
    });
    count.textContent = `${shown} of ${rows.length} problems`;
    empty.hidden = shown !== 0;
  };
  document.querySelectorAll('a[href="#problem-records"]').forEach(link => {
    link.addEventListener('click', () => {
      records.open = true;
      filter.value = link.dataset.showOutcome || 'all';
      filterRows();
    });
  });
  window.addEventListener('hashchange', revealRecords);
  filter.addEventListener('change', filterRows);
  revealRecords();
})();
