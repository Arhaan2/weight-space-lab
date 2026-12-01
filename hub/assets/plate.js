const plate = document.querySelector('.hero-plate');
if (plate) {
  const score = plate.querySelector('.matrix-score');
  const cells = Array.from(plate.querySelectorAll('[data-pair]'));
  const buttons = plate.querySelectorAll('[data-arm]');
  for (const button of buttons) {
    button.addEventListener('click', () => {
      const arm = Number(button.dataset.arm);
      for (const other of buttons) other.setAttribute('aria-pressed', String(other === button));
      let correct = 0;
      for (const cell of cells) {
        const solved = cell.dataset.pair[arm] === '1';
        cell.setAttribute('fill', solved ? '#b8f6c4' : '#51685c');
        if (solved) correct += 1;
      }
      score.textContent = correct + ' / ' + cells.length;
      plate.querySelector('.case-matrix title').textContent =
        button.textContent + ' solved ' + correct + ' of ' + cells.length + ' recorded problems.';
    });
  }
  plate.querySelector('.plate-switch').hidden = false;
}
