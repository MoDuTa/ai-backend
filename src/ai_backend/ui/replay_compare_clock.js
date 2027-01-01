// One animation drives both maps and their readouts at the same simulated second.
function linkReplayMaps(pair, series, cells, wonPerKm) {
  const [left, right] = pair;
  const number = n => n.toLocaleString('ko-KR');
  const signed = (n, render) => (n > 0 ? '+' : n < 0 ? '−' : '') + render(Math.abs(n));
  const signedInt = (n, unit) => signed(n, number) + unit;
  const set = (node, text) => {
    if (node.textContent !== text) node.textContent = text;
  };
  let shownMinute = -1;
  function metrics(seconds) {
    const minute = Math.min(1440, Math.floor(seconds / 60));
    if (minute === shownMinute) return;
    shownMinute = minute;
    const values = series.map(frames => frames[minute]);
    const rates = values.map(([attempts, failures]) => attempts ? failures / attempts * 100 : null);
    const costs = values.map(([, , , , points, meters]) =>
      wonPerKm === null || meters === null ? null : meters * wonPerKm + points * 1000);
    values.forEach(([attempts, failures, depleted, known, points, meters], side) => {
      set(cells[0][side], rates[side] === null ? '요청 없음' :
        `${rates[side].toFixed(2)}% (${number(failures)}/${number(attempts)})`);
      set(cells[1][side], known ? `${number(depleted)}곳 / ${number(known)}곳` : '재고 미확인');
      const components = `승인 ${number(points)}P · ${meters === null ? '구간 거리 미기록' : (meters / 1000).toFixed(1) + 'km'}`;
      set(cells[2][side], costs[side] === null ? components :
        `${number(Math.round(costs[side] / 1000))}원 · ${components}`);
    });
    set(cells[0][2], rates.includes(null) ? '—' : signed(rates[1] - rates[0], n => n.toFixed(2)) + '%p');
    set(cells[1][2], values.every(row => row[3]) ? signedInt(values[1][2] - values[0][2], '곳') : '—');
    set(cells[2][2], costs.includes(null) ? '—' :
      signed(costs[1] - costs[0], n => number(Math.round(n / 1000))) + '원');
  }
  let moving = false;
  function sync(source, target) {
    if (moving) return;
    moving = true;
    try { target.setView(source.getCenter(), source.getZoom(), {animate: false}); }
    finally { moving = false; }
  }
  left.on('moveend', () => sync(left, right));
  right.on('moveend', () => sync(right, left));
  sync(left, right);
  const follow = (seconds, details, animated = false) => {
    right.modutaReplay.drawLinked(seconds, details, animated);
    metrics(seconds);
  };
  left.modutaReplayPair = (minute, duration, clock) => {
    if (duration) left.modutaReplay.animateTo(minute, duration, clock, follow);
    else left.modutaReplay.frame(minute, clock, follow);
  };
  left.modutaReplayPair(0, 0, null);
  return true;
}
