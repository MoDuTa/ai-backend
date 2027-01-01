// The control view is added only to Seoul's single-day map.
function createSeoulOperations(map, data, colors, metrics) {
  const stations = data.stations;
  const active = data.operations?.operating;
  const failures = data.operations?.rental_failures;
  const hasStock = Array.isArray(data.changes);
  const coordinates = stations.map(row => L.latLng(row[2], row[3]));
  const emptyColor = '#fb6e79', normalColor = '#85b6a7', unknownColor = '#526575';
  const stock = stations.map(row => row[4] ?? null);
  const detailLabels = L.layerGroup().addTo(map);
  const labels = new Map();
  const layout = {zoom: 0, bounds: null, labelBounds: null};
  const slot = document.createElement('div');
  slot.className = 'control-map-metrics';
  const values = ['이동 중', '고갈 대여소', '첫 대여 실패 누계'].map(title => {
    const item = document.createElement('div');
    const name = document.createElement('span');
    const value = document.createElement('strong');
    name.textContent = title;
    value.textContent = '—';
    item.append(name, value);
    slot.append(item);
    return value;
  });
  if (metrics) metrics.replaceChildren(slot);

  const pane = map.getPane('replayStationDots') || map.createPane('replayStationDots');
  pane.style.zIndex = 438;
  const renderer = L.canvas({pane: 'replayStationDots', padding: 0.15}).addTo(map);
  const stationsLayer = L.layerGroup().addTo(map);
  const dots = coordinates.map(point => L.circleMarker(point, {
    pane: 'replayStationDots', renderer, radius: 1.1, stroke: false,
    fillColor: unknownColor, fillOpacity: 0.86, bubblingMouseEvents: false,
  }).addTo(stationsLayer));
  // Keep the visual marks on Canvas and give every station a stable keyboard target.
  const keyboardStations = document.createElement('div');
  keyboardStations.className = 'control-keyboard-stations';
  keyboardStations.setAttribute('role', 'group');
  keyboardStations.setAttribute('aria-label', '대여소 키보드 탐색');
  const stationButtons = document.createDocumentFragment();
  stations.forEach(([id, name], index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.stationIndex = index;
    button.textContent = `대여소 ${name} (${id})`;
    stationButtons.append(button);
  });
  keyboardStations.append(stationButtons);
  keyboardStations.addEventListener('click', event => {
    const index = event.target.closest('button')?.dataset.stationIndex;
    if (index !== undefined) dots[index].openPopup();
  });
  L.DomEvent.disableClickPropagation(keyboardStations);
  map.getContainer().append(keyboardStations);
  const recoveries = [];
  for (const [index, rows] of (data.changes || []).entries()) {
    if (active?.[index] === false) continue;
    let previous = stock[index];
    for (const [at, count] of rows) {
      if (previous === 0 && count > 0) recoveries.push([at, index]);
      previous = count;
    }
  }
  const pulses = [
    {events: [...(failures || [])].sort((a, b) => a[0] - b[0]), color: emptyColor, pool: []},
    {events: recoveries.sort((a, b) => a[0] - b[0]), color: colors.bike, pool: []},
  ];
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const trails = [colors.bike, colors.detour].map(color =>
    [0.21, 0.55].map(opacity => L.polyline([], {
      pane: 'replayStationDots', renderer, interactive: false,
      color, opacity, weight: 1.7, lineCap: 'round',
    }).addTo(map))
  );
  let trailsVisible = false;
  function viewport() {
    layout.zoom = map.getZoom();
    layout.labelBounds = map.getBounds();
    layout.bounds = layout.labelBounds.pad(0.035);
    map.getContainer().dataset.controlLevel = layout.zoom < 13 ? 'city' : layout.zoom < 15 ? 'area' : 'station';
  }
  function refreshLabels() {
    const visible = new Set();
    if (layout.zoom >= 15) {
      const cells = new Set();
      // Keep stock labels spaced and only mount the labels inside the visible map.
      for (const [i, point] of coordinates.entries()) {
        if (stock[i] === null || active?.[i] === false || !layout.labelBounds.contains(point)) continue;
        const pixel = map.latLngToContainerPoint(point);
        const cell = `${Math.floor(pixel.x / 40)}:${Math.floor(pixel.y / 32)}`;
        if (cells.has(cell)) continue;
        cells.add(cell);
        visible.add(i);
        const text = String(stock[i]);
        const existing = labels.get(i);
        if (existing?.text === text) continue;
        if (existing) detailLabels.removeLayer(existing.marker);
        const badge = document.createElement('span');
        badge.textContent = text;
        badge.className = 'control-stock' + (stock[i] === 0 ? ' control-stock-empty' : '');
        const marker = L.marker(point, {
          icon: L.divIcon({className: 'control-stock-anchor', iconSize: [0, 0], html: badge}),
          keyboard: false, title: `${stations[i][1]} (${stations[i][0]}) · 재고 ${text}대`,
        }).on('click', () => dots[i].openPopup()).addTo(detailLabels);
        labels.set(i, {marker, text});
      }
    }
    for (const [i, entry] of labels) {
      if (!visible.has(i)) {
        detailLabels.removeLayer(entry.marker);
        labels.delete(i);
      }
    }
  }
  function showStationStates(seconds, count, biking) {
    let depleted = 0, measured = 0;
    const overview = layout.zoom < 13;
    for (const [i, dot] of dots.entries()) {
      const rows = data.changes?.[i] || [];
      const n = count(rows, seconds);
      stock[i] = active?.[i] === false ? null : (n ? rows[n - 1][1] : stations[i][4]) ?? null;
      const empty = stock[i] === 0;
      if (stock[i] !== null) measured++;
      if (empty) depleted++;
      const radius = overview ? (empty ? 2.1 : 1.1) : (empty ? 3.4 : 2.25);
      const fillColor = empty ? '#263144' : stock[i] === null ? unknownColor : normalColor;
      const fillOpacity = overview && !empty ? 0.54 : 0.86;
      if (dot.getRadius() !== radius) dot.setRadius(radius);
      if (dot.options.fillColor !== fillColor || dot.options.stroke !== empty || dot.options.fillOpacity !== fillOpacity) {
        dot.setStyle({stroke: empty, fillColor, fillOpacity, color: emptyColor, weight: 1});
      }
      if (dot.isPopupOpen()) dot.getPopup().update();
    }
    const shown = [
      biking,
      hasStock && measured > 0 ? depleted : '—',
      failures ? count(pulses[0].events, seconds) : '—',
    ];
    shown.forEach((value, i) => {
      const text = value.toLocaleString('ko-KR');
      if (values[i].textContent !== text) values[i].textContent = text;
    });
    refreshLabels();
  }
  function showPulses(seconds, count) {
    const span = 160;
    for (const {events, color, pool} of pulses) {
      const latest = count(events, seconds), earliest = count(events, seconds - span);
      const visible = new Set();
      let used = 0;
      for (let i = latest - 1; i >= earliest && used < 72; i--) {
        const [at, station] = events[i], point = coordinates[station];
        if (visible.has(station) || !layout.bounds.contains(point)) continue;
        visible.add(station);
        const progress = (seconds - at) / span;
        const radius = motion.matches ? 9 : 5 + 12 * progress;
        const opacity = 0.86 * (1 - progress);
        const pulse = pool[used] ?? L.circleMarker(point, {
          renderer, pane: 'replayStationDots', fill: false, color, weight: 2,
          interactive: false,
        });
        pool[used++] = pulse;
        pulse.setLatLng(point).setRadius(radius).setStyle({opacity});
        if (!map.hasLayer(pulse)) pulse.addTo(map);
      }
      for (let i = used; i < pool.length; i++) pool[i].remove();
    }
  }
  function showTrails(segments) {
    const visible = segments.some(group => group.some(part => part.length));
    if (visible || trailsVisible) {
      trails.forEach((group, i) => group.forEach((line, j) => line.setLatLngs(segments[i][j])));
      trailsVisible = visible;
    }
  }
  function focusNearest(point) {
    let nearest = -1, distance = 450;
    coordinates.forEach((coord, i) => {
      const meters = map.distance(coord, point);
      if (meters < distance) {
        distance = meters;
        nearest = i;
      }
    });
    map.setView(coordinates[nearest] ?? point, 16.25, {animate: false});
    if (nearest >= 0) dots[nearest].openPopup();
  }
  viewport();
  return {
    dots, viewport, focusNearest, showStationStates, showPulses, showTrails,
    trailContains: point => layout.bounds.contains(point),
    remove() {
      keyboardStations.remove();
      detailLabels.remove();
      stationsLayer.remove();
      pulses.forEach(({pool}) => pool.forEach(pulse => pulse.remove()));
      trails.forEach(group => group.forEach(line => line.remove()));
      renderer.remove();
      if (metrics) metrics.replaceChildren();
    },
  };
}
