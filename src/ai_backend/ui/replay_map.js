// Keep the full day in the browser. Leaflet projects geographic markers during pan and zoom.
function installReplay(map, data, colors, generation) {
  // A Drive reset and the next render can arrive before a queued older render.
  if (!map || generation < (map.modutaReplayGeneration ?? 0)) return false;
  map.modutaReplayGeneration = generation;
  map.modutaReplay?.remove();
  if (!data) return false;
  const stations = data.stations;
  const departures = stations.map(() => []);
  const returns = stations.map(() => []);
  const buckets = Array.from({length: 144}, () => []);
  // 검증 기록에는 미수용 반납·재탐색도 있다. 이동 경로만 보고 거래 성공으로 세지 않는다.
  if (data.changes) data.changes.forEach((rows, i) => {
    for (const [at, , kind] of rows) {
      if (kind === 'RENTAL') departures[i].push(at);
      if (kind === 'RETURN') returns[i].push(at);
    }
  });
  for (const trip of data.trips) {
    const [start, end, origin, destination, leg] = trip;
    if (!data.changes && start >= 0 && start < 86400 && (!leg || leg === 'through' || leg === 'departure_only')) {
      departures[origin].push(start);
    }
    if (!data.changes && end >= 0 && end < 86400 && (!leg || leg === 'detour' || leg === 'return_only')) {
      returns[destination].push(end);
    }
    for (let b = Math.max(0, Math.floor(start / 600)); b <= Math.min(143, Math.floor(end / 600)); b++) {
      buckets[b].push(trip);
    }
  }
  for (const times of returns) times.sort((a, b) => a - b);
  function count(times, until) {
    let low = 0, high = times.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      const item = times[mid];
      if ((Array.isArray(item) ? item[0] : item) <= until) low = mid + 1;
      else high = mid;
    }
    return low;
  }
  let seconds = 0, bikesVisible = true, routesVisible = false;
  const stationLayer = L.layerGroup().addTo(map);
  const stationPane = map.getPane('replayStations') || map.createPane('replayStations');
  stationPane.style.zIndex = 450;
  const stationIcon = L.divIcon({
    className: 'station-pin-anchor', iconSize: [0, 0], iconAnchor: [0, 0], popupAnchor: [0, -22],
    html: '<span class="station-pin" data-flow="equal"></span>',
  });
  function sizePins() {
    stationPane.classList.toggle('overview-pins', map.getZoom() < 14);
  }
  sizePins();
  const markers = stations.map(([id, name, lat, lon], i) => {
    const marker = L.marker([lat, lon], {
      pane: 'replayStations', icon: stationIcon, title: name + ' (' + id + ')',
      keyboard: true, riseOnHover: true,
    }).addTo(stationLayer);
    marker.bindPopup(() => {
      const info = document.createElement('div');
      info.textContent = name + ' (' + id + ') · 당일 누적 대여 ' +
        count(departures[i], seconds) + '건 · 반납 ' + count(returns[i], seconds) + '건';
      if (data.changes) {
        const rows = data.changes[i], n = count(rows, seconds);
        const inventory = n ? rows[n - 1][1] : stations[i][4];
        info.textContent += ' · 모의 재고 ' + (inventory == null ? '미확인' : inventory + '대');
      }
      return info;
    });
    return marker;
  });

  const bikePane = map.getPane('replayBikes') || map.createPane('replayBikes');
  // Keep bike dots visible above the pins without intercepting station clicks.
  bikePane.style.zIndex = 460;
  bikePane.style.pointerEvents = 'none';
  const bikeRenderer = L.canvas({pane: 'replayBikes', padding: 0.25}).addTo(map);
  const routePane = map.getPane('replayRoutes') || map.createPane('replayRoutes');
  routePane.style.zIndex = 390;
  routePane.style.pointerEvents = 'none';
  const routeRenderer = L.canvas({pane: 'replayRoutes', padding: 0.25});
  const routes = L.polyline([], {
    pane: 'replayRoutes', renderer: routeRenderer, interactive: false,
    color: colors.route, weight: 2, opacity: 0.8, dashArray: '5 4', lineCap: 'round',
  });
  const detours = L.polyline([], {...routes.options, color: colors.detour, weight: 3});
  // 저장된 차고지·작업·구간 끝 좌표만 이어 그린다. 역방향 탐색도 현재 시각부터 다시 계산한다.
  const vehicles = L.layerGroup().addTo(map);
  const tracks = Object.entries(data.trucks || {}).map(([id, points]) => {
    const line = L.polyline([], {color: '#c64c08', weight: 3, opacity: 0.85, interactive: false}).addTo(vehicles);
    const dot = L.circleMarker(points[0].slice(1), {
      pane: 'markerPane', radius: 9, color: 'white', weight: 2, fillColor: '#ea580c', fillOpacity: 1,
    }).addTo(vehicles);
    const label = document.createElement('span');
    label.textContent = id + ' · 모의 위치';
    dot.bindTooltip(label);
    return {points, line, dot};
  });
  function drawVehicles() {
    for (const {points, line, dot} of tracks) {
      const n = count(points, seconds);
      const [t, lat, lon] = points[n - 1];
      const [end, y, x] = points[n] || points[n - 1];
      const f = end === t ? 0 : (seconds - t) / (end - t);
      const pos = [lat + f * (y - lat), lon + f * (x - lon)];
      dot.setLatLng(pos);
      const first = Math.max(0, count(points, seconds - 600) - 1);
      line.setLatLngs([...points.slice(first, n).map(p => p.slice(1)), pos]);
    }
  }
  const bikes = [];
  function drawTravel() {
    let used = 0;
    const segments = [];
    const changedSegments = [];
    const seen = new Set();
    const radius = map.getZoom() >= 14 ? 6 : 4.5;
    if (bikesVisible || routesVisible) {
      for (const [start, end, origin, destination, leg] of buckets[Math.floor(seconds / 600)] || []) {
        if (seconds < start || seconds >= end) continue;
        const a = markers[origin].getLatLng(), b = markers[destination].getLatLng();
        if (routesVisible && origin !== destination) {
          // Opposite directions share the same dashed line. Each rider keeps their own dot.
          const key = Math.min(origin, destination) * stations.length + Math.max(origin, destination);
          if (leg === 'detour' || leg === 'walk') {
            changedSegments.push([a, b]);
          } else if (!seen.has(key)) {
            segments.push([a, b]);
            seen.add(key);
          }
        }
        if (!bikesVisible || leg === 'walk') continue;
        const fraction = (seconds - start) / (end - start);
        const position = [a.lat + (b.lat - a.lat) * fraction, a.lng + (b.lng - a.lng) * fraction];
        const fillColor = leg === 'detour' ? colors.detour : colors.bike;
        if (used < bikes.length) {
          bikes[used].setLatLng(position);
          if (bikes[used].options.fillColor !== fillColor) bikes[used].setStyle({fillColor});
          if (bikes[used].getRadius() !== radius) bikes[used].setRadius(radius);
        } else {
          bikes.push(L.circleMarker(position, {
            renderer: bikeRenderer, pane: 'replayBikes', radius, color: '#fff', weight: 2,
            fillColor, fillOpacity: 1, interactive: false,
          }).addTo(map));
        }
        used++;
      }
    }
    while (bikes.length > used) bikes.pop().remove();
    if (routesVisible) {
      routes.setLatLngs(segments);
      detours.setLatLngs(changedSegments);
    }
  }
  function drawStations() {
    markers.forEach((marker, i) => {
      const rented = count(departures[i], seconds) - count(departures[i], seconds - 300);
      const returned = count(returns[i], seconds) - count(returns[i], seconds - 300);
      const flow = rented > returned ? 'rental' : returned > rented ? 'return' : 'equal';
      const pin = marker.getElement().firstElementChild;
      if (pin.dataset.flow !== flow) pin.dataset.flow = flow;
      if (marker.isPopupOpen()) marker.getPopup().update();
    });
  }
  map.on('zoomend', sizePins);
  map.on('zoomend', drawTravel);
  map.modutaReplay = {
    focusStation(id, center) {
      const marker = markers[stations.findIndex(row => row[0] === id)];
      if (!marker) return false;
      if (center) {
        map.getContainer().scrollIntoView({block: 'center'});
        map.setView(marker.getLatLng(), 15, {animate: false});
      }
      marker.openPopup();
      return true;
    },
    frame(minute) {
      seconds = Math.min(data.changes ? 86400 : 86399, Math.max(0, minute * 60));
      drawStations();
      drawTravel();
      drawVehicles();
    },
    setTravelLayers(showBikes, showRoutes, showTrucks = true) {
      if (showTrucks && !map.hasLayer(vehicles)) vehicles.addTo(map);
      if (!showTrucks && map.hasLayer(vehicles)) vehicles.remove();
      bikesVisible = showBikes;
      routesVisible = showRoutes;
      for (const layer of [routes, detours]) {
        if (showRoutes && !map.hasLayer(layer)) layer.addTo(map);
        if (!showRoutes && map.hasLayer(layer)) layer.remove().setLatLngs([]);
      }
      drawTravel();
    },
    remove() {
      map.off('zoomend', sizePins);
      map.off('zoomend', drawTravel);
      routes.remove();
      detours.remove();
      routeRenderer.remove();
      for (const bike of bikes) bike.remove();
      stationLayer.remove();
      vehicles.remove();
      bikeRenderer.remove();
      delete map.modutaReplay;
    },
  };
  map.invalidateSize();
  map.modutaReplay.frame(0);
  return true;
}
