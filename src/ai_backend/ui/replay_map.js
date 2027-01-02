// Keep the full day in the browser. Leaflet projects geographic markers during pan and zoom.
function installReplay(map, data, colors, generation, operationsFactory = null, metrics = null,
  roadFactory = null, roadFallbackLabel = null) {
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
  for (const times of [...departures, ...returns]) times.sort((a, b) => a - b);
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
  let animation = null;
  let linkedAnimation = false;
  const lastSecond = data.changes ? 86400 : 86399;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const operations = operationsFactory?.(map, data, colors, metrics);
  const stationLayer = operations ? null : L.layerGroup().addTo(map);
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
    const marker = operations?.dots[i] ?? L.marker([lat, lon], {
      pane: 'replayStations', icon: stationIcon, title: name + ' (' + id + ')',
      keyboard: true, riseOnHover: true,
    }).addTo(stationLayer);
    marker.bindPopup(() => {
      const info = document.createElement('div');
      info.textContent = name + ' (' + id + ') · 당일 누적 대여 ' +
        count(departures[i], seconds) + '건 · 반납 ' + count(returns[i], seconds) + '건';
      if (data.changes) {
        const rows = data.changes[i], n = count(rows, seconds);
        const operating = data.operations?.operating?.[i] !== false;
        const inventory = n ? rows[n - 1][1] : stations[i][4];
        info.textContent += ' · 모의 재고 ' + (!operating || inventory == null ? '미확인' : inventory + '대');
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
    color: colors.route, weight: 1.2, opacity: 0.42, dashArray: '5 4', lineCap: 'round',
  });
  const detours = L.polyline([], {...routes.options, color: colors.detour, weight: 2, opacity: 0.62});
  const directionOptions = {
    renderer: bikeRenderer, pane: 'replayBikes', interactive: false,
    weight: 2, opacity: 0.9, lineCap: 'round', lineJoin: 'round',
  };
  const directions = L.polyline([], {...directionOptions, color: colors.bike}).addTo(map);
  const detourDirections = L.polyline([], {...directionOptions, color: colors.detour}).addTo(map);
  const selectedPath = L.polyline([], {
    ...routes.options, weight: 3, opacity: 0.95, dashArray: '6 5',
  });
  const coveredPath = L.polyline([], {
    ...routes.options, color: '#52657d', weight: 2.5, opacity: 0.72, dashArray: null,
  });
  const destinationRing = L.circleMarker([0, 0], {
    pane: 'replayBikes', renderer: bikeRenderer, radius: 10, weight: 2.5,
    fill: false, interactive: false,
  });
  const originRing = L.circleMarker([0, 0], {
    ...destinationRing.options, radius: 8, color: '#52657d', dashArray: '2 3',
    fill: true, fillColor: '#fff', fillOpacity: 0.82,
  });
  const tripCard = L.DomUtil.create('section', 'replay-trip-card');
  const tripDetails = L.DomUtil.create('div', 'replay-trip-details', tripCard);
  tripDetails.setAttribute('role', 'status');
  function endpoint(kind) {
    const row = L.DomUtil.create('div', 'replay-trip-endpoint ' + kind, tripDetails);
    const sign = L.DomUtil.create('span', 'replay-trip-sign', row);
    sign.setAttribute('aria-hidden', 'true');
    const label = L.DomUtil.create('span', 'replay-trip-label', row);
    const name = L.DomUtil.create('strong', 'replay-trip-name', row);
    return {label, name};
  }
  const from = endpoint('replay-trip-origin'), to = endpoint('replay-trip-destination');
  const close = L.DomUtil.create('button', 'replay-trip-close', tripCard);
  close.type = 'button';
  close.textContent = '×';
  close.setAttribute('aria-label', '선택한 경로 닫기');
  close.addEventListener('click', dismissTrip);
  L.DomEvent.disableClickPropagation(tripCard);
  L.DomEvent.disableScrollPropagation(tripCard);
  const tripControl = L.control({position: 'bottomleft'});
  tripControl.onAdd = () => tripCard;
  let selectedTrip = null;
  let directionsVisible = false;
  // 저장된 차고지·작업·구간 끝 좌표만 이어 그린다. 역방향 탐색도 현재 시각부터 다시 계산한다.
  const vehicles = L.layerGroup().addTo(map);
  const tracks = Object.entries(data.trucks || {}).map(([id, points]) => {
    const line = L.polyline([], {color: colors.truck ?? '#c64c08', weight: 3, opacity: 0.85, interactive: false}).addTo(vehicles);
    const dot = L.circleMarker(points[0].slice(1), {
      pane: 'markerPane', radius: operations ? 6 : 9, color: 'white', weight: 1.5,
      fillColor: colors.truck ?? '#ea580c', fillOpacity: 1,
    }).addTo(vehicles);
    const label = document.createElement('span');
    label.textContent = id + ' · 모의 위치';
    dot.bindTooltip(label);
    return {points, line, dot};
  });
  function drawVehicles(details) {
    if (!map.hasLayer(vehicles)) return;
    for (const {points, line, dot} of tracks) {
      const n = Math.max(1, count(points, seconds));
      const [t, lat, lon] = points[n - 1];
      const [end, y, x] = points[n] || points[n - 1];
      const f = end === t ? 0 : Math.max(0, (seconds - t) / (end - t));
      const pos = [lat + f * (y - lat), lon + f * (x - lon)];
      dot.setLatLng(pos);
      if (details) {
        const first = Math.max(0, count(points, seconds - 600) - 1);
        line.setLatLngs([...points.slice(first, n).map(p => p.slice(1)), pos]);
      }
    }
  }
  const bikes = [];
  const locations = markers.map(marker => marker.getLatLng());
  const road = roadFactory?.(map, data.road_routes || [], locations, bikePane,
    [colors.bike, colors.detour], roadFallbackLabel);
  const changedRide = leg => leg === 'detour' || leg === 'rerouted';
  const followsRoad = trip => road && trip[4] !== 'walk' && trip[4] !== 'detour';
  let visibleRiders = 0;
  const progressAt = trip => (seconds - trip[0]) / (trip[1] - trip[0]);
  function activeTrips() {
    return buckets[Math.floor(seconds / 600)] || [];
  }
  function isMoving(trip) {
    return seconds >= trip[0] && seconds < trip[1] && trip[4] !== 'walk';
  }
  function positionAt(trip, a, b) {
    const fraction = progressAt(trip);
    if (followsRoad(trip)) return road.latLngs([road.at(road.geometry(trip[2], trip[3]), fraction)])[0];
    return [a.lat + (b.lat - a.lat) * fraction, a.lng + (b.lng - a.lng) * fraction];
  }
  function clearSelection() {
    selectedTrip = null;
    selectedPath.remove();
    coveredPath.remove();
    originRing.remove();
    destinationRing.remove();
    tripControl.remove();
  }
  function dismissTrip() {
    clearSelection();
    drawTravel(true);
  }
  function selectTrip(event) {
    if (!bikesVisible) return;
    let nearest = null;
    let distance = 16;
    for (const trip of activeTrips()) {
      if (!isMoving(trip)) continue;
      const position = positionAt(trip, locations[trip[2]], locations[trip[3]]);
      const pixels = map.latLngToContainerPoint(position).distanceTo(event.containerPoint);
      if (pixels < distance) {
        nearest = trip;
        distance = pixels;
      }
    }
    if (nearest === selectedTrip) return;
    clearSelection();
    if (nearest) {
      selectedTrip = nearest;
      const [, , start, end, leg] = nearest;
      const color = changedRide(leg) ? colors.detour : colors.bike;
      from.label.textContent = leg === 'detour' ? '우회 시작' : '출발';
      to.label.textContent = ['through', 'transit', 'departure_only'].includes(leg) ? '구간 끝' : '도착';
      from.name.title = from.name.textContent = stations[start][1];
      to.name.title = to.name.textContent = stations[end][1];
      tripCard.style.setProperty('--replay-trip-color', color);
      tripControl.addTo(map);
      destinationRing.setLatLng(locations[end]).setStyle({color}).addTo(map);
      if (start !== end) {
        originRing.setLatLng(locations[start]).addTo(map);
        coveredPath.addTo(map);
        selectedPath.setStyle({color}).addTo(map);
      }
    }
    drawTravel(true);
  }
  function dismissSelection(event) {
    if (selectedTrip && event.originalEvent?.key === 'Escape') dismissTrip();
  }
  // Screen-space arrows remain short at every zoom. Keep one per occupied cell.
  function directionAt(position, destination, screen, occupied) {
    const point = map.latLngToContainerPoint(position);
    if (point.x < 8 || point.y < 8 || point.x > screen.x - 8 || point.y > screen.y - 8) return null;
    const cell = Math.floor(point.x / 28) + ':' + Math.floor(point.y / 28);
    if (occupied.has(cell)) return null;
    const end = map.latLngToContainerPoint(destination);
    const dx = end.x - point.x, dy = end.y - point.y;
    const length = Math.hypot(dx, dy);
    if (length < 16) return null;
    occupied.add(cell);
    const x = dx / length, y = dy / length;
    return [
      [point.x + x * 6 - y * 3, point.y + y * 6 + x * 3],
      [point.x + x * 10, point.y + y * 10],
      [point.x + x * 6 + y * 3, point.y + y * 6 - x * 3],
    ].map(point => map.containerPointToLatLng(point));
  }
  function drawTravel(details) {
    let used = 0;
    let biking = 0;
    const moving = animation !== null || linkedAnimation;
    const segments = [];
    const changedSegments = [];
    const seen = new Set();
    const arrows = [];
    const detourArrows = [];
    const occupied = new Set();
    const screen = bikesVisible && map.getZoom() >= 13 ? map.getSize() : null;
    const zoom = map.getZoom();
    const radius = operations ? (zoom < 13 ? 2.6 : 4) : (zoom >= 14 ? 5 : 3.5);
    const drawRoutes = routesVisible && details && (!operations || zoom >= 13);
    const trails = operations ? [[[], []], [[], []]] : null;
    road?.begin();
    if (selectedTrip && (!bikesVisible || !isMoving(selectedTrip))) clearSelection();
    if (bikesVisible || drawRoutes || operations) {
      for (const trip of activeTrips()) {
        const [start, end, origin, destination, leg] = trip;
        if (seconds < start || seconds >= end) continue;
        const a = locations[origin], b = locations[destination];
        const selected = trip === selectedTrip;
        if (followsRoad(trip)) {
          biking++;
          if (!bikesVisible && !drawRoutes) continue;
          const shape = road.geometry(origin, destination);
          if (shape.cacheFailed) road.noteFallback(trip);
          if (drawRoutes && shape.length && road.isVisible(shape) && !seen.has(shape)) {
            segments.push(road.latLngs(shape.path));
            seen.add(shape);
          }
          if (!bikesVisible) continue;
          const progress = progressAt(trip);
          if (selected && origin !== destination) {
            const position = road.at(shape, progress);
            coveredPath.setLatLngs(road.latLngs(road.segment(shape, road.at(shape, 0), position)));
            selectedPath.setLatLngs(road.latLngs(road.segment(shape, position, road.at(shape, 1))));
          }
          const fade = Math.min(60, (end - start) / 4);
          road.rider(shape, progress, {
            trail: reducedMotion.matches ? 0 : 85 / (end - start),
            radius: selected ? radius + 2 : radius,
            opacity: !moving || selected ? 1 : Math.min(1, (seconds - start) / fade, (end - seconds) / fade),
            selected,
            changed: changedRide(leg),
          });
          continue;
        }
        if (drawRoutes && origin !== destination) {
          // Opposite directions share the same dashed line. Each rider keeps their own dot.
          const key = Math.min(origin, destination) * stations.length + Math.max(origin, destination);
          if (leg === 'detour' || leg === 'walk') {
            changedSegments.push([a, b]);
          } else if (!seen.has(key)) {
            segments.push([a, b]);
            seen.add(key);
          }
        }
        if (leg === 'walk') continue;
        biking++;
        if (!bikesVisible) continue;
        const position = positionAt(trip, a, b);
        if (selected && origin !== destination) {
          coveredPath.setLatLngs([a, position]);
          selectedPath.setLatLngs([position, b]);
        }
        if (screen && origin !== destination) {
          const arrow = directionAt(position, b, screen, occupied);
          if (arrow) (changedRide(leg) ? detourArrows : arrows).push(arrow);
        }
        const fillColor = changedRide(leg) ? colors.detour : colors.bike;
        if (trails && !reducedMotion.matches && origin !== destination && operations.trailContains(position)) {
          const [tail, front] = trails[changedRide(leg) ? 1 : 0];
          const length = Math.min(seconds - start, zoom < 13 ? 100 : 150);
          if (length > 0) {
            const from = elapsed => {
              const part = (seconds - start - elapsed) / (end - start);
              return [a.lat + (b.lat - a.lat) * part, a.lng + (b.lng - a.lng) * part];
            };
            const middle = from(length * 0.45);
            tail.push([from(length), middle]);
            front.push([middle, position]);
          }
        }
        const fade = Math.min(60, (end - start) / 4);
        const opacity = !moving || selected ? 1 : Math.min(1, (seconds - start) / fade, (end - seconds) / fade);
        const size = selected ? radius + 2 : radius;
        if (used < bikes.length) {
          const bike = bikes[used];
          bike.setLatLng(position);
          if (bike.options.fillColor !== fillColor || bike.options.fillOpacity !== opacity) {
            bike.setStyle({color: operations ? fillColor : '#fff', fillColor, fillOpacity: opacity, opacity});
          }
          if (bike.getRadius() !== size) bike.setRadius(size);
        } else {
          bikes.push(L.circleMarker(position, {
            renderer: bikeRenderer, pane: 'replayBikes', radius: size,
            color: operations ? fillColor : '#fff', weight: operations ? 0.75 : 1.5,
            fillColor, fillOpacity: opacity, opacity, interactive: false,
          }).addTo(map));
        }
        used++;
      }
    }
    while (bikes.length > used) bikes.pop().remove();
    visibleRiders = (road?.finish() ?? 0) + used;
    const hasDirections = arrows.length > 0 || detourArrows.length > 0;
    if (hasDirections || directionsVisible) {
      directions.setLatLngs(arrows);
      detourDirections.setLatLngs(detourArrows);
      directionsVisible = hasDirections;
    }
    if (drawRoutes) {
      routes.setLatLngs(segments);
      detours.setLatLngs(changedSegments);
    } else if (operations && details && routesVisible) {
      routes.setLatLngs([]);
      detours.setLatLngs([]);
    }
    operations?.showTrails(trails);
    operations?.showPulses(seconds, count);
    if (details) operations?.showStationStates(seconds, count, biking);
  }
  function drawStations() {
    markers.forEach((marker, i) => {
      const rented = count(departures[i], seconds) - count(departures[i], seconds - 300);
      const returned = count(returns[i], seconds) - count(returns[i], seconds - 300);
      const flow = rented > returned ? 'rental' : returned > rented ? 'return' : 'equal';
      const pin = marker.getElement()?.firstElementChild;
      if (pin && pin.dataset.flow !== flow) pin.dataset.flow = flow;
      if (marker.isPopupOpen()) marker.getPopup().update();
    });
  }
  function draw(time, details) {
    const started = map.listens('modutareplayframe') ? performance.now() : null;
    seconds = Math.max(0, Math.min(lastSecond, time));
    drawTravel(details);
    drawVehicles(details);
    if (details && !operations) drawStations();
    if (started !== null) map.fire('modutareplayframe', {seconds, visibleRiders, drawMs: performance.now() - started});
  }
  function stopAnimation() {
    if (animation !== null) {
      cancelAnimationFrame(animation);
      animation = null;
    }
  }
  function redrawTravel() {
    operations?.viewport();
    drawTravel(true);
  }
  function showClock(clock, value) {
    if (!clock) return;
    const minute = Math.floor(value / 60) + (data.start_hour || 0) * 60;
    const nextDay = data.start_hour && minute >= 1440;
    const hour = Math.floor(minute / 60) % (data.start_hour ? 24 : 25);
    const text = (nextDay ? '다음 날 ' : '') + String(hour).padStart(2, '0') + ':' + String(minute % 60).padStart(2, '0');
    if (clock.textContent !== text) clock.textContent = text;
  }
  map.on('zoomend', sizePins);
  map.on('moveend', redrawTravel);
  map.on('click', selectTrip);
  map.on('keydown', dismissSelection);
  map.on('unload', stopAnimation);
  map.modutaReplay = {
    focusNearest(point) {
      operations?.focusNearest(point);
    },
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
    frame(minute, clock = null, linked = null) {
      stopAnimation();
      draw(minute * 60, true);
      showClock(clock, minute * 60);
      linked?.(seconds, true);
    },
    drawLinked(second, details, animated) {
      linkedAnimation = animated;
      draw(second, details);
    },
    animateTo(minute, duration, clock = null, linked = null) {
      stopAnimation();
      const from = seconds;
      const target = Math.min(lastSecond, minute * 60);
      if (target <= from || reducedMotion.matches || document.hidden || duration <= 0) {
        draw(target, true);
        showClock(clock, minute * 60);
        linked?.(seconds, true);
        return;
      }
      const started = performance.now();
      let lastPaint = -Infinity, lastDetails = -Infinity;
      function advance(now) {
        const fraction = Math.min(1, Math.max(0, (now - started) / duration));
        if (fraction === 1) {
          animation = null;
          draw(target, true);
          showClock(clock, minute * 60);
          linked?.(seconds, true);
          return;
        }
        if (now - lastPaint >= 28) {
          const details = now - lastDetails >= 150;
          draw(from + (target - from) * fraction, details);
          showClock(clock, seconds);
          linked?.(seconds, details, true);
          lastPaint = now;
          if (details) lastDetails = now;
        }
        animation = requestAnimationFrame(advance);
      }
      animation = requestAnimationFrame(advance);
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
      drawTravel(true);
      drawVehicles(true);
    },
    remove() {
      map.off('zoomend', sizePins);
      map.off('moveend', redrawTravel);
      map.off('click', selectTrip);
      map.off('keydown', dismissSelection);
      map.off('unload', stopAnimation);
      stopAnimation();
      routes.remove();
      detours.remove();
      clearSelection();
      road?.remove();
      routeRenderer.remove();
      for (const bike of bikes) bike.remove();
      directions.remove();
      detourDirections.remove();
      stationLayer?.remove();
      operations?.remove();
      vehicles.remove();
      bikeRenderer.remove();
      delete map.modutaReplay;
    },
  };
  map.invalidateSize();
  map.modutaReplay.frame(0);
  return true;
}
