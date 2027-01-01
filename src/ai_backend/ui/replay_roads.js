// Draw routed citizens as one Canvas layer. Decode each directed shape only when used.
function createRoadReplay(map, records, locations, pane, colors, fallbackLabel = null) {
  const encoded = new Map(records);
  const geometries = new Map();
  const fallbackTrips = new Set();
  const canvas = L.DomUtil.create('canvas', 'leaflet-zoom-hide replay-road-bikes', pane);
  const context = canvas.getContext('2d');
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  let size, scale, origin, tailLimit;
  let riderCount = 0;
  let highlight = null;
  const groups = colors.map(color => ({
    color, arrows: [[], [], [], []], stationary: [[], [], [], []], tails: [[], [], []],
  }));
  const tailAlpha = [0.08, 0.20, 0.43];
  const tailWidth = [0.8, 1.05, 1.45];

  function decode(line) {
    let cursor = 0, lat = 0, lon = 0;
    const points = [];
    function delta() {
      let value = 0, shift = 0, chunk;
      do {
        if (cursor >= line.length || shift >= 30) throw new Error('Invalid route geometry');
        chunk = line.charCodeAt(cursor++) - 63;
        if (chunk < 0 || chunk > 63) throw new Error('Invalid route geometry');
        value |= (chunk & 31) << shift;
        shift += 5;
      } while (chunk >= 32);
      return value & 1 ? ~(value >> 1) : value >> 1;
    }
    while (cursor < line.length) {
      lat += delta();
      lon += delta();
      if (Math.abs(lat) > 90e6 || Math.abs(lon) > 180e6) throw new Error('Invalid route geometry');
      points.push(map.project([lat / 1e6, lon / 1e6], 0));
    }
    if (points.length < 2) throw new Error('Invalid route geometry');
    return points;
  }

  function geometry(start, end) {
    const key = start * locations.length + end;
    if (geometries.has(key)) return geometries.get(key);
    const line = encoded.get(key);
    let points;
    let cacheFailed = false;
    if (line) {
      try {
        points = decode(line);
      } catch {
        // The route cache is optional. Cache the straight fallback below.
        cacheFailed = true;
      }
    }
    points ??= [map.project(locations[start], 0), map.project(locations[end], 0)];
    const path = [points[0]];
    const distances = [0];
    for (const point of points.slice(1)) {
      const distance = path[path.length - 1].distanceTo(point);
      if (distance > 0) {
        path.push(point);
        distances.push(distances[distances.length - 1] + distance);
      }
    }
    const entry = {path, distances, length: distances[distances.length - 1], cacheFailed};
    geometries.set(key, entry);
    return entry;
  }

  function noteFallback(trip) {
    if (!fallbackLabel || fallbackTrips.has(trip)) return;
    fallbackTrips.add(trip);
    fallbackLabel.textContent = '재생 중 캐시 오류로 직선 대체 ' + fallbackTrips.size.toLocaleString('ko-KR') + '건';
  }

  function at(route, fraction) {
    const {path, distances, length} = route;
    if (!length) return {...path[0], segment: 0, dx: 0, dy: 0};
    const target = Math.max(0, Math.min(1, fraction)) * length;
    let lo = 0, hi = path.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >>> 1;
      if (distances[mid] <= target) lo = mid;
      else hi = mid;
    }
    const a = path[lo], b = path[hi];
    const f = (target - distances[lo]) / (distances[hi] - distances[lo]);
    return {x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f,
      segment: lo, dx: b.x - a.x, dy: b.y - a.y};
  }

  function segment(route, a, b) {
    return [a, ...route.path.slice(a.segment + 1, b.segment + 1), b];
  }

  function begin() {
    size = map.getSize();
    if (canvas.width !== Math.round(size.x * ratio) || canvas.height !== Math.round(size.y * ratio)) {
      canvas.width = Math.round(size.x * ratio);
      canvas.height = Math.round(size.y * ratio);
      canvas.style.width = size.x + 'px';
      canvas.style.height = size.y + 'px';
    }
    const offset = map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(canvas, offset);
    origin = map.getPixelOrigin().add(offset);
    const zoom = map.getZoom();
    scale = map.getZoomScale(zoom, 0);
    tailLimit = zoom < 13 ? 12 : zoom < 15 ? 17 : 22;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, size.x, size.y);
    for (const {arrows, stationary, tails} of groups) {
      for (const batch of [...arrows, ...stationary, ...tails]) batch.length = 0;
    }
    riderCount = 0;
    highlight = null;
  }

  function pixel(point) {
    return [point.x * scale - origin.x, point.y * scale - origin.y];
  }

  function heading(route, position, progress) {
    let {dx, dy} = position;
    // Blend headings near a corner in screen space while the tip stays on the path.
    const window = Math.min(2.5 / (scale * route.length), 0.15);
    const along = progress * route.length;
    const distances = route.distances;
    if (along - distances[position.segment] < window * route.length
        || distances[position.segment + 1] - along < window * route.length) {
      const a = at(route, progress - window), b = at(route, progress + window);
      if (Math.hypot(b.x - a.x, b.y - a.y) > 0.2 / scale) {
        dx = b.x - a.x;
        dy = b.y - a.y;
      }
    }
    const length = Math.hypot(dx, dy);
    return [dx / length, dy / length];
  }

  function rider(route, progress, {trail, radius, opacity, selected, changed}) {
    const {color, arrows, stationary, tails} = groups[changed ? 1 : 0];
    const position = at(route, progress);
    const [x, y] = pixel(position);
    if (opacity <= 0 || x < -12 || y < -12 || x > size.x + 12 || y > size.y + 12) return;
    riderCount++;
    const shade = Math.min(3, Math.ceil(opacity * 4) - 1);
    if (!route.length) {
      stationary[shade].push([x, y]);
      return;
    }
    const [dx, dy] = heading(route, position, progress);
    const arrow = [x, y, dx, dy, radius];
    if (selected) highlight = {arrow, color};
    else arrows[shade].push(arrow);
    const extent = Math.min(progress, trail, tailLimit / (route.length * scale)) * Math.min(1, opacity * 2);
    if (extent * route.length * scale > 0.8) {
      const start = at(route, progress - extent);
      const middle = at(route, progress - extent * 0.64);
      const front = at(route, progress - extent * 0.30);
      // Bucket by age, drawing the weakest stretch first. All spans follow the stored shape.
      if (opacity > 0.55) tails[0].push([route, start, middle]);
      if (opacity > 0.25) tails[1].push([route, middle, front]);
      tails[2].push([route, front, position]);
    }
  }

  function arrowhead([x, y, dx, dy, radius]) {
    const halfWidth = radius * 0.64;
    const backX = x - radius * dx * 0.95, backY = y - radius * dy * 0.95;
    context.moveTo(x + radius * dx * 1.25, y + radius * dy * 1.25);
    context.lineTo(backX - dy * halfWidth, backY + dx * halfWidth);
    context.lineTo(x - radius * dx * 0.39, y - radius * dy * 0.39);
    context.lineTo(backX + dy * halfWidth, backY - dx * halfWidth);
    context.closePath();
  }

  function drawGroup({color, arrows, stationary, tails}) {
    context.strokeStyle = context.fillStyle = color;
    tails.forEach((spans, age) => {
      if (!spans.length) return;
      context.lineWidth = tailWidth[age];
      context.globalAlpha = tailAlpha[age];
      context.beginPath();
      for (const [route, start, end] of spans) {
        context.moveTo(...pixel(start));
        for (let i = start.segment + 1; i <= end.segment; i++) context.lineTo(...pixel(route.path[i]));
        context.lineTo(...pixel(end));
      }
      context.stroke();
    });
    arrows.forEach((batch, shade) => {
      if (!batch.length && !stationary[shade].length) return;
      context.globalAlpha = (shade + 1) / arrows.length;
      context.beginPath();
      for (const [x, y] of stationary[shade]) {
        context.moveTo(x + 1.35, y);
        context.arc(x, y, 1.35, 0, 2 * Math.PI);
      }
      for (const arrow of batch) arrowhead(arrow);
      context.fill();
    });
  }

  function finish() {
    context.lineCap = context.lineJoin = 'round';
    groups.forEach(drawGroup);
    context.globalAlpha = 1;
    if (highlight) {
      context.fillStyle = highlight.color;
      context.beginPath();
      arrowhead(highlight.arrow);
      context.fill();
      context.lineWidth = 1;
      context.strokeStyle = '#fff';
      context.stroke();
    }
    return riderCount;
  }

  function latLngs(path) {
    return path.map(point => map.unproject([point.x, point.y], 0));
  }

  return {begin, finish, geometry, noteFallback, at, segment, rider, latLngs,
    isVisible(route) {
      if (!route.bounds) route.bounds = L.bounds(route.path);
      return route.bounds.intersects(L.bounds(
        [origin.x / scale, origin.y / scale],
        [(origin.x + size.x) / scale, (origin.y + size.y) / scale],
      ));
    },
    remove() { canvas.remove(); },
  };
}
