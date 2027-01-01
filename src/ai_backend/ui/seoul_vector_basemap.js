// Draw the OpenFreeMap background in a Leaflet pane below the replay layers.
function installSeoulVectorBasemap(map, selectedLayer) {
  const host = map.getContainer();
  const paneName = 'seoulVectorBackground';
  const pane = map.createPane(paneName);
  pane.style.zIndex = 238;
  pane.style.pointerEvents = 'none';
  pane.style.visibility = 'hidden';
  host.dataset.seoulBasemap = 'fallback';

  // The Leaflet binding aligns zoom z with MapLibre zoom z - 1 (256px vs 512px).
  function style() {
    const source = 'openmaptiles';
    const kind = classes => ['match', ['get', 'class'], classes, true, false];
    const named = ['coalesce', ['get', 'name:ko'], ['get', 'name'], ['get', 'name_en']];
    const aboveGround = ['!=', ['get', 'brunnel'], 'tunnel'];
    const primary = kind(['motorway', 'trunk', 'primary']);
    const secondary = kind(['secondary', 'tertiary']);
    const local = kind(['minor', 'service']);
    const bridge = ['==', ['get', 'brunnel'], 'bridge'];
    const station = ['all', kind(['railway', 'station']),
      ['match', ['get', 'subclass'], ['station', 'halt', 'tram_stop', 'subway'], true, false]];
    const width = (near, far) => ['interpolate', ['linear'], ['zoom'], 8, near, 17, far];
    const fill = (id, layer, color, extra = {}) => ({id, type: 'fill', source,
      'source-layer': layer, paint: {'fill-color': color, 'fill-antialias': false}, ...extra});
    const line = (id, layer, color, thickness, filter, minzoom = 0) => ({id, type: 'line', source,
      'source-layer': layer, minzoom, ...(filter ? {filter} : {}), layout: {'line-join': 'round', 'line-cap': 'round'},
      paint: {'line-color': color, 'line-width': thickness}});
    const road = (id, color, thickness, filter, minzoom = 0) =>
      line(id, 'transportation', color, thickness, ['all', filter, aboveGround], minzoom);
    const label = (id, layer, color, minzoom, filter, layout) => ({id, type: 'symbol', source,
      'source-layer': layer, minzoom, filter,
      layout: {'text-field': named, 'text-font': ['Noto Sans Regular'], 'text-size': 11, ...layout},
      paint: {'text-color': color, 'text-halo-color': '#111e2b', 'text-halo-width': 1.25}});
    const lineLabel = {'symbol-placement': 'line', 'symbol-spacing': 300, 'text-rotation-alignment': 'map'};

    return {
      version: 8,
      sources: {[source]: {type: 'vector', url: 'https://tiles.openfreemap.org/planet'}},
      glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
      layers: [
        {id: 'base', type: 'background', paint: {'background-color': '#13202c'}},
        fill('green', 'landcover', '#182c32', {filter: kind(['wood', 'grass']), minzoom: 9}),
        fill('parks', 'park', '#1a3037', {minzoom: 10}),
        fill('water', 'water', '#1c425a', {paint: {'fill-color': '#1c425a', 'fill-outline-color': '#285269'}}),
        line('streams', 'waterway', '#254a60', width(0.35, 2), kind(['river', 'canal']), 10),
        road('local-roads', '#2c3b49', width(0.35, 2.5), local, 12.1),
        road('secondary-roads', '#3c4e5e', width(0.4, 3.0), secondary, 10.5),
        road('major-casing', '#182631', width(1.9, 7), primary),
        road('major-roads', '#647587', width(0.7, 4.7), primary),
        road('bridge-casing', '#142e3d', width(1.8, 5.8), bridge, 9.5),
        road('bridges', '#78aab7', width(0.9, 3.5), bridge, 9.5),
        label('river-names', 'water_name', '#87bacd', 9, ['==', ['geometry-type'], 'LineString'],
          {...lineLabel, 'text-size': 12, 'symbol-spacing': 450}),
        label('bridge-names', 'transportation_name', '#9cc9d2', 11.4, bridge, lineLabel),
        label('road-names', 'transportation_name', '#90a4b8', 13.25,
          ['all', ['any', primary, secondary, local], ['!', bridge]], lineLabel),
        {id: 'station-marks', type: 'circle', source, 'source-layer': 'poi', minzoom: 12.5, filter: station,
          paint: {'circle-radius': 2.25, 'circle-color': '#adc1d5', 'circle-stroke-width': 1,
            'circle-stroke-color': '#182635'}},
        label('station-names', 'poi', '#c0d4e5', 12.5, station,
          {'text-anchor': 'top', 'text-offset': [0, 0.48], 'text-padding': 8, 'text-size': 11.5}),
      ],
    };
  }

  function loadLibraries() {
    if (!window.modutaSeoulVectorLibraries) {
      const mapLibre = 'https://cdn.jsdelivr.net/npm/maplibre-gl@5.18.0/dist/maplibre-gl';
      const pendingAssets = window.modutaSeoulVectorAssets ??= new Map();
      function asset(tag, properties) {
        const url = properties.href ?? properties.src;
        if (!pendingAssets.has(url)) {
          const request = new Promise((resolve, reject) => {
            const element = document.createElement(tag);
            Object.assign(element, properties);
            element.onload = resolve;
            element.onerror = () => {
              element.remove();
              reject(new Error('Cannot load the vector map library'));
            };
            document.head.appendChild(element);
          }).catch(error => {
            pendingAssets.delete(url);
            throw error;
          });
          pendingAssets.set(url, request);
        }
        return pendingAssets.get(url);
      }
      window.modutaSeoulVectorLibraries = Promise.all([
        asset('link', {rel: 'stylesheet', href: `${mapLibre}.css`}),
        asset('script', {src: `${mapLibre}.js`}).then(() => asset('script', {
          src: 'https://cdn.jsdelivr.net/npm/@maplibre/maplibre-gl-leaflet@0.1.4/leaflet-maplibre-gl.js',
        })),
      ]).then(() => window.MaplibreGLLeaflet.maplibreGL).catch(error => {
        delete window.modutaSeoulVectorLibraries;
        throw error;
      });
    }
    return window.modutaSeoulVectorLibraries;
  }

  let loading = false;
  function stopListening() {
    selectedLayer.off('add', start);
    map.off('resize', start);
    map.off('unload', stopListening);
    window.removeEventListener('online', start);
  }

  function start() {
    if (loading || !map.hasLayer(selectedLayer) || !host.clientWidth || !host.clientHeight) return;
    loading = true;
    void loadLibraries().then(createLayer => {
      if (!host.isConnected || !map.getPane(paneName)) return;
      let layer;
      try {
        layer = createLayer({pane: paneName, style: style(), interactive: false, padding: 0.12,
          renderWorldCopies: false, attributionControl: false, maplibreLogo: false,
          localIdeographFontFamily: 'sans-serif',
          attribution: '<a href="https://openfreemap.org/">OpenFreeMap</a> · '
            + '<a href="https://openmaptiles.org/">© OpenMapTiles</a>',
        });
        layer.on('add', () => {
          const view = layer.getMaplibreMap();
          if (!view) return;
          const ready = () => {
            if (!view.getSource('openmaptiles') || !view.isSourceLoaded('openmaptiles')) return;
            const hasTiles = ['water', 'transportation'].some(sourceLayer =>
              view.querySourceFeatures('openmaptiles', {sourceLayer}).length > 0);
            if (!hasTiles) return;
            pane.style.visibility = 'visible';
            host.dataset.seoulBasemap = 'vector';
            view.off('idle', ready);
          };
          view.on('idle', ready);
        });
        layer.on('remove', () => {
          pane.style.visibility = 'hidden';
          host.dataset.seoulBasemap = 'fallback';
        });
        selectedLayer.addLayer(layer);
        stopListening();
      } catch {
        if (layer && selectedLayer.hasLayer(layer)) selectedLayer.removeLayer(layer);
        pane.style.visibility = 'hidden';
        host.dataset.seoulBasemap = 'fallback';
      }
    }).catch(() => {host.dataset.seoulBasemap = 'fallback';}).finally(() => {loading = false;});
  }
  selectedLayer.on('add', start);
  map.on('resize', start);
  map.on('unload', stopListening);
  window.addEventListener('online', start);
  start();
}
