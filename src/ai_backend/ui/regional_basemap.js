// Keep the replay canvas and city mask in place when switching backgrounds.
function installRegionalBasemap(map, geography, majorRoads, bounds, source, operations = false, vectorBasemap = null) {
  if (!map || map.getPane('cityDistricts')) return;
  const districtPane = map.createPane('cityDistricts');
  districtPane.style.zIndex = 230;
  districtPane.style.pointerEvents = 'none';
  const labelPane = map.createPane('cityDistrictNames');
  labelPane.style.zIndex = 240;
  labelPane.style.pointerEvents = 'none';

  const districts = L.geoJSON(geography, {
    pane: 'cityDistricts',
    interactive: false,
    attribution: `<a href="${source}">통계청 구 경계 (2013)</a>`,
    style: feature => feature.geometry.type === 'LineString'
      ? {color: operations ? '#254358' : '#a3cbd7', weight: 6, opacity: 1}
      : {color: operations ? '#243846' : '#c1cbc8', weight: 1,
        fillColor: operations ? '#122331' : '#f5f6ef', fillOpacity: 1},
    onEachFeature(feature, layer) {
      if (feature.geometry.type === 'Polygon') {
        const label = document.createElement('span');
        label.textContent = feature.properties.name;
        layer.bindTooltip(label, {
          permanent: true, direction: 'center', pane: 'cityDistrictNames',
          className: 'city-district-label', opacity: 1,
        });
      }
    },
  });
  // Keep roads above district fills but below names, stations and moving bikes.
  const roadPane = map.createPane('cityMajorRoads');
  roadPane.style.zIndex = 235;
  roadPane.style.pointerEvents = 'none';
  const roadStyles = {
    primary: {color: '#c4bdae', weight: 1.3},
    trunk: {color: '#c7ad87', weight: 1.8},
    motorway: {color: '#baa278', weight: 2.2},
  };
  const roads = majorRoads && L.geoJSON(majorRoads, {
    pane: 'cityMajorRoads', interactive: false,
    attribution: '<a href="https://openfreemap.org/">OpenFreeMap</a> · <a href="https://openmaptiles.org/">© OpenMapTiles</a>',
    style: feature => operations
      ? {color: '#365261', weight: 1, opacity: 0.55}
      : roadStyles[feature.properties.class],
  });
  const simple = L.layerGroup([districts]);

  const neighborhood = L.tileLayer('https://tiles.stadiamaps.com/tiles/alidade_smooth/{z}/{x}/{y}{r}.png', {
    bounds, noWrap: true, maxZoom: 19,
    attribution: '&copy; <a href="https://stadiamaps.com/">Stadia Maps</a> · &copy; <a href="https://openmaptiles.org/">OpenMapTiles</a>',
  });
  const streets = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    bounds, noWrap: true, maxZoom: 19,
  });
  // Keep an offline district map available even without a local road layer.
  map.attributionControl.addAttribution('&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>');
  const layers = {'생활 지도': neighborhood, '간략 지도': simple};
  const roadMap = roads && L.layerGroup([districts, roads]);
  if (roadMap) layers[operations && vectorBasemap ? '관제 지도 · 오프라인' : operations ? '관제 지도' : '주요 도로 지도'] = roadMap;
  layers['상세 지도'] = streets;
  if (operations) {
    if (vectorBasemap) {
      const vectorOption = L.layerGroup([roadMap || simple]).addTo(map);
      layers['관제 지도 · 벡터'] = vectorOption;
      vectorBasemap(map, vectorOption);
    } else {
      (roadMap || simple).addTo(map);
    }
    if (roads) {
      const adjustRoads = () => {
        const overview = map.getZoom() < 13;
        roads.setStyle({weight: overview ? 0.6 : 1, opacity: overview ? 0.28 : 0.55});
      };
      map.on('zoomend', adjustRoads);
      adjustRoads();
    }
  } else {
    (roads ? neighborhood : simple).addTo(map);
  }
  L.control.layers(layers, {}, {
    collapsed: operations, position: 'topright',
  }).addTo(map);
}
