"""지역 경계와 배경 지도. 재생 데이터나 학습 입력 없이도 표시할 수 있다."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nicegui import ui

from ai_backend.features.regions import DAEJEON, REGION_LABELS, SEOUL

_BASEMAP_JS = (
    Path(__file__).with_name("regional_basemap.js").read_text(encoding="utf-8")
)
_SEOUL_VECTOR_JS = (
    Path(__file__).with_name("seoul_vector_basemap.js").read_text(encoding="utf-8")
)


@dataclass(frozen=True)
class MapConfig:
    service: str
    source: str
    major_roads: bool = False


MAPS = {
    SEOUL: MapConfig("따릉이", "https://github.com/southkorea/seoul-maps", True),
    DAEJEON: MapConfig("타슈", "https://github.com/southkorea/southkorea-maps"),
}


@dataclass(frozen=True)
class RegionalMap:
    region: str
    ring: list[list[float]]
    bounds: list[list[float]]
    geography: str
    roads: str

    @property
    def label(self):
        return REGION_LABELS[self.region]

    @property
    def title(self):
        return f"{self.label} {MAPS[self.region].service} 시뮬레이션"

    @property
    def center(self):
        return tuple((low + high) / 2 for low, high in zip(*self.bounds, strict=True))

    def fit(self, view):
        view.run_map_method(
            "fitBounds", self.bounds, {"padding": [10, 10], "animate": False}
        )

    def create(self, *, operations=False):
        view = (
            ui.leaflet(
                center=self.center,
                zoom=11,
                options={
                    "maxBounds": self.bounds,
                    "maxBoundsViscosity": 1,
                    "zoomSnap": 0.25,
                    "minZoom": 9.5,
                    "maxZoom": 19,
                },
            )
            .classes("w-full h-full rounded-lg")
            .mark(f"map-{self.region}")
        )
        if operations:
            view.classes("seoul-control-map")
        view.clear_layers()
        # 경계 외부의 타일과 재생 마커를 가리고 시 외곽선을 그린다.
        world = [[-85, -180], [-85, 180], [85, 180], [85, -180]]
        style = {"pane": "shadowPane", "smoothFactor": 0}
        view.generic_layer(
            name="polygon",
            args=[
                [world, self.ring],
                {
                    **style,
                    "fillRule": "evenodd",
                    "fillColor": "#0a1520" if operations else "#edf1f3",
                    "fillOpacity": 1,
                    "stroke": False,
                    "interactive": True,
                    "bubblingMouseEvents": False,
                },
            ],
        )
        view.generic_layer(
            name="polygon",
            args=[
                self.ring,
                {
                    **style,
                    "fill": False,
                    "weight": 2,
                    "color": "#47747b" if operations else "#486976",
                    "interactive": False,
                },
            ],
        )

        def initialize():
            source = json.dumps(MAPS[self.region].source)
            vector = (
                f",({_SEOUL_VECTOR_JS})" if operations and self.region == SEOUL else ""
            )
            ui.run_javascript(
                f"({_BASEMAP_JS})(getElement({view.id})?.map,"
                f"{self.geography},{self.roads},{json.dumps(self.bounds)},{source},"
                f"{json.dumps(operations)}{vector})"
            )
            self.fit(view)

        view.on("init", initialize)
        return view


@lru_cache(maxsize=len(MAPS))
def regional_map(region: str) -> RegionalMap:
    if region not in MAPS:
        raise ValueError(f"지도를 지원하지 않는 지역입니다. {region}")

    def read(kind):
        return (
            Path(__file__)
            .with_name(f"{region}_{kind}.geojson")
            .read_text(encoding="utf-8")
        )

    boundary = json.loads(read("boundary"))["geometry"]
    if boundary["type"] != "Polygon" or len(boundary["coordinates"]) != 1:
        raise ValueError("지역 경계에는 외곽선 하나가 필요합니다.")
    # GeoJSON은 경도·위도, Leaflet은 위도·경도 순서다.
    ring = [[lat, lon] for lon, lat in boundary["coordinates"][0]]
    bounds = [[op(p[i] for p in ring) for i in (0, 1)] for op in (min, max)]
    roads = read("major_roads") if MAPS[region].major_roads else "null"
    return RegionalMap(region, ring, bounds, read("basemap"), roads)


def fullscreen_buttons():
    ui.button("지도 전체화면", icon="fullscreen").props("outline").classes(
        "enter-map-fullscreen"
    ).on(
        "click",
        js_handler="e => e.currentTarget.closest('.replay-card').requestFullscreen()",
    )
    ui.button("전체화면 종료", icon="fullscreen_exit").props("outline").classes(
        "exit-map-fullscreen"
    ).on("click", js_handler="() => document.exitFullscreen()")
