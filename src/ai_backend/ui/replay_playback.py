"""Send replay frames to one or more maps on the same playback clock."""

from nicegui import ui

REPLAY_TICK_SECONDS = 0.6
REPLAY_TRANSITION_MS = 560


def road_cache_caption(data: dict) -> str:
    if data.get("road_routes"):
        return (
            f"도로망 캐시 일치 {data['road_covered']:,}건 · "
            f"캐시 미일치 {data['road_uncached']:,}건"
        )
    return data.get("road_warning", "")


def show_replay_frame(views, clock, minute: int, *, smooth: bool = False) -> None:
    label = f"{minute // 60:02d}:{minute % 60:02d}"
    if not smooth:
        clock.set_text(label)
    actions = []
    for index, view in enumerate(views):
        display = f"getHtmlElement({clock.id})" if index == 0 else "null"
        command = (
            f"animateTo({minute}, {REPLAY_TRANSITION_MS}, {display})"
            if smooth
            else f"frame({minute}, {display})"
        )
        actions.append(f"getElement({view.id})?.map?.modutaReplay?.{command}")
    if actions:
        ui.run_javascript(";".join(actions))
    elif not smooth:
        # Smooth playback writes directly to the browser, even if the server text is unchanged.
        ui.run_javascript(
            f"(() => {{const clock = getHtmlElement({clock.id}); "
            f"if (clock) clock.textContent = '{label}';}})()"
        )
