"""Send replay frames to one or more maps on the same playback clock."""

from nicegui import ui

REPLAY_TICK_SECONDS = 0.6
REPLAY_TRANSITION_MS = 560


def show_replay_frame(views, clock, minute: int, *, smooth: bool = False) -> None:
    if not smooth:
        clock.set_text(f"{minute // 60:02d}:{minute % 60:02d}")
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
