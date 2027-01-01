"""Common headings and empty states for the learning dashboard."""

from html import escape

from nicegui import ui


def workspace_heading(title: str, icon: str) -> None:
    with ui.element("div").classes("workspace-heading catalog-title"):
        ui.icon(icon, size="19px").classes("workspace-icon").props('aria-hidden="true"')
        ui.html(f"<h2>{escape(title)}</h2>")


def empty_state(message: str, icon: str) -> None:
    with ui.element("div").classes("dashboard-empty"):
        ui.icon(icon, size="22px").props('aria-hidden="true"')
        ui.label(message)
