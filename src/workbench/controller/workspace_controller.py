"""Workspace controller: the set of open projects (one WorkflowController each).

Independent of Qt. It owns the application rules about projects: which ones
are open and in which order, which one is active, that a file is opened only
once, and that a project with unsaved changes is not closed unless the caller
explicitly discards them. The view only asks the user (dialogs) and draws the
tabs from the events below.

Events (name, payload), delivered synchronously in the calling thread:

* ``project_added``: ``controller``, ``index``.
* ``project_removed``: ``controller``, ``index``.
* ``project_moved``: ``source``, ``target`` (indices).
* ``active_changed``: ``controller`` (or ``None`` when no project is open).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .workflow_controller import WorkflowController

Observer = Callable[[str, dict[str, Any]], None]


class WorkspaceController:
    def __init__(self, *, dispatcher: Callable[[Callable[[], None]], None] | None = None,
                 run_in_background: bool = True):
        self.dispatcher = dispatcher
        self.run_in_background = run_in_background
        self._projects: list[WorkflowController] = []
        self._active: WorkflowController | None = None
        self._observers: list[Observer] = []

    # ------------------------------------------------------------------ observers
    def subscribe(self, observer: Observer) -> None:
        self._observers.append(observer)

    def _emit(self, event: str, **payload: Any) -> None:
        for observer in list(self._observers):
            observer(event, payload)

    # ------------------------------------------------------------------ queries
    @property
    def projects(self) -> list[WorkflowController]:
        return list(self._projects)

    @property
    def active(self) -> WorkflowController | None:
        return self._active

    def __len__(self) -> int:
        return len(self._projects)

    def index_of(self, controller: WorkflowController) -> int:
        return self._projects.index(controller)

    def find_by_path(self, path: str | Path) -> WorkflowController | None:
        target = Path(path).resolve()
        for controller in self._projects:
            if controller.path is not None and controller.path.resolve() == target:
                return controller
        return None

    def unsaved(self, controllers: list[WorkflowController] | None = None) -> list[WorkflowController]:
        """Projects (all, or the given ones) with unsaved changes."""
        return [c for c in (self._projects if controllers is None else controllers) if c.dirty]

    # ------------------------------------------------------------------ opening
    def _add(self, setup: Callable[[WorkflowController], None]) -> WorkflowController:
        controller = WorkflowController(dispatcher=self.dispatcher, run_in_background=self.run_in_background)
        setup(controller)  # a failure (bad file, unknown template) adds nothing
        self._projects.append(controller)
        self._emit("project_added", controller=controller, index=len(self._projects) - 1)
        self.activate(controller)
        return controller

    def new_from_template(self, template_id: str) -> WorkflowController:
        return self._add(lambda c: c.new_from_template(template_id))

    def new_project(self, name: str | None = None) -> WorkflowController:
        return self._add(lambda c: c.new_project(name))

    def open(self, path: str | Path) -> WorkflowController:
        """Open a ``.qmlflow``; if it is already open, activate that project instead."""
        existing = self.find_by_path(path)
        if existing is not None:
            self.activate(existing)
            return existing
        return self._add(lambda c: c.open(path))

    # ------------------------------------------------------------------ active project and order
    def activate(self, controller: WorkflowController | None) -> None:
        if controller is not None and controller not in self._projects:
            raise ValueError("el proyecto no está abierto")
        if controller is not self._active:
            self._active = controller
            self._emit("active_changed", controller=controller)

    def move(self, source: int, target: int) -> None:
        if source == target or not (0 <= source < len(self._projects) and 0 <= target < len(self._projects)):
            return
        self._projects.insert(target, self._projects.pop(source))
        self._emit("project_moved", source=source, target=target)

    # ------------------------------------------------------------------ closing
    def close(self, controller: WorkflowController, *, discard: bool = False) -> bool:
        """Close a project. Returns False (and keeps it) if it has unsaved changes and
        ``discard`` is False; a running execution is cancelled first."""
        if controller not in self._projects:
            return True
        if controller.dirty and not discard:
            return False
        if controller.is_running:
            controller.cancel()
            controller.wait(5)
        index = self._projects.index(controller)
        self._projects.pop(index)
        self._emit("project_removed", controller=controller, index=index)
        if controller is self._active:
            # Activate the neighbour that takes its place, or the previous one.
            neighbour = self._projects[min(index, len(self._projects) - 1)] if self._projects else None
            self._active = None
            self.activate(neighbour)
            if neighbour is None:
                self._emit("active_changed", controller=None)
        return True

    def close_others(self, keep: WorkflowController, *, discard: bool = False) -> bool:
        return all(self.close(c, discard=discard) for c in self.projects if c is not keep)

    def close_all(self, *, discard: bool = False) -> bool:
        if not discard and self.unsaved():
            return False
        for controller in reversed(self.projects):
            self.close(controller, discard=True)
        return True

    def shutdown(self) -> None:
        """Stop every running execution (application exit)."""
        for controller in self._projects:
            if controller.is_running:
                controller.cancel()
                controller.wait(5)
