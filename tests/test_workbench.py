"""QML Workbench: model, phase-C parity, controller and a headless view smoke test."""

import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.workbench.controller import WorkflowController
from src.workbench.model import (DONE, INCOMPLETE, PENDING, Engine, ParameterError, Workflow, WorkflowError,
                                 get_node_type, list_templates, load_template)
from src.workbench.model.algorithms import algorithms
from src.workbench.model.nodes.dataset import load_builtin
from src.workbench.model.preprocessing import split_and_preprocess

ROOT = Path(__file__).resolve().parents[1]


def small_flow(steps=3, optimizer="adam") -> Workflow:
    workflow = Workflow()
    data = workflow.add_node("dataset", params={"source": "iris-binary"}, node_id="d")
    qml = workflow.add_node("qml", params={"optimizer": optimizer, "max_steps": steps}, node_id="q")
    evaluation = workflow.add_node("evaluation", node_id="e")
    results = workflow.add_node("results", node_id="r")
    workflow.connect(data, "data", qml, "data")
    workflow.connect(qml, "result", evaluation, "result")
    workflow.connect(evaluation, "report", results, "report")
    return workflow


class ParameterAndGraphTests(unittest.TestCase):
    def test_split_percentages_must_sum_100(self):
        node = get_node_type("qml")
        values = node.default_parameters()
        values["test_percent"] = 20
        with self.assertRaisesRegex(ParameterError, "sumar 100"):
            node.validate_parameters(values)

    def test_schema_depends_on_selected_optimizer(self):
        node = get_node_type("qml")
        values = node.default_parameters()
        lr = next(p for p in node.parameter_schema(values) if p.name == "learning_rate")
        self.assertTrue(lr.is_visible({**values, "optimizer": "adam"}))
        self.assertFalse(lr.is_visible({**values, "optimizer": "spsa"}))
        self.assertGreaterEqual(len(algorithms()), 1)

    def test_connections_are_type_checked_and_acyclic(self):
        workflow = Workflow()
        d = workflow.add_node("dataset")
        e = workflow.add_node("evaluation")
        q = workflow.add_node("qml")
        self.assertIn("incompatibles", workflow.can_connect(d, "data", e, "result"))
        workflow.connect(d, "data", q, "data")
        self.assertIn("ya está conectada", workflow.can_connect(d, "data", q, "data"))
        with self.assertRaises(WorkflowError):
            workflow.connect(q, "result", q, "data")

    def test_branching_graph_runs_two_models_from_one_dataset(self):
        workflow = small_flow(steps=2)
        q2 = workflow.add_node("qml", params={"optimizer": "spsa", "max_steps": 2})
        e2 = workflow.add_node("evaluation")
        workflow.connect("d", "data", q2, "data")
        workflow.connect(q2, "result", e2, "result")
        states = Engine().run(workflow)
        self.assertTrue(all(state == DONE for state in states.values()), states)

    def test_every_qcnn_architecture_runs_and_reports_its_structure(self):
        expected = {"v1": 8, "v1-param-pool": 12, "qibo": 42}
        for architecture, n_weights in expected.items():
            workflow = small_flow(steps=1, optimizer="spsa")
            workflow.set_params("q", {"architecture": architecture})
            engine = Engine()
            states = engine.run(workflow)
            self.assertTrue(all(state == DONE for state in states.values()), (architecture, states))
            result = engine.outputs(workflow, "q")["result"]
            self.assertEqual(result.model_state["architecture"]["trainable_weights"], n_weights)
            self.assertEqual(np.asarray(result.model_state["best_weights"]).size, n_weights)

    def test_save_and_load_round_trip(self):
        workflow = small_flow()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flow.qmlflow"
            workflow.save(path)
            loaded = Workflow.load(path)
        self.assertEqual(loaded.to_dict(), workflow.to_dict())

    def test_template_is_an_editable_workflow(self):
        self.assertIn("clasificacion-qml", [t["id"] for t in list_templates()])
        workflow = load_template("clasificacion-qml")
        self.assertEqual(len(workflow.nodes), 4)
        self.assertEqual(len(workflow.links), 3)
        workflow.remove_node("evaluation")
        self.assertEqual(len(workflow.links), 1)


class EngineTests(unittest.TestCase):
    def test_states_caching_and_invalidation(self):
        workflow = small_flow(steps=2)
        engine = Engine()
        self.assertEqual(engine.state(workflow, "q"), PENDING)
        engine.run(workflow)
        self.assertEqual(engine.state(workflow, "r"), DONE)
        first = engine.outputs(workflow, "q")["result"]
        # Re-running reuses the cache (same object).
        engine.run(workflow)
        self.assertIs(engine.outputs(workflow, "q")["result"], first)
        # Changing a parameter invalidates that node and its descendants only.
        workflow.set_params("q", {"max_steps": 3})
        self.assertEqual(engine.state(workflow, "d"), DONE)
        self.assertEqual(engine.state(workflow, "q"), PENDING)
        self.assertEqual(engine.state(workflow, "r"), PENDING)
        workflow.disconnect(next(l for l in workflow.links.values() if l.target_node == "q").link_id)
        self.assertEqual(engine.state(workflow, "r"), INCOMPLETE)

    def test_errors_are_reported_not_raised(self):
        workflow = Workflow()
        workflow.add_node("dataset", params={"source": "csv", "csv_path": "no-existe.csv"}, node_id="d")
        states = Engine().run(workflow)
        self.assertEqual(states["d"], "error")


class PhaseCParityTests(unittest.TestCase):
    """A workflow configured like phase C reproduces the stored runs."""

    def run_case(self, source, dataset, seed, optimizer, encoding, extra):
        path = ROOT / f"results/variational/C-partitions/{dataset}/ds{seed}/{optimizer}-{encoding}/run-{encoding}-{optimizer}-init19.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        workflow = Workflow()
        d = workflow.add_node("dataset", params={"source": source})
        q = workflow.add_node("qml", params={"split_seed": seed, "optimizer": optimizer, "encoding": encoding,
                                             "max_steps": 100, "init_seed": 19, "execution_seed": 101, **extra})
        e = workflow.add_node("evaluation")
        workflow.connect(d, "data", q, "data")
        workflow.connect(q, "result", e, "result")
        engine = Engine()
        engine.run(workflow)
        result = engine.outputs(workflow, q)["result"]
        report = engine.outputs(workflow, e)["report"]
        self.assertEqual(result.checkpoint["step"], stored["training"]["best_step"])
        self.assertAlmostEqual(result.checkpoint["validation_loss"], stored["training"]["best_validation_loss"],
                               places=12)
        self.assertEqual(report.metrics["test"]["accuracy"], stored["test"]["metrics"]["accuracy"])
        # Layer-2 weights w1..w3 do not influence the output (log section 37); compare the live ones.
        live = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
        ours, theirs = np.array(result.model_state["best_weights"]), np.array(stored["training"]["best_weights"])
        for index in live:
            self.assertAlmostEqual(ours[index], theirs[index], places=9)

    def test_iris_adam_angle(self):
        self.run_case("iris-binary", "iris", 1, "adam", "angle", {"learning_rate": 0.1})

    def test_breast_cancer_sequential_phase_with_pca(self):
        self.run_case("breast-cancer", "breast-cancer", 3, "sequential", "phase", {})

    def test_partitions_match_the_historical_loader(self):
        from experiments.run_variational_benchmark import load_partitions

        for source, dataset in (("iris-binary", "iris"), ("breast-cancer", "breast-cancer")):
            data, _ = load_partitions(dataset, 5, 4)
            splits = split_and_preprocess(load_builtin(source), train_percent=70, validation_percent=15, seed=5,
                                          n_features=4, reduction="auto")
            for name in ("train", "validation", "test"):
                np.testing.assert_array_equal(splits.get(name)[0], data[name][0])
                np.testing.assert_array_equal(splits.get(name)[1], data[name][1])


class ControllerTests(unittest.TestCase):
    def test_events_run_and_cancel(self):
        controller = WorkflowController(run_in_background=False)
        events = []
        controller.subscribe(lambda name, payload: events.append((name, payload)))
        controller.new_from_template("clasificacion-qml")
        controller.set_params("qml", {"max_steps": 2})
        controller.run()
        finished = [p for n, p in events if n == "run_finished"][-1]
        self.assertTrue(all(s == DONE for s in finished["states"].values()))
        self.assertIsNotNone(controller.outputs("results")["report"])
        with self.assertRaises(ParameterError):
            controller.set_params("qml", {"train_percent": 90})
        with tempfile.TemporaryDirectory() as tmp:
            saved = controller.save(Path(tmp) / "p")
            self.assertEqual(saved.suffix, ".qmlflow")
            self.assertFalse(controller.dirty)

    def test_cancellation_stops_training(self):
        controller = WorkflowController(run_in_background=True)
        controller.new_from_template("clasificacion-qml")
        controller.set_params("qml", {"optimizer": "adam", "max_steps": 5000})
        controller.run()
        controller.cancel()
        controller.wait(60)
        self.assertFalse(controller.is_running)
        self.assertNotEqual(controller.state("qml"), DONE)

    def test_training_callback_does_not_change_results(self):
        from src.fast_qcnn import FastQCNNConfig
        from src.variational_training import FastEvaluator, VariationalTrainingConfig, train_variational_qcnn

        rng = np.random.default_rng(0)
        x, y = rng.uniform(0, 1, (10, 4)), np.where(rng.random(10) > 0.5, 1.0, -1.0)
        config = VariationalTrainingConfig(optimizer="spsa", max_steps=6, shots=50)
        args = (x, y, x[:4], y[:4], np.zeros((2, 4)), FastEvaluator(FastQCNNConfig(4)), config)
        plain = train_variational_qcnn(*args, np.random.default_rng(3))
        seen = []
        with_cb = train_variational_qcnn(*args, np.random.default_rng(3), callback=lambda r: seen.append(r["step"]))
        np.testing.assert_array_equal(plain.best_weights, with_cb.best_weights)
        self.assertEqual(seen, list(range(7)))
        stopped = train_variational_qcnn(*args, np.random.default_rng(3), callback=lambda r: r["step"] < 2)
        self.assertEqual((stopped.stop_reason, stopped.steps_completed), ("cancelled", 2))

    def test_estimate_node_connected_and_disconnected(self):
        controller = WorkflowController(run_in_background=False)
        controller.new_from_template("clasificacion-qml")
        ok = controller.estimate_node("qml")
        self.assertIsNotNone(ok)
        self.assertEqual(ok["status"], "ok")
        self.assertGreater(ok["estimate"].simulation.seconds, 0.0)
        self.assertGreater(ok["estimate"].hardware.training_circuits, 0)

        link = next(l for l in controller.workflow.links.values() if l.target_node == "qml")
        controller.disconnect(link.link_id)
        missing = controller.estimate_node("qml")
        self.assertEqual(missing["status"], "missing_dataset")
        self.assertIsNone(controller.estimate_node("dataset"))

    def test_estimate_rules_async_estimate_and_final_report(self):
        controller = WorkflowController(run_in_background=False)
        controller.new_from_template("clasificacion-qml")
        # Which nodes can be estimated is declared by the model's node types.
        self.assertEqual({n for n in controller.workflow.nodes if controller.supports_estimate(n)}, {"qml"})
        self.assertFalse(controller.supports_estimate(None))
        received = []
        controller.estimate_node_async("qml", None, received.append)
        self.assertEqual(received[0]["status"], "ok")
        controller.estimate_node_async("dataset", None, received.append)
        self.assertIsNone(received[1])

        controller = WorkflowController(small_flow(steps=2), run_in_background=False)
        states = {}
        controller.subscribe(lambda ev, pl: states.update(pl["states"]) if ev == "run_finished" else None)
        controller.run()
        report = controller.final_report(states)
        self.assertIsNotNone(report)
        self.assertIs(report, controller.report("r"))
        self.assertIsNone(controller.final_report({}))

    def test_new_project_takes_its_name_through_the_controller(self):
        controller = WorkflowController(run_in_background=False)
        controller.new_project("Mi experimento")
        self.assertEqual((controller.workflow.name, controller.display_name, controller.dirty),
                         ("Mi experimento", "Mi experimento", True))
        with tempfile.TemporaryDirectory() as tmp:
            controller.save(Path(tmp) / "guardado")
            self.assertEqual(controller.display_name, "guardado")


class WorkspaceControllerTests(unittest.TestCase):
    """Open-project rules, without Qt."""

    def setUp(self):
        from src.workbench.controller import WorkspaceController

        self.workspace = WorkspaceController(run_in_background=False)
        self.events = []
        self.workspace.subscribe(lambda ev, pl: self.events.append((ev, pl)))

    def names(self, event):
        return [pl for ev, pl in self.events if ev == event]

    def test_open_activate_move_and_close_with_unsaved_changes(self):
        ws = self.workspace
        first = ws.new_from_template("clasificacion-qml")
        second = ws.new_project("Segundo")
        self.assertEqual(ws.projects, [first, second])
        self.assertIs(ws.active, second)
        self.assertEqual([pl["index"] for pl in self.names("project_added")], [0, 1])

        ws.activate(first)
        self.assertIs(ws.active, first)
        ws.move(0, 1)
        self.assertEqual(ws.projects, [second, first])
        self.assertEqual(self.names("project_moved")[-1], {"source": 0, "target": 1})

        # Unsaved changes are kept unless the caller discards them.
        self.assertTrue(first.dirty)
        self.assertFalse(ws.close(first))
        self.assertEqual(len(ws), 2)
        self.assertEqual(ws.unsaved(), [second, first])
        self.assertTrue(ws.close(first, discard=True))
        self.assertIs(ws.active, second)  # the neighbour becomes active
        self.assertFalse(ws.close_all())
        self.assertTrue(ws.close_all(discard=True))
        self.assertEqual(len(ws), 0)
        self.assertIsNone(ws.active)
        self.assertIsNone(self.names("active_changed")[-1]["controller"])

    def test_a_file_is_opened_once_and_failures_add_nothing(self):
        ws = self.workspace
        with tempfile.TemporaryDirectory() as tmp:
            saved = ws.new_from_template("clasificacion-qml").save(Path(tmp) / "flujo")
            ws.close_all(discard=True)
            opened = ws.open(saved)
            self.assertFalse(opened.dirty)
            ws.new_project()
            self.assertIs(ws.open(str(saved)), opened)
            self.assertIs(ws.active, opened)
            self.assertEqual(len(ws), 2)
            self.assertTrue(ws.close_others(opened, discard=True))
            self.assertEqual(ws.projects, [opened])
        with self.assertRaises(Exception):
            ws.new_from_template("no-existe")
        self.assertEqual(len(ws), 1)


class ArchitectureTests(unittest.TestCase):
    """The MVC boundaries of the Workbench, checked on the source code."""

    WB = ROOT / "src" / "workbench"

    def sources(self, *parts):
        return {path: path.read_text(encoding="utf-8") for path in (self.WB.joinpath(*parts)).rglob("*.py")}

    def test_model_and_controller_do_not_import_qt_or_the_view(self):
        import re

        for layer in ("model", "controller"):
            for path, text in self.sources(layer).items():
                self.assertIsNone(re.search(r"^\s*(from|import) PySide6", text, re.M), path)
                self.assertIsNone(re.search(r"^\s*from \.\.(\.)?view", text, re.M), path)
        for path, text in self.sources("model").items():
            self.assertIsNone(re.search(r"^\s*from \.\.(\.)?controller", text, re.M), path)

    def test_view_does_not_write_the_model_nor_run_threads(self):
        import re

        for path, text in self.sources("view").items():
            # Writes go through public controller commands, never to the workflow or private API.
            self.assertIsNone(re.search(r"\.workflow\.\w+(\[[^\]]*\])?\s*=[^=]", text), path)
            self.assertIsNone(re.search(r"controller\._|\bc\._", text), path)
            # Background work (runs, estimates) is owned by the controller.
            self.assertIsNone(re.search(r"^\s*import threading|Thread\(", text, re.M), path)
            # Node-type rules are asked to the controller/model, not hard-coded in the view.
            self.assertIsNone(re.search(r"type_id\s*[!=]=\s*\"(qml|results)\"", text), path)

    def test_core_package_uses_one_import_style(self):
        # src/ is imported as a package (``python -m src.x``): internal imports are
        # relative, with no ``if __package__`` fallback to bare module names.
        for path in (ROOT / "src").glob("*.py"):
            self.assertNotIn("if __package__", path.read_text(encoding="utf-8"), path)


@unittest.skipUnless(__import__("importlib").util.find_spec("PySide6"), "PySide6 not installed")
class ViewSmokeTests(unittest.TestCase):
    def test_main_window_builds_runs_and_shows_results(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import time

        from PySide6.QtWidgets import QApplication

        from src.workbench.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        self.assertEqual(set(window.scene.nodes), {"dataset", "qml", "evaluation", "results"})
        self.assertEqual(len(window.scene.links), 3)
        window.scene.clearSelection()
        window.scene.nodes["qml"].setSelected(True)
        app.processEvents()
        self.assertEqual(window.settings.node_id, "qml")
        window.settings._fields["max_steps"].input.setValue(2)
        window.settings.apply()
        self.assertEqual(window.controller.workflow.nodes["qml"].params["max_steps"], 2)
        window.controller.run()
        deadline = time.time() + 120
        while (window.controller.is_running or window.current_report is None) and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
        self.assertEqual({i.state for i in window.scene.nodes.values()}, {"done"})
        # Results are shown in the bottom panels; double-click opens the full report.
        self.assertIs(window.chart_panel.report, window.current_report)
        self.assertGreater(window.chart_panel.table.rowCount(), 0)
        window._activate_node("results")
        self.assertEqual(len(window._results_windows), 1)
        window.apply_theme("light")
        window.apply_theme("dark")
        # View menu toggles panels; clearing empties the bottom panels.
        window.panel_actions["nodes"].setChecked(False)
        self.assertTrue(window.palette_widget.isHidden())
        window.panel_actions["chart"].setChecked(False)
        window.panel_actions["detail"].setChecked(False)
        self.assertTrue(window.bottom.isHidden())
        window.reset_layout()
        self.assertFalse(window.bottom.isHidden())
        window.clear_results()
        self.assertIsNone(window.chart_panel.report)
        self.assertEqual(window.chart_panel.table.rowCount(), 0)

    def test_form_changes_apply_without_button_and_export(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import time

        from PySide6.QtWidgets import QApplication

        from src.workbench.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.controller.set_params("qml", {"max_steps": 2})
        window.scene.nodes["results"].setSelected(True)
        app.processEvents()
        with tempfile.TemporaryDirectory() as tmp:
            window.settings._fields["export_json"].input.setChecked(True)
            window.settings._fields["json_path"].input.setText(str(Path(tmp) / "informe.json"))
            window.settings._fields["export_csv"].input.setChecked(True)
            window.settings._fields["csv_path"].input.setText(str(Path(tmp) / "metricas.csv"))
            app.processEvents()
            window.controller.run()
            deadline = time.time() + 120
            while (window.controller.is_running or window.current_report is None) and time.time() < deadline:
                app.processEvents()
                time.sleep(0.02)
            report = json.loads((Path(tmp) / "informe.json").read_text(encoding="utf-8"))
            self.assertEqual(set(report["predictions"]), {"train", "validation", "test"})
            header = (Path(tmp) / "metricas.csv").read_text(encoding="utf-8-sig").splitlines()
            self.assertTrue(header[0].startswith("modelo;particion;accuracy"))
            self.assertIn(",", header[1].split(";")[2])  # decimal comma
        window.controller.dirty = False
        window.close()
        window.controller.dirty = False
        window.close()

    def test_canvas_drag_connects_detaches_and_rejects_incompatible_ports(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication

        from src.workbench.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.resize(1400, 820)
        window.show()
        window.view.resetTransform()
        window.view.centerOn(390, 40)
        app.processEvents()
        viewport = window.view.viewport()

        def point(node, port, output):
            return window.view.mapFromScene(window.scene.nodes[node].port(port, output).scene_center())

        def drag(start, end):
            QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
            QTest.mouseMove(viewport, end)
            QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, end)
            app.processEvents()

        def links():
            return sorted((l.source_node, l.target_node) for l in window.controller.workflow.links.values())

        start = point("evaluation", "result", False)
        drag(start, start + QPoint(0, 150))  # pull the link off the input
        self.assertNotIn(("qml", "evaluation"), links())
        drag(point("qml", "result", True), point("evaluation", "result", False))
        self.assertIn(("qml", "evaluation"), links())
        messages = []
        window.scene.message.connect(messages.append)
        drag(point("dataset", "data", True), point("results", "report", False))
        self.assertNotIn(("dataset", "results"), links())
        self.assertTrue(any("incompatibles" in m for m in messages))
        window.controller.dirty = False
        window.close()

    def test_estimate_panel_visibility_and_deteniendo_cancel_state(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import time

        from PySide6.QtWidgets import QApplication

        from src.workbench.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.show()
        window.scene.nodes["dataset"].setSelected(True)
        app.processEvents()
        self.assertFalse(window.settings.estimate_panel.isVisible())

        window.scene.clearSelection()
        window.scene.nodes["qml"].setSelected(True)
        app.processEvents()
        self.assertTrue(window.settings.estimate_panel.isVisible())
        deadline = time.time() + 10
        while "~" not in window.settings.estimate_panel.sim_value.text() and time.time() < deadline:
            app.processEvents()
            time.sleep(0.02)
        self.assertIn("~", window.settings.estimate_panel.sim_value.text())
        self.assertIn("~", window.settings.estimate_panel.hw_value.text())

        # Start a slow noisy qibo sequential run and cancel immediately -> button switches to "Deteniendo".
        window.controller.set_params("qml", {
            "architecture": "qibo",
            "optimizer": "sequential",
            "execution": "noisy",
            "max_steps": 50,
        })
        window.controller.run()
        t_wait = time.time() + 5
        while not window.controller.is_running and time.time() < t_wait:
            app.processEvents()
            time.sleep(0.005)
        app.processEvents()
        window._run_or_cancel()
        self.assertIn("Deteniendo", window.run_button.text())
        self.assertFalse(window.run_button.isEnabled())

        t_stop = time.time() + 10
        while window.controller.is_running and time.time() < t_stop:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        self.assertFalse(window.controller.is_running)
        self.assertTrue(window.run_button.isEnabled())
        self.assertIn("Ejecutar", window.run_button.text())

        window.controller.dirty = False
        window.close()

    def test_canvas_toolbar_icons_and_grid_toggle(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QToolButton

        from src.workbench.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.show()
        app.processEvents()

        buttons = window.canvas_toolbar.findChildren(QToolButton)
        self.assertGreaterEqual(len(buttons), 6)
        for btn in buttons:
            self.assertFalse(btn.icon().isNull(), f"Missing icon on {btn.text() or btn.toolTip()}")

        node = window.scene.nodes["qml"]
        self.assertTrue(window.snap_button.isChecked())
        self.assertTrue(window.scene.snap)
        node.setPos(10, 10)
        self.assertEqual((node.x(), node.y()), (0.0, 0.0))

        window.snap_button.setChecked(False)
        window._toggle_snap()
        app.processEvents()
        self.assertFalse(window.scene.snap)
        node.setPos(10, 10)
        self.assertEqual((node.x(), node.y()), (10.0, 10.0))

        window.apply_theme("light")
        window.apply_theme("dark")
        app.processEvents()
        for btn in buttons:
            self.assertFalse(btn.icon().isNull())

        window.controller.dirty = False
        window.close()

    def test_multiple_projects_open_switch_save_and_close(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from src.workbench.view.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.show()
        app.processEvents()
        self.assertEqual(window.project_tabs.count(), 1)

        empty_sess = window.open_empty_project("Segundo")
        tpl_sess = window.open_template("clasificacion-qml")
        app.processEvents()
        self.assertEqual(window.project_tabs.count(), 3)
        self.assertIs(window.controller, tpl_sess.controller)
        self.assertEqual(len(window.scene.nodes), 4)

        window.project_tabs.setCurrentIndex(1)
        app.processEvents()
        self.assertIs(window.controller, empty_sess.controller)
        self.assertIs(window.settings.controller, empty_sess.controller)
        self.assertEqual(len(window.scene.nodes), 0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "segundo"
            saved = window.controller.save(path)
            self.assertEqual(saved.suffix, ".qmlflow")
            self.assertTrue(window.close_project(force=True))
            self.assertEqual(window.project_tabs.count(), 2)

            reopened = window.open_project(saved)
            app.processEvents()
            self.assertEqual(window.project_tabs.count(), 3)
            self.assertIs(window.controller, reopened.controller)

            reused = window.open_project(saved)
            app.processEvents()
            self.assertEqual(window.project_tabs.count(), 3)
            self.assertIs(reused, reopened)

        self.assertTrue(window.close_all_projects(force=True))
        app.processEvents()
        self.assertEqual(window.project_tabs.count(), 0)
        self.assertIsNone(window.controller)
        self.assertIs(window._canvas_stack.currentWidget(), window._empty_workspace)
        self.assertFalse(window.save_button.isEnabled())
        self.assertFalse(window.run_button.isEnabled())

        window.open_template("clasificacion-qml")
        app.processEvents()
        self.assertEqual(window.project_tabs.count(), 1)
        self.assertTrue(window.save_button.isEnabled())
        self.assertTrue(window.run_button.isEnabled())

        self.assertTrue(window.close_all_projects(force=True))
        window.close()

    def test_project_tabs_keep_stable_sizes_and_start_page_fills_workspace(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QFont, QFontMetrics
        from PySide6.QtWidgets import QApplication, QTabBar

        from src.workbench.view.main_window import MainWindow, ProjectTabBar

        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        window.show()
        app.processEvents()
        tabs = window.project_tabs

        def widths():
            app.processEvents()
            return [tabs.tabRect(i).width() for i in range(tabs.count())]

        first = widths()[0]
        window.open_empty_project("Proyecto con un nombre bastante largo")
        window.open_template("clasificacion-qml")
        sizes = widths()
        # Same title -> same width, whichever tab is selected; never wider than the cap.
        self.assertEqual(sizes[0], first)
        self.assertEqual(sizes[2], first)
        tabs.setCurrentIndex(0)
        self.assertEqual(widths(), sizes)
        self.assertTrue(all(ProjectTabBar.MIN_WIDTH <= w <= ProjectTabBar.MAX_WIDTH for w in sizes))
        self.assertTrue(all(tabs.tabRect(i).height() == ProjectTabBar.HEIGHT for i in range(tabs.count())))

        # Widths come from the bold (selected) font, so selecting a tab never elides it.
        bold = QFont(tabs.font())
        bold.setWeight(QFont.DemiBold)
        text_width = QFontMetrics(bold).horizontalAdvance(tabs.tabText(0))
        expected = text_width + ProjectTabBar.TEXT_PADDING + ProjectTabBar.CLOSE_SPACE
        self.assertEqual(first, max(ProjectTabBar.MIN_WIDTH, min(ProjectTabBar.MAX_WIDTH, expected)))

        # Closing the middle tab keeps the others' widths; the close button closes its own tab.
        for session in window._sessions:
            session.controller.dirty = False
        window.close_project(1, force=True)
        self.assertEqual(widths(), [sizes[0], sizes[2]])
        tabs.tabButton(0, QTabBar.RightSide).click()
        app.processEvents()
        self.assertEqual(tabs.count(), 1)

        # No project: the tab bar hides (the «+» stays at the left) and the start
        # page takes the centre column without toolbar or result panels.
        self.assertTrue(window.close_all_projects(force=True))
        app.processEvents()
        self.assertFalse(tabs.isVisible())
        self.assertTrue(window.new_tab_button.isVisible())
        self.assertIs(window._canvas_stack.currentWidget(), window._empty_workspace)
        self.assertFalse(window.canvas_toolbar.isVisible())
        self.assertFalse(window.bottom.isVisible())
        self.assertEqual(set(window.start_cards), {"template", "blank", "open"})

        # The start page opens a template; the «Ver» choices come back.
        window.panel_actions["chart"].setChecked(False)
        window.start_cards["template"].click()
        app.processEvents()
        self.assertEqual(tabs.count(), 1)
        self.assertTrue(tabs.isVisible())
        self.assertTrue(window.canvas_toolbar.isVisible())
        self.assertTrue(window.bottom.isVisible())
        self.assertFalse(window.chart_panel.isVisible())
        window.panel_actions["chart"].setChecked(True)

        window.apply_theme("light")
        window.apply_theme("dark")

        # The window (and taskbar) use the Workbench logo, not Qt's generic icon.
        from src.workbench.view.icons import APP_ICON_SIZES, app_icon

        icon = window.windowIcon()
        self.assertFalse(icon.isNull())
        self.assertEqual(len(app_icon().availableSizes()), len(APP_ICON_SIZES))
        self.assertEqual(icon.pixmap(32, 32).toImage().pixelColor(16, 3).name(), "#181b21")

        window.controller.dirty = False
        window.close()


if __name__ == "__main__":
    unittest.main()
