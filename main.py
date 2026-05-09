"""Automatic LED scanning with training and recognition modes."""

from __future__ import annotations

import json
import heapq
import math
import os
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from statistics import median

from color_sensor.hardware import DigilentController


MIN_SIGNAL_V = 0.0005
LED_SETTLE_S = 0.10
SCAN_INTERVAL_MS = 50
TRAINING_SAMPLES = 1000
MIN_TRAINING_SAMPLES = 20
MAX_TRAINING_SAMPLES = 100000
SMOOTHING_WINDOW = 3
K_NEIGHBORS = 5
MAX_MODEL_DISTANCE = 0.35
REFERENCE_NAMES = ("idle", "red", "blue")
DATA_DIR = Path(__file__).with_name("saved_training_data")
DATA_FILE = DATA_DIR / "training_sessions.json"
BG_COLOR = "#0f172a"
SIDEBAR_BG = "#111c33"
TEXT_COLOR = "#e5eefc"
MUTED_COLOR = "#a8b3c7"
BUTTON_BG = "#1f2937"
BUTTON_ACTIVE_BG = "#374151"
PROGRESS_BG = "#1e293b"
PROGRESS_FILL = "#38bdf8"


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def normalize(red_response_v: float, blue_response_v: float) -> tuple[float, float]:
    total_response_v = red_response_v + blue_response_v
    if total_response_v <= 0:
        return (0.0, 0.0)
    return (red_response_v / total_response_v, blue_response_v / total_response_v)


def distance(a: tuple[float, float], b: tuple[float, ...]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def average_vectors(vectors: list[tuple[float, ...]]) -> tuple[float, float]:
    if not vectors:
        return (0.0, 0.0)
    return (
        sum(vector[0] for vector in vectors) / len(vectors),
        sum(vector[1] for vector in vectors) / len(vectors),
    )


class ColorRecognitionApp:
    def __init__(self) -> None:
        self.controller = DigilentController()
        self.controller.open()
        self.controller.all_leds_off()

        self.mode = "training"
        self.scan_step = "off"
        self.baseline_v = 0.0
        self.red_vout_v = 0.0
        self.blue_vout_v = 0.0
        self.baseline_single_v = 0.0
        self.red_single_vout_v = 0.0
        self.blue_single_vout_v = 0.0
        self.red_response_v = 0.0
        self.blue_response_v = 0.0
        self.current_vector = (0.0, 0.0)
        self.red_led_command = False
        self.blue_led_command = False
        self.vector_history: list[tuple[float, float]] = []
        self.training_data: dict[str, list[tuple[float, ...]]] = {
            name: [] for name in REFERENCE_NAMES
        }
        self.saved_sessions: list[dict[str, object]] = []
        self.sidebar_sessions: list[dict[str, object]] = []
        self.active_session_ids: set[str] = set()
        self.training_label: str | None = None
        self.training_run_name = ""
        self.training_vectors: list[tuple[float, ...]] = []
        self.training_target_count = 0
        self.detected = "untrained"
        self.confidence = 0.0
        self.model_distance = 0.0
        self.status_text = "Automatic scan running: off -> red -> blue."
        self.running = True
        self.load_saved_data()

        self.root = tk.Tk()
        self.root.title("LF356 Color Training and Recognition")
        self.root.geometry("1260x720")
        self.root.resizable(False, False)
        self.root.configure(bg=BG_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, minsize=330)
        self.root.grid_rowconfigure(0, weight=1)

        self.main_panel = tk.Frame(self.root, bg=BG_COLOR)
        self.main_panel.grid(row=0, column=0, sticky="nsew")
        self.sidebar_panel = tk.Frame(self.root, bg=SIDEBAR_BG)
        self.sidebar_panel.grid(row=0, column=1, sticky="nsew")

        self.dataset_name_var = tk.StringVar(value="")
        self.training_count_var = tk.StringVar(value=str(TRAINING_SAMPLES))
        self.rename_var = tk.StringVar(value="")

        self.title_label = self._label(20, bold=True)
        self.mode_label = self._label(13, bold=True, fg=MUTED_COLOR)
        self.detect_label = self._label(20, bold=True)
        self.model_label = self._label(12, fg=MUTED_COLOR)
        self.active_data_label = self._label(11, fg=MUTED_COLOR)
        self.confidence_label = self._label(13)
        self.progress_label = self._label(12, fg=MUTED_COLOR)
        self.progress_canvas = tk.Canvas(
            self.main_panel,
            width=860,
            height=18,
            bg=PROGRESS_BG,
            highlightthickness=0,
        )
        self.raw_label = self._label(12)
        self.response_label = self._label(12)
        self.vector_label = self._label(12)
        self.ambient_label = self._label(11, fg=MUTED_COLOR)
        self.reference_label = self._label(11)
        self.help_label = self._label(11)

        for widget in (
            self.title_label,
            self.mode_label,
            self.detect_label,
            self.model_label,
            self.active_data_label,
            self.confidence_label,
            self.progress_label,
            self.raw_label,
            self.response_label,
            self.vector_label,
            self.ambient_label,
            self.reference_label,
            self.help_label,
        ):
            widget.pack(anchor="w", padx=30, pady=3)
        self.progress_canvas.pack(anchor="w", padx=30, pady=(0, 8))

        control_row = tk.Frame(self.main_panel, bg=BG_COLOR)
        control_row.pack(anchor="w", padx=30, pady=(6, 2))
        self._field_label(control_row, "Data name:").pack(side="left", padx=(0, 6))
        self._entry(control_row, self.dataset_name_var, width=24).pack(side="left", padx=(0, 14))
        self._field_label(control_row, "Samples:").pack(side="left", padx=(0, 6))
        self._entry(control_row, self.training_count_var, width=10).pack(side="left", padx=(0, 10))
        self._field_label(
            control_row,
            f"range {MIN_TRAINING_SAMPLES}-{MAX_TRAINING_SAMPLES}",
        ).pack(side="left")

        button_row = tk.Frame(self.main_panel, bg=BG_COLOR)
        button_row.pack(anchor="w", padx=28, pady=14)
        self._button(button_row, "Training Mode", lambda: self.set_mode("training")).pack(side="left", padx=4)
        self._button(button_row, "Recognition Mode", lambda: self.set_mode("recognition")).pack(side="left", padx=4)
        self._button(button_row, "Train Idle", lambda: self.start_training("idle")).pack(side="left", padx=4)
        self._button(button_row, "Train Red", lambda: self.start_training("red")).pack(side="left", padx=4)
        self._button(button_row, "Train Blue", lambda: self.start_training("blue")).pack(side="left", padx=4)
        self._button(button_row, "Clear Live Model", self.clear_training).pack(side="left", padx=4)

        self.build_sidebar()
        self.refresh_sidebar()

        self.root.bind("<KeyPress>", self.handle_shortcut)
        self.root.lift()
        self.root.focus_force()
        self.scan_once()

    def _label(
        self,
        size: int,
        bold: bool = False,
        fg: str = TEXT_COLOR,
        parent: tk.Misc | None = None,
        wraplength: int = 900,
    ) -> tk.Label:
        weight = "bold" if bold else "normal"
        return tk.Label(
            parent or self.main_panel,
            bg=BG_COLOR,
            fg=fg,
            font=("Consolas", size, weight),
            justify="left",
            wraplength=wraplength,
        )

    def _field_label(self, parent: tk.Frame, text: str) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=("Consolas", 10),
        )

    def _entry(self, parent: tk.Frame, variable: tk.StringVar, width: int) -> tk.Entry:
        return tk.Entry(
            parent,
            textvariable=variable,
            width=width,
            bg="#0b1220",
            fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR,
            relief="flat",
            font=("Consolas", 10),
        )

    def handle_shortcut(self, event: tk.Event) -> None:
        if isinstance(event.widget, tk.Entry):
            return

        key = event.keysym.lower()
        if key == "t":
            self.set_mode("training")
        elif key == "m":
            self.set_mode("recognition")
        elif key == "i":
            self.start_training("idle")
        elif key == "r":
            self.start_training("red")
        elif key == "b":
            self.start_training("blue")
        elif key == "c":
            self.clear_training()

    def _button(self, parent: tk.Frame, text: str, command: object) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=BUTTON_BG,
            fg=TEXT_COLOR,
            activebackground=BUTTON_ACTIVE_BG,
            activeforeground=TEXT_COLOR,
            relief="flat",
            padx=10,
            pady=5,
            font=("Consolas", 10, "bold"),
        )

    def _sidebar_text(self, text: str, size: int, bold: bool = False) -> tk.Label:
        weight = "bold" if bold else "normal"
        return tk.Label(
            self.sidebar_panel,
            text=text,
            bg=SIDEBAR_BG,
            fg=TEXT_COLOR if bold else MUTED_COLOR,
            font=("Consolas", size, weight),
            justify="left",
            wraplength=290,
        )

    def build_sidebar(self) -> None:
        self._sidebar_text("Saved Training Data", 14, bold=True).pack(
            anchor="w", padx=18, pady=(18, 8)
        )
        self.sidebar_summary_label = self._sidebar_text("", 10)
        self.sidebar_summary_label.pack(anchor="w", padx=18, pady=(0, 8))
        self.sidebar_list = tk.Listbox(
            self.sidebar_panel,
            bg="#0b1220",
            fg=TEXT_COLOR,
            selectbackground="#2563eb",
            selectforeground=TEXT_COLOR,
            relief="flat",
            width=38,
            height=14,
            font=("Consolas", 9),
            selectmode=tk.EXTENDED,
            exportselection=False,
        )
        self.sidebar_list.pack(anchor="w", padx=18, pady=(0, 10), fill="x")
        self.sidebar_list.bind("<<ListboxSelect>>", self.show_selected_session)

        rename_row = tk.Frame(self.sidebar_panel, bg=SIDEBAR_BG)
        rename_row.pack(anchor="w", padx=18, pady=(0, 8))
        tk.Label(
            rename_row,
            text="Rename:",
            bg=SIDEBAR_BG,
            fg=MUTED_COLOR,
            font=("Consolas", 9),
        ).pack(side="left", padx=(0, 6))
        tk.Entry(
            rename_row,
            textvariable=self.rename_var,
            width=20,
            bg="#0b1220",
            fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR,
            relief="flat",
            font=("Consolas", 9),
        ).pack(side="left")

        sidebar_button_row = tk.Frame(self.sidebar_panel, bg=SIDEBAR_BG)
        sidebar_button_row.pack(anchor="w", padx=14, pady=(0, 10))
        self._button(sidebar_button_row, "Use Selected", self.use_selected_sessions).pack(
            side="left", padx=4
        )
        self._button(sidebar_button_row, "Use All", self.use_all_sessions).pack(
            side="left", padx=4
        )

        sidebar_button_row_2 = tk.Frame(self.sidebar_panel, bg=SIDEBAR_BG)
        sidebar_button_row_2.pack(anchor="w", padx=14, pady=(0, 10))
        self._button(sidebar_button_row_2, "Rename", self.rename_selected_session).pack(
            side="left", padx=4
        )
        self._button(sidebar_button_row_2, "Delete", self.delete_selected_sessions).pack(
            side="left", padx=4
        )
        self._button(sidebar_button_row, "Reload", self.load_saved_data_from_button).pack(
            side="left", padx=4
        )
        self._button(sidebar_button_row_2, "Open Folder", self.open_data_folder).pack(
            side="left", padx=4
        )

        self.session_detail_label = self._sidebar_text(
            "Select a saved run to see details.", 9
        )
        self.session_detail_label.pack(anchor="w", padx=18, pady=(4, 0))

    def refresh_sidebar(self) -> None:
        if not hasattr(self, "sidebar_list"):
            return

        self.sidebar_sessions = list(reversed(self.saved_sessions))
        self.sidebar_list.delete(0, tk.END)
        for session in self.sidebar_sessions:
            name = str(session.get("name", "unnamed"))
            label = str(session.get("label", "?"))
            count = int(session.get("count", 0))
            marker = "*" if str(session.get("id", "")) in self.active_session_ids else " "
            self.sidebar_list.insert(tk.END, f"{marker} {name} | {label} | {count}")
        self.sidebar_summary_label.config(
            text=(
                f"{len(self.saved_sessions)} saved runs; "
                f"{len(self.active_session_ids)} active for prediction."
            )
        )

    def show_selected_session(self, _event: object | None = None) -> None:
        selection = self.sidebar_list.curselection()
        if not selection:
            return

        session = self.sidebar_sessions[selection[0]]
        center = session.get("center", [0.0, 0.0])
        self.rename_var.set(str(session.get("name", "unnamed")))
        active_text = (
            "yes" if str(session.get("id", "")) in self.active_session_ids else "no"
        )
        self.session_detail_label.config(
            text=(
                f"Name: {session.get('name', 'unnamed')}\n"
                f"Label: {session.get('label', '?')}\n"
                f"Samples: {session.get('count', 0)}\n"
                f"Used for prediction: {active_text}\n"
                f"Center: [{center[0]:.3f}, {center[1]:.3f}]\n"
                f"Saved: {session.get('created_at', '?')}"
            )
        )

    def load_saved_data_from_button(self) -> None:
        self.load_saved_data()
        self.refresh_sidebar()
        self.status_text = (
            f"Reloaded saved data. Model now has {self.dataset_counts_text()} samples."
        )
        self.update_display()

    def make_session_id(
        self,
        name: str,
        label: str,
        created_at: str,
        index: int,
    ) -> str:
        return f"{created_at}|{label}|{name}|{index}"

    def load_saved_data(self) -> None:
        self.saved_sessions = []
        self.active_session_ids.clear()
        DATA_DIR.mkdir(exist_ok=True)
        if not DATA_FILE.exists():
            self.training_data = {name: [] for name in REFERENCE_NAMES}
            return

        try:
            with DATA_FILE.open("r", encoding="utf-8") as file:
                store = json.load(file)
        except (OSError, json.JSONDecodeError):
            self.training_data = {name: [] for name in REFERENCE_NAMES}
            return

        for index, session in enumerate(store.get("sessions", [])):
            label = str(session.get("label", ""))
            if label not in REFERENCE_NAMES:
                continue

            samples = self.parse_samples(session.get("samples", []))
            if not samples:
                continue

            name = str(session.get("name", "unnamed"))
            created_at = str(session.get("created_at", "?"))
            session_id = str(
                session.get("id") or self.make_session_id(name, label, created_at, index)
            )
            center = average_vectors(samples)
            self.saved_sessions.append(
                {
                    "id": session_id,
                    "name": name,
                    "label": label,
                    "created_at": created_at,
                    "count": len(samples),
                    "center": [center[0], center[1]],
                    "samples": samples,
                }
            )
        self.active_session_ids = {
            str(session["id"]) for session in self.saved_sessions
        }
        self.build_model_from_active_sessions()

    def build_model_from_active_sessions(self) -> None:
        self.training_data = {name: [] for name in REFERENCE_NAMES}
        for session in self.saved_sessions:
            session_id = str(session.get("id", ""))
            if session_id not in self.active_session_ids:
                continue

            label = str(session.get("label", ""))
            if label not in self.training_data:
                continue

            samples = session.get("samples", [])
            if isinstance(samples, list):
                self.training_data[label].extend(samples)

    def parse_samples(self, raw_samples: object) -> list[tuple[float, ...]]:
        samples: list[tuple[float, ...]] = []
        if not isinstance(raw_samples, list):
            return samples

        for raw_sample in raw_samples:
            if not isinstance(raw_sample, (list, tuple)) or len(raw_sample) < 2:
                continue
            samples.append((float(raw_sample[0]), float(raw_sample[1])))
        return samples

    def save_training_session(
        self,
        label: str,
        samples: list[tuple[float, ...]],
        name: str,
    ) -> None:
        DATA_DIR.mkdir(exist_ok=True)
        store = {"version": 1, "sessions": []}
        if DATA_FILE.exists():
            try:
                with DATA_FILE.open("r", encoding="utf-8") as file:
                    loaded_store = json.load(file)
                if isinstance(loaded_store, dict):
                    store = loaded_store
            except (OSError, json.JSONDecodeError):
                store = {"version": 1, "sessions": []}

        center = average_vectors(samples)
        created_at = datetime.now().isoformat(timespec="seconds")
        session_id = self.make_session_id(
            name,
            label,
            created_at,
            len(store.get("sessions", [])),
        )
        session = {
            "id": session_id,
            "name": name,
            "label": label,
            "created_at": created_at,
            "count": len(samples),
            "center": [center[0], center[1]],
            "samples": [[sample[0], sample[1]] for sample in samples],
        }
        if not isinstance(store.get("sessions"), list):
            store["sessions"] = []
        store["sessions"].append(session)
        with DATA_FILE.open("w", encoding="utf-8") as file:
            json.dump(store, file, separators=(",", ":"))

        self.saved_sessions.append(
            {
                "id": session_id,
                "name": name,
                "label": label,
                "created_at": created_at,
                "count": len(samples),
                "center": [center[0], center[1]],
                "samples": samples,
            }
        )
        self.active_session_ids.add(session_id)
        self.refresh_sidebar()

    def write_saved_sessions_to_disk(self) -> None:
        DATA_DIR.mkdir(exist_ok=True)
        sessions = []
        for session in self.saved_sessions:
            samples = session.get("samples", [])
            if not isinstance(samples, list):
                samples = []

            sessions.append(
                {
                    "id": session.get("id", ""),
                    "name": session.get("name", "unnamed"),
                    "label": session.get("label", ""),
                    "created_at": session.get("created_at", "?"),
                    "count": len(samples),
                    "center": session.get("center", [0.0, 0.0]),
                    "samples": [
                        [sample[0], sample[1]]
                        for sample in samples
                        if isinstance(sample, tuple) and len(sample) >= 2
                    ],
                }
            )

        with DATA_FILE.open("w", encoding="utf-8") as file:
            json.dump({"version": 1, "sessions": sessions}, file, separators=(",", ":"))

    def use_selected_sessions(self) -> None:
        selection = self.sidebar_list.curselection()
        if not selection:
            self.status_text = "Select one or more saved runs first."
            self.update_display()
            return

        self.active_session_ids = {
            str(self.sidebar_sessions[index].get("id", "")) for index in selection
        }
        self.build_model_from_active_sessions()
        self.refresh_sidebar()
        self.status_text = (
            f"Prediction now uses {len(self.active_session_ids)} selected saved runs: "
            f"{self.dataset_counts_text()}."
        )
        self.detected, self.confidence = self.classify_current()
        self.update_display()

    def use_all_sessions(self) -> None:
        self.active_session_ids = {
            str(session.get("id", "")) for session in self.saved_sessions
        }
        self.build_model_from_active_sessions()
        self.refresh_sidebar()
        self.status_text = (
            f"Prediction now uses all saved training data: {self.dataset_counts_text()}."
        )
        self.detected, self.confidence = self.classify_current()
        self.update_display()

    def has_active_training_data(self) -> bool:
        return any(self.training_data[label] for label in REFERENCE_NAMES)

    def activate_all_saved_data_if_needed(self) -> bool:
        if self.has_active_training_data():
            return False
        if not self.saved_sessions:
            self.load_saved_data()
        if not self.saved_sessions:
            return False

        self.active_session_ids = {
            str(session.get("id", "")) for session in self.saved_sessions
        }
        self.build_model_from_active_sessions()
        self.refresh_sidebar()
        return True

    def active_data_names_text(self) -> str:
        active_sessions = [
            session
            for session in self.saved_sessions
            if str(session.get("id", "")) in self.active_session_ids
        ]
        if not active_sessions:
            return "none"

        names = [
            f"{session.get('name', 'unnamed')}({session.get('label', '?')})"
            for session in active_sessions[:4]
        ]
        if len(active_sessions) > 4:
            names.append(f"+{len(active_sessions) - 4} more")
        return ", ".join(names)

    def rename_selected_session(self) -> None:
        selection = self.sidebar_list.curselection()
        if not selection:
            self.status_text = "Select one saved run before renaming."
            self.update_display()
            return

        new_name = self.rename_var.get().strip()
        if not new_name:
            self.status_text = "Rename field cannot be empty."
            self.update_display()
            return

        session = self.sidebar_sessions[selection[0]]
        session["name"] = new_name
        self.write_saved_sessions_to_disk()
        self.refresh_sidebar()
        self.status_text = f"Renamed saved run to '{new_name}'."
        self.update_display()

    def delete_selected_sessions(self) -> None:
        selection = self.sidebar_list.curselection()
        if not selection:
            self.status_text = "Select one or more saved runs before deleting."
            self.update_display()
            return

        deleted_ids = {
            str(self.sidebar_sessions[index].get("id", "")) for index in selection
        }
        self.saved_sessions = [
            session
            for session in self.saved_sessions
            if str(session.get("id", "")) not in deleted_ids
        ]
        self.active_session_ids -= deleted_ids
        self.build_model_from_active_sessions()
        self.write_saved_sessions_to_disk()
        self.refresh_sidebar()
        self.session_detail_label.config(text="Deleted selected saved run(s).")
        self.rename_var.set("")
        self.status_text = (
            f"Deleted {len(deleted_ids)} saved run(s). "
            "Prediction model updated automatically."
        )
        self.detected, self.confidence = self.classify_current()
        self.update_display()

    def open_data_folder(self) -> None:
        DATA_DIR.mkdir(exist_ok=True)
        try:
            os.startfile(DATA_DIR)
        except OSError as error:
            self.status_text = f"Could not open data folder: {error}"
            self.update_display()

    def draw_progress(self, fraction: float) -> None:
        fraction = max(0.0, min(1.0, fraction))
        width = int(self.progress_canvas["width"])
        height = int(self.progress_canvas["height"])
        fill_width = int(width * fraction)
        self.progress_canvas.delete("all")
        self.progress_canvas.create_rectangle(0, 0, width, height, fill=PROGRESS_BG, outline="")
        if fill_width > 0:
            self.progress_canvas.create_rectangle(0, 0, fill_width, height, fill=PROGRESS_FILL, outline="")

    def read_lf356_values(self) -> tuple[float, float]:
        waveform = self.controller.record_vout()
        waveform_mean = mean(waveform)
        waveform_median = float(median(waveform))
        return waveform_mean, waveform_median

    def set_led_command_display(self, red_on: bool, blue_on: bool) -> None:
        self.red_led_command = red_on
        self.blue_led_command = blue_on

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        if mode == "training":
            self.status_text = "Training mode: place a target and click Train Idle/Red/Blue."
        else:
            activated = self.activate_all_saved_data_if_needed()
            if activated:
                self.status_text = (
                    "Recognition mode: automatically using saved training data."
                )
            else:
                self.status_text = (
                    "Recognition mode: model classifies from the live scan vector."
                )
        self.update_display()

    def scan_once(self) -> None:
        if not self.running:
            return

        self.measure_vector(update_steps=True)
        self.vector_history.append(self.current_vector)
        self.vector_history = self.vector_history[-SMOOTHING_WINDOW:]
        self.current_vector = average_vectors(self.vector_history)

        if self.training_label is not None:
            self.collect_training_sample()
        elif self.mode == "recognition":
            self.detected, self.confidence = self.classify_current()

        self.update_display()
        self.root.after(SCAN_INTERVAL_MS, self.scan_once)

    def measure_vector(self, update_steps: bool) -> tuple[float, float]:
        self.scan_step = "off"
        self.controller.all_leds_off()
        self.set_led_command_display(red_on=False, blue_on=False)
        time.sleep(LED_SETTLE_S)
        self.baseline_single_v, self.baseline_v = self.read_lf356_values()
        if update_steps:
            self.update_display()

        self.scan_step = "red"
        self.controller.set_red()
        self.set_led_command_display(red_on=True, blue_on=False)
        if update_steps:
            self.update_display()
        time.sleep(LED_SETTLE_S)
        self.red_single_vout_v, self.red_vout_v = self.read_lf356_values()
        if update_steps:
            self.update_display()

        self.scan_step = "blue"
        self.controller.set_blue()
        self.set_led_command_display(red_on=False, blue_on=True)
        if update_steps:
            self.update_display()
        time.sleep(LED_SETTLE_S)
        self.blue_single_vout_v, self.blue_vout_v = self.read_lf356_values()

        self.controller.all_leds_off()
        self.set_led_command_display(red_on=False, blue_on=False)
        self.scan_step = "between scans"
        self.red_response_v = abs(self.red_vout_v - self.baseline_v)
        self.blue_response_v = abs(self.blue_vout_v - self.baseline_v)
        self.current_vector = normalize(self.red_response_v, self.blue_response_v)
        return self.current_vector

    def read_training_target_count(self) -> int | None:
        raw_count = self.training_count_var.get().strip()
        try:
            count = int(raw_count)
        except ValueError:
            self.status_text = "Samples must be an integer from 20 to 100000."
            self.update_display()
            return None

        if not MIN_TRAINING_SAMPLES <= count <= MAX_TRAINING_SAMPLES:
            self.status_text = "Samples must be between 20 and 100000."
            self.update_display()
            return None
        return count

    def training_session_name(self, label: str) -> str:
        custom_name = self.dataset_name_var.get().strip()
        if custom_name:
            return custom_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{label}_{timestamp}"

    def start_training(self, label: str) -> None:
        if label not in self.training_data:
            return
        if self.training_label is not None:
            self.status_text = (
                f"Already training {self.training_label}; wait until it finishes."
            )
            self.update_display()
            return

        target_count = self.read_training_target_count()
        if target_count is None:
            return

        existing_count = len(self.training_data[label])
        self.mode = "training"
        self.training_label = label
        self.training_run_name = self.training_session_name(label)
        self.training_vectors = []
        self.training_target_count = target_count
        self.status_text = (
            f"Started training {label} as '{self.training_run_name}': "
            f"collecting {target_count} samples. Existing model samples: {existing_count}."
        )
        self.update_display()

    def collect_training_sample(self) -> None:
        assert self.training_label is not None

        self.training_vectors.append(self.current_vector)
        collected_count = len(self.training_vectors)
        self.status_text = (
            f"Training {self.training_label}: sample "
            f"{collected_count}/{self.training_target_count}"
        )

        if collected_count < self.training_target_count:
            return

        label = self.training_label
        run_name = self.training_run_name
        saved_vectors = list(self.training_vectors)
        self.training_data[label].extend(saved_vectors)
        self.current_vector = average_vectors(saved_vectors)
        self.vector_history.clear()
        self.training_label = None
        self.training_run_name = ""
        self.training_target_count = 0
        new_count = len(saved_vectors)
        self.training_vectors = []
        self.save_training_session(label, saved_vectors, run_name)
        self.status_text = (
            f"Finished training {label}. Auto-saved '{run_name}' with {new_count} "
            f"samples. Total {label} model samples: {len(self.training_data[label])}."
        )
        self.detected, self.confidence = self.classify_current()

    def clear_training(self) -> None:
        self.training_data = {name: [] for name in REFERENCE_NAMES}
        self.active_session_ids.clear()
        self.vector_history.clear()
        self.training_label = None
        self.training_run_name = ""
        self.training_vectors = []
        self.training_target_count = 0
        self.detected = "untrained"
        self.confidence = 0.0
        self.model_distance = 0.0
        self.status_text = "Live model cleared. Saved data on disk was not deleted."
        self.refresh_sidebar()
        self.update_display()

    def classify_current(self) -> tuple[str, float]:
        self.activate_all_saved_data_if_needed()
        if self.red_response_v + self.blue_response_v < MIN_SIGNAL_V:
            return "idle", 1.0 if self.training_data["idle"] else 0.0

        trained_labels = [
            label for label, samples in self.training_data.items() if samples
        ]
        if not trained_labels:
            return "untrained", 0.0

        distances = {}
        for label in trained_labels:
            neighbors = heapq.nsmallest(
                min(K_NEIGHBORS, len(self.training_data[label])),
                (
                    distance(self.current_vector, sample)
                    for sample in self.training_data[label]
                ),
            )
            distances[label] = mean(neighbors)

        best_label = min(distances, key=distances.get)
        best_distance = distances[best_label]
        self.model_distance = best_distance
        if best_distance > MAX_MODEL_DISTANCE:
            confidence = max(0.0, 1.0 - best_distance / math.sqrt(2.0))
            return "uncertain", confidence
        confidence = max(0.0, min(1.0, 1.0 - best_distance / math.sqrt(2.0)))
        return best_label, confidence

    def update_display(self) -> None:
        progress_fraction = 0.0
        dataset_counts = self.dataset_counts_text()
        if self.training_label is not None and self.training_target_count > 0:
            progress_fraction = len(self.training_vectors) / self.training_target_count
            progress_text = (
                f"Training '{self.training_run_name}' ({self.training_label}): "
                f"{progress_fraction * 100:.1f}% complete "
                f"({len(self.training_vectors)} samples collected this run)"
            )
        elif self.mode == "recognition":
            progress_text = "Recognition model running. Live kNN prediction is active."
        else:
            progress_text = "Training mode ready. Add samples for idle, red, and blue."

        self.title_label.config(text="Reflective Color Classifier")
        self.mode_label.config(
            text=(
                f"Mode: {self.mode.upper()}    "
                f"Scan: OFF -> RED -> BLUE    "
                f"Current step: {self.scan_step.upper()}"
            )
        )
        self.detect_label.config(text=f"Prediction: {self.detected.upper()}")
        self.model_label.config(
            text=(
                f"Color model: compares the current [R,B] signal with saved samples "
                f"and uses the closest {K_NEIGHBORS} saved samples.    "
                f"Dataset: {dataset_counts}"
            )
        )
        self.active_data_label.config(
            text=(
                f"Active prediction data ({len(self.active_session_ids)} runs): "
                f"{self.active_data_names_text()}"
            )
        )
        self.confidence_label.config(
            text=(
                f"Prediction confidence: {self.confidence * 100:.1f}%    "
                f"model distance: {self.model_distance:.3f}"
            )
        )
        self.progress_label.config(text=progress_text)
        self.draw_progress(progress_fraction)
        self.raw_label.config(
            text=(
                f"Stable LF356 VOUT: off={self.baseline_v:+.5f} V    "
                f"red={self.red_vout_v:+.5f} V    "
                f"blue={self.blue_vout_v:+.5f} V    "
                f"single-check off={self.baseline_single_v:+.5f} V"
            )
        )
        self.response_label.config(
            text=(
                "Color signal after OFF subtraction: "
                "R=|red-off|, B=|blue-off|    "
                f"R={self.red_response_v * 1000:.2f} mV    "
                f"B={self.blue_response_v * 1000:.2f} mV    "
                f"min={MIN_SIGNAL_V * 1000:.2f} mV"
            )
        )
        self.vector_label.config(
            text=(
                f"Current vector: [R={self.current_vector[0]:.3f}, B={self.current_vector[1]:.3f}]    "
                f"LED command: DIO0/red={'HIGH' if self.red_led_command else 'LOW '} "
                f"DIO1/blue={'HIGH' if self.blue_led_command else 'LOW '}"
            )
        )
        self.ambient_label.config(
            text=(
                "Ambient compensation: each scan subtracts the OFF reading. "
                "Each OFF/RED/BLUE value is measured from one waveform to avoid long LED-on drift. "
                "For day/night robustness, train idle, red, and blue once in each lighting condition."
            )
        )
        self.reference_label.config(text=self.reference_text())
        self.help_label.config(
            text=(
                f"Training samples are customizable ({MIN_TRAINING_SAMPLES}-{MAX_TRAINING_SAMPLES}); "
                f"recognition finds the closest {K_NEIGHBORS} saved samples and smooths last {SMOOTHING_WINDOW} vectors.  "
                f"Status: {self.status_text}"
            )
        )

        if self.detected == "red":
            self.detect_label.config(fg="#ff5050")
        elif self.detected == "blue":
            self.detect_label.config(fg="#5096ff")
        elif self.detected == "idle":
            self.detect_label.config(fg="#b4becd")
        elif self.detected == "uncertain":
            self.detect_label.config(fg="#ffd166")
        else:
            self.detect_label.config(fg="#ffd166")

        self.root.update_idletasks()

    def reference_text(self) -> str:
        pieces = []
        for label in REFERENCE_NAMES:
            samples = self.training_data[label]
            if not samples:
                pieces.append(f"{label}=0 samples")
            else:
                center = average_vectors(samples)
                pieces.append(
                    f"{label}={len(samples)} samples center=[{center[0]:.3f}, {center[1]:.3f}]"
                )
        return "Dataset: " + "    ".join(pieces)

    def dataset_counts_text(self) -> str:
        return ", ".join(
            f"{label} {len(self.training_data[label])}" for label in REFERENCE_NAMES
        )

    def close(self) -> None:
        self.running = False
        self.controller.all_leds_off()
        self.controller.close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ColorRecognitionApp().run()


if __name__ == "__main__":
    main()
