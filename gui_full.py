import contextlib
import io
import json
import os
import csv
import queue
import re
import traceback
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import cv2
import numpy as np
from PIL import Image, ImageTk
from scipy.signal import wiener
from skimage.metrics import (
    peak_signal_noise_ratio as psnr,
    structural_similarity as ssim,
    mean_squared_error as mse
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_EXTENSIONS = (
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff"
)

ORIGINAL = "Original (blurred)"

METHODS = [
    "Histogram Equalization",
    "CLAHE",
    "Gamma Correction",
    "Unsharp Masking",
    "Wiener Filtering"
]


# ============================================================
# IMAGE ENHANCEMENT METHODS
# ============================================================

def hist_eq(gray):
    return cv2.equalizeHist(gray)


def clahe(gray):
    clahe_filter = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe_filter.apply(gray)


def gamma_correction(gray, gamma=0.8):

    lut = np.array(
        [
            ((i / 255.0) ** gamma) * 255
            for i in range(256)
        ],
        dtype=np.uint8
    )

    return cv2.LUT(gray, lut)


def unsharp_masking(gray):

    gaussian = cv2.GaussianBlur(
        gray,
        (0, 0),
        2.0
    )

    result = cv2.addWeighted(
        gray,
        1.5,
        gaussian,
        -0.5,
        0
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


def wiener_filtering(gray, window_size=5):

    result = wiener(
        gray.astype(np.float32),
        mysize=(window_size, window_size)
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


def apply_method(method, gray):

    functions = {
        "Histogram Equalization": hist_eq,
        "CLAHE": clahe,
        "Gamma Correction": gamma_correction,
        "Unsharp Masking": unsharp_masking,
        "Wiener Filtering": wiener_filtering
    }

    return functions[method](gray)


# ============================================================
# IMAGE HELPERS
# ============================================================

def read_gray(path):

    data = np.fromfile(
        path,
        dtype=np.uint8
    )

    if data.size == 0:
        return None

    return cv2.imdecode(
        data,
        cv2.IMREAD_GRAYSCALE
    )


def write_image(path, image):

    extension = os.path.splitext(path)[1] or ".png"

    success, encoded = cv2.imencode(
        extension,
        image
    )

    if success:
        encoded.tofile(path)

    return success


def list_images(folder):

    files = []

    for root, _, filenames in os.walk(folder):

        for filename in filenames:

            if filename.lower().endswith(IMAGE_EXTENSIONS):

                full_path = os.path.join(
                    root,
                    filename
                )

                relative_path = os.path.relpath(
                    full_path,
                    folder
                )

                files.append(relative_path)

    return sorted(files)


# ============================================================
# DATASET PAIRING
# ============================================================

def find_pairs(dataset_root):

    roots = sorted(
        p.parent for p in Path(dataset_root).rglob("blur")
        if p.is_dir() and (p.parent / "sharp").is_dir()
    )

    if roots:
        # Same choice as the notebook: the test split if there is one.
        root = next((r for r in roots if r.name.lower() == "test"), roots[0])
        sharp_dir = str(root / "sharp")
        blur_dir = str(root / "blur")
    else:
        sharp_dir = os.path.join(dataset_root, "sharp")
        blur_dir = os.path.join(sharp_dir, "blur")

    if not os.path.isdir(blur_dir):
        raise ValueError("No blur and sharp folders were found.")

    sharp_files = [
        f for f in list_images(sharp_dir)
        if not f.lower().startswith(
            "blur" + os.sep
        )
    ]

    blur_files = list_images(blur_dir)

    sharp_map = {
        os.path.normpath(f).replace("\\", "/").lower(): f
        for f in sharp_files
    }

    pairs = []
    unmatched = []

    for blur_file in blur_files:

        key = os.path.normpath(
            blur_file
        ).replace("\\", "/").lower()

        sharp_file = sharp_map.get(key)

        if sharp_file is None:

            same_name = [
                f for f in sharp_files
                if os.path.basename(f).lower()
                == os.path.basename(blur_file).lower()
            ]

            if len(same_name) == 1:
                sharp_file = same_name[0]

        if sharp_file is None:

            unmatched.append(blur_file)
            continue

        pairs.append((
            os.path.basename(blur_file),
            os.path.join(blur_dir, blur_file),
            os.path.join(sharp_dir, sharp_file)
        ))

    if not pairs:

        raise ValueError(
            "No matching image pairs were found.\n"
            "Check the image filenames."
        )

    return pairs, len(unmatched)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(reference, enhanced):

    if enhanced.shape != reference.shape:

        enhanced = cv2.resize(
            enhanced,
            (
                reference.shape[1],
                reference.shape[0]
            ),
            interpolation=cv2.INTER_CUBIC
        )

    p = psnr(
        reference,
        enhanced,
        data_range=255
    )

    win_size = min(
        7,
        min(reference.shape)
    )

    if win_size % 2 == 0:
        win_size -= 1

    win_size = max(3, win_size)

    s = ssim(
        reference,
        enhanced,
        data_range=255,
        win_size=win_size
    )

    e = mse(
        reference,
        enhanced
    )

    return float(p), float(s), float(e)


def evaluate_image(blurred, sharp, methods):

    outputs = {
        ORIGINAL: blurred
    }

    for method in methods:

        outputs[method] = apply_method(
            method,
            blurred
        )

    metrics = {}

    if sharp is not None:

        for name, output in outputs.items():

            metrics[name] = calculate_metrics(
                sharp,
                output
            )

    return outputs, metrics


# ============================================================
# NOTEBOOK TABS
# ============================================================

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "LPBlur_6_Cells_Discussion.ipynb"

TITLES = ["1 Data", "2 Tuning", "3 Evaluation", "4 OCR", "5 CER / CRR", "6 Quality vs OCR"]
TABLES = {0: ["degradation"], 2: ["all_images", "low_light", "cases"],
          3: ["ocr_readings"], 4: ["recognition_summary", "recognition_per_image"]}


def scrolled(parent, widget_class, **options):
    """Return (frame, widget) with both scrollbars."""
    frame = ttk.Frame(parent)
    widget = widget_class(frame, **options)
    y = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
    x = ttk.Scrollbar(frame, orient="horizontal", command=widget.xview)
    widget.configure(yscrollcommand=y.set, xscrollcommand=x.set)
    widget.grid(row=0, column=0, sticky="nsew")
    y.grid(row=0, column=1, sticky="ns")
    x.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, widget


def table_view(parent, data):
    frame, tree = scrolled(parent, ttk.Treeview, show="headings")
    tree["columns"] = list(data.columns)
    for column in data.columns:
        tree.heading(column, text=column)
        tree.column(column, width=130, anchor="center", stretch=False)
    for row in data.itertuples(index=False):
        tree.insert("", "end", values=list(row))
    return frame


def figure_view(parent, image):
    """Figure fitted to the width; click to switch to full size."""
    frame, canvas = scrolled(parent, tk.Canvas, bg="white", highlightthickness=0)
    full = [False]

    def draw(_=None):
        width = canvas.winfo_width()
        if width < 50:
            return
        scale = 1 if full[0] else min(1, width / image.width)
        size = (int(image.width * scale), int(image.height * scale))
        canvas.photo = ImageTk.PhotoImage(image.resize(size, Image.LANCZOS))
        canvas.delete("all")
        canvas.create_image(0, 0, image=canvas.photo, anchor="nw")
        canvas.configure(scrollregion=(0, 0, *size))

    def toggle(_):
        full[0] = not full[0]
        draw()

    canvas.bind("<Configure>", draw)
    canvas.bind("<Button-1>", toggle)
    canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-e.delta // 120, "units"))
    return frame


class QueueWriter(io.TextIOBase):
    def __init__(self, messages, cell):
        self.messages, self.cell = messages, cell

    def write(self, text):
        self.messages.put(("log", self.cell, text))
        return len(text)


class NotebookTabs:
    """Everything in the notebook: runs its cells and shows their results."""

    def build_notebook_tab(self, parent):
        page = ttk.Frame(parent, padding=6)
        parent.add(page, text=" Notebook ")
        os.chdir(HERE)
        if not NOTEBOOK.exists():
            ttk.Label(page, text=f"Put {NOTEBOOK.name} next to this file.").pack(pady=30)
            return
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        self.sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        found = re.search(r'^DATA\s*=\s*r?"([^"]*)"', self.sources[0], re.M)
        self.data = self.dataset_path
        if found and os.path.isdir(found.group(1)):
            self.data.set(found.group(1))
        self.messages = queue.Queue()
        self.namespace, self.done, self.busy, self.used_data = {}, set(), False, None
        self.external = None
        self.buttons = []

        bar = ttk.Frame(page)
        bar.pack(fill="x")
        self.button(bar, "Run all steps", lambda: self.run(len(self.sources) - 1, True))
        ttk.Button(bar, text="Open results folder", command=self.open_results).pack(side="left")

        tabs = ttk.Notebook(page)
        tabs.pack(fill="both", expand=True, pady=(6, 0))
        self.pages, self.logs = [], []
        for i in range(len(self.sources)):
            step = ttk.Frame(tabs, padding=6)
            tabs.add(step, text=TITLES[i] if i < len(TITLES) else f"Cell {i + 1}")
            self.button(step, "Run this step", lambda i=i: self.run(i), side="top", anchor="w")
            inner = ttk.Notebook(step)
            inner.pack(fill="both", expand=True, pady=(6, 0))
            frame, log = scrolled(inner, tk.Text, wrap="none", font=("Consolas", 10))
            inner.add(frame, text="Output")
            self.pages.append(inner)
            self.logs.append(log)
        self.build_viewer(tabs)
        self.build_labels(tabs)
        self.after(100, self.poll)

    def button(self, parent, text, command, **pack):
        b = ttk.Button(parent, text=text, command=command)
        b.pack(**(pack or {"side": "left", "padx": 6}))
        self.buttons.append(b)

    def browse(self):
        folder = filedialog.askdirectory()
        if folder:
            self.data.set(folder)

    def open_results(self):
        folder = HERE / "results"
        folder.mkdir(exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(folder)
        else:
            messagebox.showinfo("Results", str(folder))

    # ---------- running cells ----------
    def run(self, target, everything=False):
        if self.busy:
            return
        data = self.data.get().strip()
        if not os.path.isdir(data):
            messagebox.showerror("Dataset", "Choose a valid dataset folder.")
            return
        if data != self.used_data or everything:
            self.namespace, self.done, self.used_data = {}, set(), data
        todo = [i for i in range(target) if i not in self.done] + [target]
        self.done = {i for i in self.done if i < todo[0]}
        self.busy = True
        for b in self.buttons:
            b.state(["disabled"])
        for i in todo:
            self.logs[i].delete("1.0", "end")
        threading.Thread(target=self.worker, args=(todo, data), daemon=True).start()

    def worker(self, todo, data):
        figures = []

        def capture(*_, **__):
            for number in plt.get_fignums():
                buffer = io.BytesIO()
                plt.figure(number).savefig(buffer, format="png", dpi=100)
                figures.append(Image.open(buffer).convert("RGB"))
            plt.close("all")

        plt.show = capture
        for i in todo:
            self.messages.put(("status", i, f"Running step {i + 1}..."))
            figures.clear()
            code = re.sub(r"^DATA\s*=.*$", lambda _: f"DATA = {data!r}",
                          self.sources[i], flags=re.M)
            writer = QueueWriter(self.messages, i)
            try:
                with contextlib.redirect_stdout(writer):
                    exec(compile(code, f"cell {i + 1}", "exec"), self.namespace)
                    capture()
            except Exception:
                self.messages.put(("log", i, traceback.format_exc()))
                self.messages.put(("end", i, f"Step {i + 1} failed. See its Output tab."))
                return
            self.messages.put(("cell", i, list(figures)))
        self.messages.put(("end", todo[-1], "Finished."))

    def poll(self):
        while not self.messages.empty():
            kind, i, value = self.messages.get()
            if kind == "log":
                self.logs[i].insert("end", value)
                self.logs[i].see("end")
            elif kind == "status":
                self.status.set(value)
            elif kind == "cell":
                self.done.add(i)
                self.show_results(i, value)
            else:
                self.busy = False
                self.status.set(value)
                for b in self.buttons:
                    b.state(["!disabled"])
                self.load_labels()
                self.show_image()
        self.after(100, self.poll)

    def show_results(self, i, figures):
        inner = self.pages[i]
        for tab in inner.tabs()[1:]:
            inner.nametowidget(tab).destroy()
        for name in TABLES.get(i, []):
            path = HERE / "results" / f"{name}.csv"
            if path.exists():
                data = pd.read_csv(path, dtype=str).fillna("")
                inner.add(table_view(inner, data), text=name.replace("_", " "))
        if i == 2:
            inner.add(table_view(inner, self.namespace["df"].round(4)), text="every image")
        for n, image in enumerate(figures, 1):
            inner.add(figure_view(inner, image), text=f"Figure {n}")

    # ---------- single image viewer ----------
    def build_viewer(self, tabs):
        page = ttk.Frame(tabs, padding=6)
        tabs.add(page, text="Image viewer")
        bar = ttk.Frame(page)
        bar.pack(fill="x")
        self.index = tk.IntVar(value=0)
        ttk.Label(bar, text="Test image number").pack(side="left")
        spin = ttk.Spinbox(bar, from_=0, to=9999, width=7, textvariable=self.index,
                           command=self.pick_test)
        spin.pack(side="left", padx=6)
        spin.bind("<Return>", lambda _: self.pick_test())
        self.button(bar, "Open another image", self.open_image)
        self.grid_frame = ttk.Frame(page)
        self.grid_frame.pack(fill="both", expand=True, pady=8)
        ttk.Label(self.grid_frame, text="Run step 2 first.").grid()

    def pick_test(self):
        self.external = None
        self.show_image()

    def open_image(self):
        if "methods" not in self.namespace:
            messagebox.showinfo("Viewer", "Run step 2 first.")
            return
        blurred = filedialog.askopenfilename(title="Blurred image")
        if not blurred:
            return
        sharp = filedialog.askopenfilename(title="Sharp reference (Cancel if none)")
        gray = self.namespace["gray"]
        try:
            self.external = (gray(blurred), gray(sharp) if sharp else None)
        except Exception as error:
            messagebox.showerror("Viewer", str(error))
            return
        self.show_image()

    def show_image(self):
        ns = self.namespace
        if "methods" not in ns:
            return
        try:
            i = self.index.get()
        except tk.TclError:
            return
        i = max(0, min(i, len(ns["test"]) - 1))
        self.index.set(i)
        blurred, sharp = self.external or ns["test"][i]
        items = [(name, fn(blurred)) for name, fn in ns["methods"].items()]
        if sharp is not None:
            items.append(("Sharp", sharp))
        readings = ns.get("readings", [])
        for child in self.grid_frame.winfo_children():
            child.destroy()
        for n, (name, image) in enumerate(items):
            text = name
            if sharp is not None and name != "Sharp" and sharp.shape == image.shape:
                text += (f"\nPSNR {ns['psnr'](sharp, image):.2f}   "
                         f"SSIM {ns['ssim'](sharp, image):.4f}   MSE {ns['mse'](sharp, image):.1f}")
            if not self.external and i < len(readings):
                text += f"\nOCR: {readings[i].get(name, '')}"
            picture = Image.fromarray(np.asarray(image))
            height = max(1, round(300 * picture.height / picture.width))
            photo = ImageTk.PhotoImage(picture.resize((300, height)))
            label = ttk.Label(self.grid_frame, image=photo, text=text,
                              compound="top", justify="center")
            label.photo = photo
            label.grid(row=n // 4, column=n % 4, padx=6, pady=6)

    # ---------- typed plate labels (used by step 5) ----------
    def build_labels(self, tabs):
        page = ttk.Frame(tabs, padding=6)
        tabs.add(page, text="Plate labels")
        ttk.Label(page, text="Type each plate, save, then run step 5 again.").pack(anchor="w")
        ttk.Button(page, text="Save labels", command=self.save_labels).pack(anchor="w", pady=6)
        frame, canvas = scrolled(page, tk.Canvas, highlightthickness=0)
        frame.pack(fill="both", expand=True)
        self.labels_frame = ttk.Frame(canvas)
        canvas.create_window(0, 0, window=self.labels_frame, anchor="nw")
        self.labels_frame.bind(
            "<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        self.entries = {}

    def load_labels(self):
        path = HERE / "results" / "labels.csv"
        if "labels_file" not in self.namespace or not path.exists():
            return
        for child in self.labels_frame.winfo_children():
            child.destroy()
        self.entries = {}
        for row, record in enumerate(pd.read_csv(path, dtype=str).fillna("").itertuples()):
            i = int(record.image)
            picture = Image.fromarray(self.namespace["test"][i][1])
            picture.thumbnail((260, 100))
            photo = ImageTk.PhotoImage(picture)
            label = ttk.Label(self.labels_frame, image=photo, text=f"{i}  ", compound="right")
            label.photo = photo
            label.grid(row=row, column=0, pady=3)
            entry = ttk.Entry(self.labels_frame, width=20, font=("Consolas", 13))
            entry.insert(0, record.text)
            entry.grid(row=row, column=1, padx=10)
            self.entries[i] = entry

    def save_labels(self):
        if not self.entries or self.busy:
            messagebox.showinfo("Labels", "Run step 4 first and wait for it to finish.")
            return
        pd.DataFrame({"image": list(self.entries),
                      "text": [e.get().strip().upper() for e in self.entries.values()]}
                     ).to_csv(HERE / "results" / "labels.csv", index=False)
        self.status.set("Labels saved. Run step 5 again.")


# ============================================================
# GUI
# ============================================================

class LicensePlateGUI(NotebookTabs, tk.Tk):

    def __init__(self):

        super().__init__()

        self.title(
            "Grayscale License Plate Image Enhancement"
        )

        self.geometry("1320x820")
        self.minsize(1050, 680)

        self.configure(bg="#eef1f6")

        self.dataset_path = tk.StringVar()

        self.status = tk.StringVar(
            value="Select the LPBlur dataset folder."
        )

        self.max_pairs = tk.IntVar(value=0)

        self.method_vars = {
            method: tk.BooleanVar(value=True)
            for method in METHODS
        }

        self.pairs = []
        self.batch_rows = []
        self.summary_rows = []

        self.current_items = []

        self.photo = None
        self.batch_running = False

        self.configure_style()
        self.build_interface()


    # ========================================================
    # STYLE
    # ========================================================

    def configure_style(self):

        style = ttk.Style(self)

        style.theme_use("clam")

        style.configure(
            ".",
            font=("Segoe UI", 10)
        )

        style.configure(
            "TButton",
            padding=(10, 6)
        )

        style.configure(
            "Accent.TButton",
            background="#2563eb",
            foreground="white",
            padding=(12, 7),
            font=("Segoe UI", 10, "bold")
        )

        style.map(
            "Accent.TButton",
            background=[
                ("active", "#1d4ed8"),
                ("disabled", "#93c5fd")
            ]
        )

        style.configure(
            "TNotebook",
            background="#eef1f6",
            borderwidth=0
        )

        style.configure(
            "TNotebook.Tab",
            padding=(18, 8),
            background="#dfe4ee",
            foreground="#475569"
        )

        style.map(
            "TNotebook.Tab",
            background=[
                ("selected", "white")
            ],
            foreground=[
                ("selected", "#2563eb")
            ]
        )

        style.configure(
            "Treeview",
            rowheight=27,
            background="white",
            fieldbackground="white"
        )

        style.configure(
            "Treeview.Heading",
            background="#f1f4f9",
            foreground="#111827",
            padding=6
        )

        style.configure(
            "Horizontal.TProgressbar",
            troughcolor="#e5e9f0",
            background="#2563eb",
            thickness=10
        )


    # ========================================================
    # CARD
    # ========================================================

    def create_card(self, parent, title):

        outer = tk.Frame(
            parent,
            bg="white",
            highlightbackground="#d9dee8",
            highlightthickness=1
        )

        tk.Label(
            outer,
            text=title,
            bg="white",
            fg="#111827",
            font=("Segoe UI", 11, "bold"),
            anchor="w"
        ).pack(
            fill="x",
            padx=13,
            pady=(10, 5)
        )

        inner = tk.Frame(
            outer,
            bg="white"
        )

        inner.pack(
            fill="both",
            expand=True,
            padx=13,
            pady=(0, 12)
        )

        return outer, inner


    # ========================================================
    # INTERFACE
    # ========================================================

    def build_interface(self):

        header = tk.Frame(
            self,
            bg="#0f172a",
            height=62
        )

        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="License Plate Enhancement",
            bg="#0f172a",
            fg="white",
            font=("Segoe UI", 16, "bold")
        ).pack(
            side="left",
            padx=20
        )

        tk.Label(
            header,
            text="Grayscale Enhancement | PSNR | SSIM | MSE",
            bg="#0f172a",
            fg="#94a3b8"
        ).pack(
            side="left",
            padx=4
        )

        status_bar = tk.Frame(
            self,
            bg="#e2e7f0"
        )

        status_bar.pack(
            side="bottom",
            fill="x"
        )

        tk.Label(
            status_bar,
            textvariable=self.status,
            bg="#e2e7f0",
            fg="#6b7280",
            anchor="w"
        ).pack(
            fill="x",
            padx=12,
            pady=5
        )

        body = tk.Frame(
            self,
            bg="#eef1f6"
        )

        body.pack(
            fill="both",
            expand=True,
            padx=14,
            pady=12
        )

        # SIDEBAR

        sidebar = tk.Frame(
            body,
            bg="#eef1f6",
            width=330
        )

        sidebar.pack(
            side="left",
            fill="y",
            padx=(0, 12)
        )

        sidebar.pack_propagate(False)

        # Dataset card

        card, inner = self.create_card(
            sidebar,
            "1  Dataset"
        )

        card.pack(fill="x")

        tk.Label(
            inner,
            text="Select LPBlur root folder",
            bg="white",
            fg="#6b7280"
        ).pack(anchor="w")

        path_row = tk.Frame(
            inner,
            bg="white"
        )

        path_row.pack(
            fill="x",
            pady=5
        )

        ttk.Entry(
            path_row,
            textvariable=self.dataset_path
        ).pack(
            side="left",
            fill="x",
            expand=True
        )

        ttk.Button(
            path_row,
            text="Browse",
            command=self.browse_dataset
        ).pack(
            side="left",
            padx=(5, 0)
        )

        ttk.Button(
            inner,
            text="Load Dataset",
            style="Accent.TButton",
            command=self.load_dataset
        ).pack(fill="x")

        ttk.Button(
            inner,
            text="Open Single Image",
            command=self.open_single_image
        ).pack(
            fill="x",
            pady=(5, 0)
        )

        # Methods card

        card, inner = self.create_card(
            sidebar,
            "2  Enhancement Methods"
        )

        card.pack(
            fill="x",
            pady=10
        )

        for method, variable in self.method_vars.items():

            ttk.Checkbutton(
                inner,
                text=method,
                variable=variable,
                command=self.refresh_selected_image
            ).pack(
                anchor="w",
                pady=2
            )

        buttons = tk.Frame(
            inner,
            bg="white"
        )

        buttons.pack(
            fill="x",
            pady=7
        )

        ttk.Button(
            buttons,
            text="All",
            command=lambda: self.set_all_methods(True)
        ).pack(side="left")

        ttk.Button(
            buttons,
            text="None",
            command=lambda: self.set_all_methods(False)
        ).pack(
            side="left",
            padx=6
        )

        # Image list

        card, inner = self.create_card(
            sidebar,
            "3  Images"
        )

        card.pack(
            fill="both",
            expand=True
        )

        self.count_label = tk.Label(
            inner,
            text="No images loaded",
            bg="white",
            fg="#6b7280"
        )

        self.count_label.pack(
            anchor="w",
            pady=(0, 5)
        )

        list_frame = tk.Frame(
            inner,
            bg="white"
        )

        list_frame.pack(
            fill="both",
            expand=True
        )

        self.image_list = tk.Listbox(
            list_frame,
            exportselection=False,
            relief="flat",
            font=("Segoe UI", 9),
            bg="#f8fafc",
            selectbackground="#2563eb",
            selectforeground="white"
        )

        scrollbar = ttk.Scrollbar(
            list_frame,
            command=self.image_list.yview
        )

        self.image_list.config(
            yscrollcommand=scrollbar.set
        )

        self.image_list.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.image_list.bind(
            "<<ListboxSelect>>",
            lambda event: self.refresh_selected_image()
        )

        # MAIN AREA

        main = tk.Frame(
            body,
            bg="#eef1f6"
        )

        main.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.notebook = ttk.Notebook(main)

        self.notebook.pack(
            fill="both",
            expand=True
        )

        # Viewer tab

        viewer = tk.Frame(
            self.notebook,
            bg="#eef1f6"
        )

        self.notebook.add(
            viewer,
            text=" Viewer "
        )

        viewer.rowconfigure(0, weight=1)
        viewer.columnconfigure(0, weight=1)

        self.viewer_frame = tk.Frame(
            viewer,
            bg="white",
            highlightbackground="#d9dee8",
            highlightthickness=1
        )

        self.viewer_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            pady=(9, 8)
        )

        self.viewer_label = tk.Label(
            self.viewer_frame,
            text="Load dataset and select an image",
            bg="white",
            fg="#6b7280"
        )

        self.viewer_label.place(
            relx=0.5,
            rely=0.5,
            anchor="center"
        )

        self.viewer_frame.bind(
            "<Configure>",
            lambda event: self.render_viewer()
        )

        metric_frame = tk.Frame(
            viewer,
            bg="white",
            highlightbackground="#d9dee8",
            highlightthickness=1
        )

        metric_frame.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        self.metric_tree = self.create_tree(metric_frame)

        self.metric_tree.pack(
            fill="x",
            padx=6,
            pady=6
        )

        self.metric_note = tk.Label(
            metric_frame,
            text="Metrics require a sharp reference.",
            bg="white",
            fg="#6b7280",
            anchor="w"
        )

        self.metric_note.pack(
            fill="x",
            padx=12,
            pady=(0, 8)
        )

        self.build_notebook_tab(self.notebook)

        # Batch tab

        batch = tk.Frame(
            self.notebook,
            bg="#eef1f6"
        )

        self.notebook.add(
            batch,
            text=" Batch Evaluation "
        )

        controls = tk.Frame(
            batch,
            bg="#eef1f6"
        )

        controls.pack(
            fill="x",
            pady=(10, 7)
        )

        tk.Label(
            controls,
            text="Max pairs (0 = all)",
            bg="#eef1f6",
            fg="#6b7280"
        ).pack(side="left")

        ttk.Spinbox(
            controls,
            from_=0,
            to=100000,
            textvariable=self.max_pairs,
            width=8
        ).pack(
            side="left",
            padx=(6, 12)
        )

        self.run_button = ttk.Button(
            controls,
            text="Run on all pairs",
            style="Accent.TButton",
            command=self.run_batch
        )

        self.run_button.pack(side="left")

        ttk.Button(
            controls,
            text="Export CSV",
            command=self.export_csv
        ).pack(
            side="left",
            padx=6
        )

        ttk.Button(
            controls,
            text="Save 10 comparisons",
            command=self.save_comparisons
        ).pack(side="left")

        self.progress = ttk.Progressbar(
            batch,
            mode="determinate"
        )

        self.progress.pack(
            fill="x",
            pady=(0, 8)
        )

        summary_frame = tk.Frame(
            batch,
            bg="white",
            highlightbackground="#d9dee8",
            highlightthickness=1
        )

        summary_frame.pack(fill="x")

        self.summary_tree = self.create_tree(
            summary_frame
        )

        self.summary_tree.pack(
            fill="x",
            padx=6,
            pady=6
        )

        charts = tk.Frame(
            batch,
            bg="#eef1f6"
        )

        charts.pack(
            fill="both",
            expand=True,
            pady=(8, 0)
        )

        charts.columnconfigure(0, weight=1)
        charts.columnconfigure(1, weight=1)
        charts.rowconfigure(0, weight=1)

        self.psnr_canvas = tk.Canvas(
            charts,
            bg="white",
            highlightbackground="#d9dee8"
        )

        self.ssim_canvas = tk.Canvas(
            charts,
            bg="white",
            highlightbackground="#d9dee8"
        )

        self.psnr_canvas.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 5)
        )

        self.ssim_canvas.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(5, 0)
        )

        self.psnr_canvas.bind(
            "<Configure>",
            lambda event: self.draw_charts()
        )

        self.ssim_canvas.bind(
            "<Configure>",
            lambda event: self.draw_charts()
        )


    # ========================================================
    # TABLE
    # ========================================================

    def create_tree(self, parent):

        tree = ttk.Treeview(
            parent,
            columns=("method", "psnr", "ssim", "mse"),
            show="headings",
            height=6
        )

        columns = {
            "method": ("Method", 260, "w"),
            "psnr": ("PSNR (dB)", 110, "center"),
            "ssim": ("SSIM", 110, "center"),
            "mse": ("MSE", 110, "center")
        }

        for key, (title, width, anchor) in columns.items():

            tree.heading(
                key,
                text=title
            )

            tree.column(
                key,
                width=width,
                anchor=anchor
            )

        tree.tag_configure(
            "best",
            background="#dcfce7"
        )

        tree.tag_configure(
            "original",
            foreground="#6b7280"
        )

        return tree


    # ========================================================
    # DATASET
    # ========================================================

    def browse_dataset(self):

        folder = filedialog.askdirectory(
            title="Select LPBlur dataset folder"
        )

        if folder:
            self.dataset_path.set(folder)


    def load_dataset(self):

        root = self.dataset_path.get().strip()

        if not os.path.isdir(root):

            messagebox.showerror(
                "Dataset",
                "Please select a valid dataset folder."
            )

            return

        try:

            pairs, unmatched = find_pairs(root)

        except Exception as error:

            messagebox.showerror(
                "Dataset Error",
                str(error)
            )

            return

        self.pairs = pairs

        self.image_list.delete(
            0,
            "end"
        )

        for name, _, _ in pairs:

            self.image_list.insert(
                "end",
                name
            )

        self.count_label.config(
            text=f"{len(pairs)} matched pairs"
        )

        self.status.set(
            f"Loaded {len(pairs)} pairs. Unmatched: {unmatched}"
        )

        if pairs:

            self.image_list.selection_set(0)

            self.refresh_selected_image()


    def open_single_image(self):

        blurred_path = filedialog.askopenfilename(
            title="Select blurred image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")
            ]
        )

        if not blurred_path:
            return

        sharp_path = filedialog.askopenfilename(
            title="Select sharp reference (Cancel if unavailable)",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")
            ]
        )

        self.pairs = [
            (
                os.path.basename(blurred_path),
                blurred_path,
                sharp_path if sharp_path else None
            )
        ]

        self.image_list.delete(
            0,
            "end"
        )

        self.image_list.insert(
            "end",
            os.path.basename(blurred_path)
        )

        self.count_label.config(
            text="1 image loaded"
        )

        self.image_list.selection_set(0)

        self.refresh_selected_image()


    # ========================================================
    # VIEWER
    # ========================================================

    def selected_methods(self):

        return [
            name
            for name, variable in self.method_vars.items()
            if variable.get()
        ]


    def set_all_methods(self, selected):

        for variable in self.method_vars.values():

            variable.set(selected)

        self.refresh_selected_image()


    def refresh_selected_image(self):

        selection = self.image_list.curselection()

        if not selection or not self.pairs:
            return

        _, blur_path, sharp_path = self.pairs[selection[0]]

        blurred = read_gray(blur_path)

        sharp = (
            read_gray(sharp_path)
            if sharp_path else None
        )

        if blurred is None:

            messagebox.showerror(
                "Image Error",
                "Could not read blurred image."
            )

            return

        if sharp_path and sharp is None:

            messagebox.showerror(
                "Image Error",
                "Could not read sharp image."
            )

            return

        try:

            outputs, metrics = evaluate_image(
                blurred,
                sharp,
                self.selected_methods()
            )

        except Exception as error:

            messagebox.showerror(
                "Processing Error",
                str(error)
            )

            return

        self.current_items = list(
            outputs.items()
        )

        if sharp is not None:

            self.current_items.append(
                ("Ground truth (sharp)", sharp)
            )

        self.render_viewer()

        for item in self.metric_tree.get_children():

            self.metric_tree.delete(item)

        if metrics:

            enhanced = {
                k: v for k, v in metrics.items()
                if k != ORIGINAL
            }

            best = (
                max(
                    enhanced,
                    key=lambda k: enhanced[k][1]
                )
                if enhanced else None
            )

            for name, (p, s, e) in metrics.items():

                tags = ()

                if name == best:
                    tags = ("best",)

                elif name == ORIGINAL:
                    tags = ("original",)

                self.metric_tree.insert(
                    "",
                    "end",
                    values=(
                        name,
                        f"{p:.2f}",
                        f"{s:.4f}",
                        f"{e:.2f}"
                    ),
                    tags=tags
                )

            self.metric_note.config(
                text=f"Best SSIM: {best}"
                if best else "No enhancement methods selected."
            )

        else:

            self.metric_note.config(
                text="No sharp reference available."
            )

        self.status.set(
            f"Viewing: {self.pairs[selection[0]][0]}"
        )


    def render_viewer(self):

        if not self.current_items:
            return

        width = max(
            200,
            self.viewer_frame.winfo_width() - 20
        )

        height = max(
            150,
            self.viewer_frame.winfo_height() - 20
        )

        columns = 2 if len(self.current_items) > 2 else 1

        tile_width = max(
            180,
            min(360, width // columns - 15)
        )

        tile_height = int(
            tile_width * 0.48
        )

        tiles = []

        for title, image in self.current_items:

            resized = cv2.resize(
                image,
                (tile_width, tile_height),
                interpolation=cv2.INTER_AREA
            )

            resized = cv2.cvtColor(
                resized,
                cv2.COLOR_GRAY2RGB
            )

            tile = np.full(
                (tile_height + 30, tile_width, 3),
                245,
                dtype=np.uint8
            )

            tile[30:, :, :] = resized

            cv2.putText(
                tile,
                title[:38],
                (7, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (35, 45, 65),
                1,
                cv2.LINE_AA
            )

            tiles.append(tile)

        rows = []

        for start in range(
            0,
            len(tiles),
            columns
        ):

            row_tiles = tiles[
                start:start + columns
            ]

            if len(row_tiles) < columns:

                row_tiles.append(
                    np.full_like(
                        row_tiles[0],
                        245
                    )
                )

            rows.append(
                np.hstack(row_tiles)
            )

        panel = np.vstack(rows)

        ph, pw = panel.shape[:2]

        scale = min(
            width / pw,
            height / ph,
            1.0
        )

        if scale < 1:

            panel = cv2.resize(
                panel,
                (
                    int(pw * scale),
                    int(ph * scale)
                ),
                interpolation=cv2.INTER_AREA
            )

        self.photo = ImageTk.PhotoImage(
            Image.fromarray(panel)
        )

        self.viewer_label.config(
            image=self.photo,
            text=""
        )

        self.viewer_label.place(
            relx=0.5,
            rely=0.5,
            anchor="center"
        )


    # ========================================================
    # BATCH EVALUATION
    # ========================================================

    def run_batch(self):

        if self.batch_running:
            return

        valid_pairs = [
            pair for pair in self.pairs
            if pair[2]
        ]

        if not valid_pairs:

            messagebox.showwarning(
                "Batch Evaluation",
                "Load image pairs with sharp references first."
            )

            return

        methods = self.selected_methods()

        if not methods:

            messagebox.showwarning(
                "Methods",
                "Select at least one method."
            )

            return

        limit = self.max_pairs.get()

        if limit > 0:

            valid_pairs = valid_pairs[:limit]

        self.batch_running = True

        self.run_button.config(
            state="disabled"
        )

        self.progress.configure(
            maximum=len(valid_pairs),
            value=0
        )

        self.batch_rows = []

        threading.Thread(
            target=self.batch_worker,
            args=(valid_pairs, methods),
            daemon=True
        ).start()


    def batch_worker(self, pairs, methods):

        rows = []
        errors = []

        total = len(pairs)

        for index, (name, blur_path, sharp_path) in enumerate(
            pairs,
            start=1
        ):

            try:

                blurred = read_gray(blur_path)

                sharp = read_gray(sharp_path)

                if blurred is None or sharp is None:

                    raise ValueError(
                        "Could not read image."
                    )

                _, metrics = evaluate_image(
                    blurred,
                    sharp,
                    methods
                )

                for method, (p, s, e) in metrics.items():

                    rows.append({
                        "image": name,
                        "method": method,
                        "PSNR": p,
                        "SSIM": s,
                        "MSE": e
                    })

            except Exception as error:

                errors.append(
                    f"{name}: {error}"
                )

            self.after(
                0,
                self.update_progress,
                index,
                total
            )

        self.after(
            0,
            self.finish_batch,
            rows,
            errors
        )


    def update_progress(self, current, total):

        self.progress.configure(
            value=current
        )

        self.status.set(
            f"Evaluating {current}/{total}"
        )


    def finish_batch(self, rows, errors):

        self.batch_running = False

        self.run_button.config(
            state="normal"
        )

        self.batch_rows = rows

        self.summary_rows = []

        for method in dict.fromkeys(
            row["method"] for row in rows
        ):

            method_rows = [
                row for row in rows
                if row["method"] == method
            ]

            self.summary_rows.append((
                method,

                float(np.mean([
                    row["PSNR"] for row in method_rows
                ])),

                float(np.mean([
                    row["SSIM"] for row in method_rows
                ])),

                float(np.mean([
                    row["MSE"] for row in method_rows
                ]))
            ))

        for item in self.summary_tree.get_children():

            self.summary_tree.delete(item)

        enhanced = [
            row for row in self.summary_rows
            if row[0] != ORIGINAL
        ]

        best = (
            max(
                enhanced,
                key=lambda row: row[2]
            )[0]
            if enhanced else None
        )

        for method, p, s, e in self.summary_rows:

            tags = ()

            if method == best:
                tags = ("best",)

            elif method == ORIGINAL:
                tags = ("original",)

            self.summary_tree.insert(
                "",
                "end",
                values=(
                    method,
                    f"{p:.2f}",
                    f"{s:.4f}",
                    f"{e:.2f}"
                ),
                tags=tags
            )

        completed = len(
            set(row["image"] for row in rows)
        )

        self.status.set(
            f"Batch completed: {completed} pairs. Best mean SSIM: {best}"
        )

        self.draw_charts()

        if errors:

            messagebox.showwarning(
                "Batch Errors",
                f"{len(errors)} images failed.\n"
                + "\n".join(errors[:8])
            )


    # ========================================================
    # CHARTS
    # ========================================================

    def draw_charts(self):

        self.draw_bar_chart(
            self.psnr_canvas,
            "Mean PSNR (dB)",
            [
                (row[0], row[1])
                for row in self.summary_rows
            ]
        )

        self.draw_bar_chart(
            self.ssim_canvas,
            "Mean SSIM",
            [
                (row[0], row[2])
                for row in self.summary_rows
            ]
        )


    def draw_bar_chart(self, canvas, title, data):

        canvas.delete("all")

        width = max(
            100,
            canvas.winfo_width()
        )

        height = max(
            100,
            canvas.winfo_height()
        )

        canvas.create_text(
            12,
            15,
            text=title,
            anchor="w",
            font=("Segoe UI", 10, "bold"),
            fill="#111827"
        )

        if not data:

            canvas.create_text(
                width / 2,
                height / 2,
                text="Run batch evaluation",
                fill="#6b7280"
            )

            return

        left = 155
        top = 38

        row_height = max(
            24,
            (height - top - 10) / len(data)
        )

        max_value = max(
            max(value, 0)
            for _, value in data
        ) or 1

        for index, (name, value) in enumerate(data):

            y = top + index * row_height

            bar_width = max(
                2,
                (width - left - 55)
                * max(value, 0) / max_value
            )

            color = (
                "#cbd5e1"
                if name == ORIGINAL
                else "#2563eb"
            )

            canvas.create_text(
                left - 8,
                y + row_height / 2,
                text=name,
                anchor="e",
                font=("Segoe UI", 8),
                fill="#111827"
            )

            canvas.create_rectangle(
                left,
                y + 5,
                left + bar_width,
                y + row_height - 5,
                fill=color,
                outline=""
            )

            canvas.create_text(
                left + bar_width + 5,
                y + row_height / 2,
                text=f"{value:.3f}",
                anchor="w",
                font=("Segoe UI", 8, "bold"),
                fill="#111827"
            )


    # ========================================================
    # EXPORT CSV
    # ========================================================

    def export_csv(self):

        if not self.batch_rows:

            messagebox.showinfo(
                "Export",
                "Run batch evaluation first."
            )

            return

        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="LPBlur_results.csv",
            filetypes=[
                ("CSV files", "*.csv")
            ]
        )

        if not path:
            return

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "image",
                    "method",
                    "PSNR",
                    "SSIM",
                    "MSE"
                ]
            )

            writer.writeheader()

            writer.writerows(
                self.batch_rows
            )

        summary_path = (
            os.path.splitext(path)[0]
            + "_summary.csv"
        )

        with open(
            summary_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Method",
                "Mean PSNR",
                "Mean SSIM",
                "Mean MSE"
            ])

            writer.writerows(
                self.summary_rows
            )

        messagebox.showinfo(
            "Export Complete",
            f"Detailed results:\n{path}\n\nSummary:\n{summary_path}"
        )


    # ========================================================
    # SAVE COMPARISON IMAGES
    # ========================================================

    def save_comparisons(self):

        pairs = [
            pair for pair in self.pairs
            if pair[2]
        ][:10]

        if not pairs:

            messagebox.showwarning(
                "Comparisons",
                "Load image pairs first."
            )

            return

        methods = self.selected_methods()

        if not methods:

            messagebox.showwarning(
                "Methods",
                "Select at least one method."
            )

            return

        output_folder = filedialog.askdirectory(
            title="Select output folder"
        )

        if not output_folder:
            return

        saved = 0

        for name, blur_path, sharp_path in pairs:

            blurred = read_gray(blur_path)

            sharp = read_gray(sharp_path)

            if blurred is None or sharp is None:
                continue

            outputs, _ = evaluate_image(
                blurred,
                sharp,
                methods
            )

            items = list(outputs.items())

            items.append(
                ("Ground truth (sharp)", sharp)
            )

            tile_width = 320
            tile_height = 160

            columns = 3
            tiles = []

            for title, image in items:

                resized = cv2.resize(
                    image,
                    (tile_width, tile_height),
                    interpolation=cv2.INTER_AREA
                )

                tile = np.full(
                    (tile_height + 28, tile_width, 3),
                    245,
                    dtype=np.uint8
                )

                tile[28:, :, :] = cv2.cvtColor(
                    resized,
                    cv2.COLOR_GRAY2BGR
                )

                cv2.putText(
                    tile,
                    title[:38],
                    (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (35, 45, 65),
                    1,
                    cv2.LINE_AA
                )

                tiles.append(tile)

            while len(tiles) % columns:

                tiles.append(
                    np.full_like(
                        tiles[0],
                        245
                    )
                )

            rows = []

            for i in range(
                0,
                len(tiles),
                columns
            ):

                rows.append(
                    np.hstack(
                        tiles[i:i + columns]
                    )
                )

            panel = np.vstack(rows)

            safe_name = os.path.splitext(name)[0]

            output_path = os.path.join(
                output_folder,
                safe_name + "_comparison.png"
            )

            if write_image(output_path, panel):
                saved += 1

        messagebox.showinfo(
            "Comparisons",
            f"Saved {saved} comparison images."
        )

        self.status.set(
            f"Saved {saved} comparison images."
        )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    app = LicensePlateGUI()
    app.mainloop()