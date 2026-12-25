"""
LiverCare AI — Tkinter desktop interface
Requires:
  - models/livercare_model.pkl (created by train_model.py)
  - models/model_metadata.json
  - reports/model_comparison.csv (optional, for the performance page)

Run from the project folder:
  python app.py

Educational prototype only. Not a medical diagnostic tool.
"""

from pathlib import Path
import json
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "livercare_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
METRICS_PATH = BASE_DIR / "reports" / "model_comparison.csv"
ASSETS_DIR = BASE_DIR / "assets"

FEATURES = [
    ("Age", "Age (years)", "numeric"),
    ("Gender", "Gender", "gender"),
    ("TB", "Total Bilirubin (TB)", "numeric"),
    ("DB", "Direct Bilirubin (DB)", "numeric"),
    ("Alkphos", "Alkaline Phosphotase (Alkphos)", "numeric"),
    ("Sgpt", "Alanine Aminotransferase (SGPT / ALT)", "numeric"),
    ("Sgot", "Aspartate Aminotransferase (SGOT / AST)", "numeric"),
    ("TP", "Total Proteins (TP)", "numeric"),
    ("ALB", "Albumin (ALB)", "numeric"),
    ("A/G Ratio", "Albumin / Globulin Ratio (A/G)", "numeric"),
]

BG = "#F3F7FA"
NAVY = "#142B3B"
NAVY_2 = "#1D3B4D"
TEAL = "#0F9D91"
TEAL_DARK = "#087F77"
TEXT = "#1D2D3A"
MUTED = "#6B7C89"
WHITE = "#FFFFFF"
BORDER = "#DFE8ED"
PALE_TEAL = "#E5F5F3"
PALE_BLUE = "#EAF1F7"
PALE_ORANGE = "#FFF3E5"


class LiverCareApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ZaBir | Liver Function Analysis")
        self.geometry("1180x780")
        self.minsize(1000, 680)
        self.configure(bg=BG)

        self.model = None
        self.metadata = {}
        self.metrics = None
        self.form_vars = {}
        self.result_frame = None
        self.logo_image = None

        self._configure_styles()
        self._load_assets_and_data()
        self._build_shell()
        self.show_page("Dashboard")

    def _configure_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TCombobox",
            fieldbackground=WHITE,
            background=WHITE,
            foreground=TEXT,
            padding=8,
            arrowsize=14,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", WHITE)],
            selectbackground=[("readonly", WHITE)],
            selectforeground=[("readonly", TEXT)],
        )

    def _load_assets_and_data(self):
        if not MODEL_PATH.exists():
            messagebox.showerror(
                "Trained model not found",
                "Could not find the trained model:\n\n"
                f"{MODEL_PATH}\n\n"
                "First run: python train_model.py\n"
                "Make sure the models folder is beside app.py.",
            )
            self.destroy()
            raise SystemExit(1)

        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror(
                "Model loading error",
                f"Could not load the model file.\n\n{exc}\n\n"
                "Check that the model was trained with the same scikit-learn "
                "environment used to run this app.",
            )
            self.destroy()
            raise SystemExit(1)

        if METADATA_PATH.exists():
            try:
                self.metadata = json.loads(
                    METADATA_PATH.read_text(encoding="utf-8")
                )
            except Exception:
                self.metadata = {}

        if METRICS_PATH.exists():
            try:
                self.metrics = pd.read_csv(METRICS_PATH)
            except Exception:
                self.metrics = None

        # Optional user-provided logo: assets/logo.png
        logo_path = ASSETS_DIR / "logo.png"
        if logo_path.exists():
            try:
                image = Image.open(logo_path).convert("RGBA")
                image.thumbnail((42, 42))
                self.logo_image = ImageTk.PhotoImage(image)
            except Exception:
                self.logo_image = None

    def _build_shell(self):
        self.sidebar = tk.Frame(self, bg=NAVY, width=235)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        brand = tk.Frame(self.sidebar, bg=NAVY)
        brand.pack(fill="x", padx=20, pady=(25, 32))

        if self.logo_image:
            tk.Label(brand, image=self.logo_image, bg=NAVY).pack(side="left", padx=(0, 10))
        else:
            mark = tk.Canvas(brand, width=42, height=42, bg=NAVY, highlightthickness=0)
            mark.pack(side="left", padx=(0, 10))
            mark.create_oval(3, 3, 39, 39, fill=TEAL, outline="")
            mark.create_text(21, 21, text="L", fill=WHITE, font=("Segoe UI", 20, "bold"))

        brand_text = tk.Frame(brand, bg=NAVY)
        brand_text.pack(side="left")
        tk.Label(
            brand_text, text="ZaBir", bg=NAVY, fg=WHITE,
            font=("Segoe UI", 17, "bold")
        ).pack(anchor="w")
        tk.Label(
            brand_text, text="LIVER FUNCTION ESTIMATION", bg=NAVY, fg="#9DB4C2",
            font=("Segoe UI", 7, "bold")
        ).pack(anchor="w", pady=(1, 0))

        tk.Label(
            self.sidebar, text="WORKSPACE", bg=NAVY, fg="#8199A8",
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=24, pady=(0, 10))

        self.nav_buttons = {}
        for name, symbol in [
            ("Dashboard", "⌂"),
            ("Prediction", "✚"),
            ("Model Performance", "▥"),
            ("About System", "ⓘ"),
        ]:
            button = tk.Button(
                self.sidebar,
                text=f"  {symbol}    {name}",
                anchor="w",
                command=lambda page=name: self.show_page(page),
                bg=NAVY,
                fg="#C5D4DD",
                activebackground=NAVY_2,
                activeforeground=WHITE,
                relief="flat",
                bd=0,
                padx=18,
                pady=13,
                font=("Segoe UI", 10, "bold"),
                cursor="hand2",
            )
            button.pack(fill="x", padx=12, pady=3)
            self.nav_buttons[name] = button

        spacer = tk.Frame(self.sidebar, bg=NAVY)
        spacer.pack(fill="both", expand=True)

        tk.Frame(self.sidebar, bg="#345061", height=1).pack(fill="x", padx=20, pady=14)
        tk.Label(
            self.sidebar,
            text="EDUCATIONAL PROTOTYPE\nNot for medical diagnosis",
            bg=NAVY, fg="#91A8B5", justify="left",
            font=("Segoe UI", 8), padx=22, pady=4
        ).pack(anchor="w", pady=(0, 18))

        self.main = tk.Frame(self, bg=BG)
        self.main.pack(side="left", fill="both", expand=True)

        self.header = tk.Frame(self.main, bg=WHITE, height=72)
        self.header.pack(fill="x")
        self.header.pack_propagate(False)
        self.header_title = tk.Label(
            self.header, text="Dashboard", bg=WHITE, fg=TEXT,
            font=("Segoe UI", 17, "bold")
        )
        self.header_title.pack(side="left", padx=30)
        tk.Label(
            self.header, text="ZaBir  /  MACHINE LEARNING",
            bg=WHITE, fg=MUTED, font=("Segoe UI", 8, "bold")
        ).pack(side="right", padx=30)

        self.content = tk.Frame(self.main, bg=BG)
        self.content.pack(fill="both", expand=True, padx=28, pady=24)

    def _clear_content(self):
        for child in self.content.winfo_children():
            child.destroy()

    def show_page(self, page):
        self._clear_content()
        self.header_title.config(text=page)
        for name, button in self.nav_buttons.items():
            selected = name == page
            button.config(
                bg=NAVY_2 if selected else NAVY,
                fg=WHITE if selected else "#C5D4DD",
            )

        if page == "Dashboard":
            self._dashboard_page()
        elif page == "Prediction":
            self._prediction_page()
        elif page == "Model Performance":
            self._performance_page()
        else:
            self._about_page()

    def _section_title(self, parent, title, subtitle=None):
        tk.Label(
            parent, text=title, bg=BG, fg=TEXT,
            font=("Segoe UI", 19, "bold")
        ).pack(anchor="w")
        if subtitle:
            tk.Label(
                parent, text=subtitle, bg=BG, fg=MUTED,
                font=("Segoe UI", 9)
            ).pack(anchor="w", pady=(5, 0))

    def _card(self, parent, padx=0, pady=0):
        card = tk.Frame(parent, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        card.pack_propagate(False)
        return card

    def _dashboard_page(self):
        self._section_title(
            self.content,
            "Welcome to Liver Function Analysis System",
            "An educational machine-learning interface for exploring liver function data.",
        )

        hero = tk.Frame(self.content, bg=NAVY_2, height=175)
        hero.pack(fill="x", pady=(22, 18))
        hero.pack_propagate(False)
        left = tk.Frame(hero, bg=NAVY_2)
        left.pack(side="left", fill="both", expand=True, padx=25, pady=22)
        tk.Label(
            left, text="LIVER FUNCTION ESTIMATION",
            bg=NAVY_2, fg="#8EDBD3", font=("Segoe UI", 8, "bold")
        ).pack(anchor="w")
        tk.Label(
            left, text="Explore a model-based\nprediction from lab values",
            bg=NAVY_2, fg=WHITE, font=("Segoe UI", 19, "bold"),
            justify="left"
        ).pack(anchor="w", pady=(8, 6))
        tk.Label(
            left, text="Enter the ILPD input features to view an educational model estimate.",
            bg=NAVY_2, fg="#D1E0E8", font=("Segoe UI", 9)
        ).pack(anchor="w")
        self._button(hero, "Start prediction  →", self.show_prediction, light=True).pack(
            side="right", padx=28, pady=58
        )

        stats = tk.Frame(self.content, bg=BG)
        stats.pack(fill="x")
        stats.columnconfigure((0, 1, 2), weight=1, uniform="stats")
        best_name = self.metadata.get("selected_model", "Random Forest")
        best_metrics = self.metadata.get("test_metrics", {})
        accuracy = best_metrics.get("Accuracy")
        f1 = best_metrics.get("F1 Score")
        self._stat_card(stats, 0, "SELECTED MODEL", str(best_name), "Chosen from the training comparison")
        self._stat_card(stats, 1, "TEST ACCURACY", f"{float(accuracy):.1%}" if accuracy is not None else "See report", "Held-out test split")
        self._stat_card(stats, 2, "TEST F1 SCORE", f"{float(f1):.1%}" if f1 is not None else "See report", "Held-out test split")

        bottom = tk.Frame(self.content, bg=BG)
        bottom.pack(fill="both", expand=True, pady=(18, 0))
        bottom.columnconfigure(0, weight=3)
        bottom.columnconfigure(1, weight=2)

        info = tk.Frame(bottom, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        info.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        tk.Label(info, text="How it works", bg=WHITE, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=20, pady=(18, 8))
        for i, line in enumerate([
            "01   Enter patient age, gender, and liver test values.",
            "02   The saved preprocessing + model pipeline processes the inputs.",
            "03   Review the predicted class and model score.",
        ]):
            tk.Label(info, text=line, bg=WHITE, fg=MUTED,
                     font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=20, pady=8)

        warning = tk.Frame(bottom, bg=PALE_ORANGE, highlightbackground="#F2DFC4", highlightthickness=1)
        warning.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        tk.Label(warning, text="Important notice", bg=PALE_ORANGE, fg="#80551F",
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=18, pady=(18, 8))
        tk.Label(
            warning,
            text="This prototype is not clinically validated. It cannot diagnose liver disease or replace a healthcare professional.",
            bg=PALE_ORANGE, fg="#80551F", wraplength=250,
            justify="left", font=("Segoe UI", 9)
        ).pack(anchor="w", padx=18, pady=(0, 18))

    def _stat_card(self, parent, column, label, value, note):
        card = tk.Frame(parent, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        card.grid(row=0, column=column, sticky="nsew", padx=6, ipady=14)
        tk.Label(card, text=label, bg=WHITE, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(13, 5))
        tk.Label(card, text=value, bg=WHITE, fg=TEAL_DARK,
                 font=("Segoe UI", 15, "bold")).pack(anchor="w", padx=16)
        tk.Label(card, text=note, bg=WHITE, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", padx=16, pady=(4, 0))

    def _button(self, parent, text, command, light=False):
        return tk.Button(
            parent, text=text, command=command,
            bg=WHITE if light else TEAL,
            fg=TEAL_DARK if light else WHITE,
            activebackground="#DFF3F0" if light else TEAL_DARK,
            activeforeground=TEAL_DARK if light else WHITE,
            relief="flat", bd=0, padx=18, pady=10,
            font=("Segoe UI", 9, "bold"), cursor="hand2"
        )

    def show_prediction(self):
        self.show_page("Prediction")

    def _prediction_page(self):
        self._section_title(
            self.content,
            "Patient input",
            "Enter all 10 features used by the ILPD model. Use values from a laboratory report.",
        )

        outer = tk.Frame(self.content, bg=BG)
        outer.pack(fill="both", expand=True, pady=(16, 0))
        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)

        form = tk.Frame(outer, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        form.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        result = tk.Frame(outer, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        result.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        self.result_frame = result

        tk.Label(form, text="Liver function test values", bg=WHITE, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=20, pady=(18, 3))
        tk.Label(form, text="All fields are required", bg=WHITE, fg=MUTED,
                 font=("Segoe UI", 8)).pack(anchor="w", padx=20, pady=(0, 12))

        fields = tk.Frame(form, bg=WHITE)
        fields.pack(fill="both", expand=True, padx=20)
        fields.columnconfigure((0, 1), weight=1, uniform="field")

        self.form_vars = {}
        for index, (key, label, kind) in enumerate(FEATURES):
            row, col = divmod(index, 2)
            cell = tk.Frame(fields, bg=WHITE)
            cell.grid(row=row, column=col, sticky="ew", padx=(0, 10) if col == 0 else (10, 0), pady=7)
            tk.Label(cell, text=label, bg=WHITE, fg="#455866",
                     font=("Segoe UI", 8, "bold"), wraplength=210, justify="left").pack(anchor="w", pady=(0, 5))
            if kind == "gender":
                var = tk.StringVar(value="Male")
                widget = ttk.Combobox(cell, textvariable=var, values=["Male", "Female"],
                                      state="readonly", font=("Segoe UI", 9))
            else:
                var = tk.StringVar()
                widget = tk.Entry(
                    cell, textvariable=var, bg="#F8FAFC", fg=TEXT,
                    insertbackground=TEXT, relief="flat",
                    highlightthickness=1, highlightbackground=BORDER,
                    highlightcolor=TEAL, font=("Segoe UI", 10)
                )
            widget.pack(fill="x", ipady=7)
            self.form_vars[key] = var

        button_row = tk.Frame(form, bg=WHITE)
        button_row.pack(fill="x", padx=20, pady=18)
        self._button(button_row, "Run prediction", self.predict).pack(side="left")
        tk.Button(
            button_row, text="Clear form", command=self.clear_form,
            bg=WHITE, fg=MUTED, activebackground=BG, relief="flat",
            bd=0, padx=16, pady=10, font=("Segoe UI", 9, "bold"), cursor="hand2"
        ).pack(side="left", padx=8)

        tk.Label(result, text="Prediction result", bg=WHITE, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=20, pady=(18, 5))
        self.result_placeholder = tk.Frame(result, bg=WHITE)
        self.result_placeholder.pack(fill="both", expand=True, padx=20, pady=10)
        self._show_empty_result()

    def _show_empty_result(self):
        for child in self.result_placeholder.winfo_children():
            child.destroy()
        tk.Label(
            self.result_placeholder, text="✚", bg=PALE_TEAL, fg=TEAL_DARK,
            font=("Segoe UI", 30, "bold"), width=4, height=2
        ).pack(anchor="center", pady=(55, 16))
        tk.Label(
            self.result_placeholder, text="Waiting for patient values",
            bg=WHITE, fg=TEXT, font=("Segoe UI", 12, "bold")
        ).pack(anchor="center")
        tk.Label(
            self.result_placeholder,
            text="Complete the form and select Run prediction to see the model output.",
            bg=WHITE, fg=MUTED, wraplength=320, justify="center",
            font=("Segoe UI", 9)
        ).pack(anchor="center", pady=8)

    def clear_form(self):
        for key, var in self.form_vars.items():
            var.set("Male" if key == "Gender" else "")
        self._show_empty_result()

    def predict(self):
        values = {}
        try:
            for key, _, kind in FEATURES:
                raw = self.form_vars[key].get().strip()
                if kind == "gender":
                    if raw not in ("Male", "Female"):
                        raise ValueError("Please select Male or Female for Gender.")
                    values[key] = raw
                else:
                    if not raw:
                        raise ValueError(f"Please enter a value for {key}.")
                    number = float(raw)
                    if not np.isfinite(number):
                        raise ValueError(f"{key} must be a finite numeric value.")
                    if number < 0:
                        raise ValueError(f"{key} cannot be negative.")
                    if key == "Age" and (number <= 0 or number > 120):
                        raise ValueError("Age must be greater than 0 and no more than 120.")
                    values[key] = number
        except ValueError as exc:
            messagebox.showwarning("Check input", str(exc))
            return

        ordered = [key for key, _, _ in FEATURES]
        input_df = pd.DataFrame([[values[k] for k in ordered]], columns=ordered)

        try:
            prediction = int(self.model.predict(input_df)[0])
            score = None
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(input_df)[0]
                classes = list(self.model.classes_)
                if 1 in classes:
                    score = float(probabilities[classes.index(1)])
        except Exception as exc:
            messagebox.showerror("Prediction error", f"The model could not process these values.\n\n{exc}")
            return

        self._display_result(prediction, score)

    def _display_result(self, prediction, score):
        for child in self.result_placeholder.winfo_children():
            child.destroy()

        if prediction == 1:
            heading = "Positive model classification"
            description = (
                "The model classified this input in the ILPD liver-patient class. "
                "This is a dataset classification, not a diagnosis."
            )
            tint, accent = PALE_ORANGE, "#A66516"
        else:
            heading = "Negative model classification"
            description = (
                "The model classified this input in the ILPD non-liver-patient class. "
                "This does not rule out disease."
            )
            tint, accent = PALE_TEAL, TEAL_DARK

        tk.Label(
            self.result_placeholder, text="MODEL OUTPUT",
            bg=WHITE, fg=MUTED, font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=(18, 8))
        tk.Label(
            self.result_placeholder, text=heading,
            bg=tint, fg=accent, font=("Segoe UI", 15, "bold"),
            wraplength=340, justify="left", padx=16, pady=18
        ).pack(fill="x")
        tk.Label(
            self.result_placeholder, text=description,
            bg=WHITE, fg=TEXT, font=("Segoe UI", 9),
            wraplength=340, justify="left"
        ).pack(anchor="w", pady=(16, 14))

        if score is not None:
            tk.Label(
                self.result_placeholder,
                text=f"Model score for positive class: {score:.1%}",
                bg=WHITE, fg=TEXT, font=("Segoe UI", 10, "bold")
            ).pack(anchor="w")
            tk.Label(
                self.result_placeholder,
                text="This score is not a clinically calibrated probability of having liver disease.",
                bg=WHITE, fg=MUTED, font=("Segoe UI", 8),
                wraplength=340, justify="left"
            ).pack(anchor="w", pady=(5, 12))

        tk.Frame(self.result_placeholder, bg=BORDER, height=1).pack(fill="x", pady=10)
        tk.Label(
            self.result_placeholder,
            text="Medical disclaimer: Do not use this output to make health decisions. "
                 "Discuss test results with a qualified healthcare professional.",
            bg=PALE_ORANGE, fg="#80551F", font=("Segoe UI", 8),
            wraplength=340, justify="left", padx=12, pady=12
        ).pack(fill="x")

    def _performance_page(self):
        self._section_title(
            self.content,
            "Model performance",
            "Metrics from the held-out test set generated by train_model.py.",
        )
        if self.metrics is None or self.metrics.empty:
            message = "Performance report not found.\nRun train_model.py to generate reports/model_comparison.csv."
            tk.Label(self.content, text=message, bg=WHITE, fg=MUTED,
                     font=("Segoe UI", 10), justify="left", padx=20, pady=20).pack(fill="x", pady=20)
            return

        table = tk.Frame(self.content, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        table.pack(fill="x", pady=(20, 14))
        columns = list(self.metrics.columns)
        header = tk.Frame(table, bg=NAVY_2)
        header.pack(fill="x")
        for col in columns:
            tk.Label(header, text=col, bg=NAVY_2, fg=WHITE,
                     font=("Segoe UI", 8, "bold"), padx=8, pady=12).pack(
                         side="left", expand=True, fill="x"
                     )

        for _, row in self.metrics.iterrows():
            line = tk.Frame(table, bg=WHITE)
            line.pack(fill="x")
            for col in columns:
                value = row[col]
                if col != "Model":
                    try:
                        value = f"{float(value):.3f}"
                    except (ValueError, TypeError):
                        pass
                tk.Label(line, text=str(value), bg=WHITE, fg=TEXT,
                         font=("Segoe UI", 9), padx=8, pady=12).pack(
                             side="left", expand=True, fill="x"
                         )
            tk.Frame(table, bg=BORDER, height=1).pack(fill="x")

        selected = self.metadata.get("selected_model", "Not available")
        tk.Label(
            self.content, text=f"Selected model: {selected}",
            bg=PALE_TEAL, fg=TEAL_DARK, font=("Segoe UI", 10, "bold"),
            padx=16, pady=14
        ).pack(anchor="w", fill="x")

        note = (
            "These metrics describe one 80/20 split of a small, imbalanced dataset. "
            "They do not establish clinical performance or generalization to other populations."
        )
        tk.Label(self.content, text=note, bg=BG, fg=MUTED,
                 font=("Segoe UI", 9), wraplength=800, justify="left").pack(anchor="w", pady=14)

    def _about_page(self):
        self._section_title(
            self.content,
            "About ZaBir | Liver Function Analysis System",
            "A desktop machine-learning project built with Python.",
        )
        card = tk.Frame(self.content, bg=WHITE, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=20)
        content = (
            "Liver Function Analysis System is an educational desktop application that loads a trained "
            "scikit-learn pipeline and classifies user-entered ILPD laboratory features. "
            "The interface is built with Tkinter, while Pillow is used for optional image assets.\n\n"
            "Machine-learning workflow\n"
            "• Dataset: UCI Indian Liver Patient Dataset (ILPD)\n"
            "• Algorithms compared: Random Forest, Logistic Regression, and SVM\n"
            "• Selected model: " + str(self.metadata.get("selected_model", "Not available")) + "\n\n"
            "Input features\n"
            "Age, Gender, Total Bilirubin, Direct Bilirubin, Alkaline Phosphotase, "
            "SGPT, SGOT, Total Proteins, Albumin, and A/G Ratio.\n\n"
            "Medical and data limitations\n"
            "This software is not a medical device, has not been clinically validated, "
            "and must not be used for diagnosis, treatment, or screening. The ILPD dataset "
            "is small and geographically limited. Its model scores may not transfer to "
            "other populations or laboratory settings. Consult a qualified healthcare "
            "professional for medical interpretation."
        )
        tk.Label(
            card, text=content, bg=WHITE, fg=TEXT,
            font=("Segoe UI", 10), justify="left",
            wraplength=850, padx=24, pady=24
        ).pack(anchor="w")

    def run(self):
        self.mainloop()


if __name__ == "__main__":
    app = LiverCareApp()
    app.run()
