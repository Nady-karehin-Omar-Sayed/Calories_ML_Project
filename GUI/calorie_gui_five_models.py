"""
Calorie Predictor GUI
Run from the project root:
    python GUI/calorie_gui_five_models.py

Expected dataset:
    data/calories.csv

Required packages:
    pip install -r GUI/requirements_calorie_gui.txt
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


APP_TITLE = "CALORIE PREDICTOR"
BG = "#F4F6FA"
SIDEBAR = "#17243A"
CARD = "#FFFFFF"
WHITE = "#FFFFFF"
TEXT = "#17243A"
MUTED = "#718096"
ACCENT = "#315EFB"
GREEN = "#138A62"
ORANGE = "#D97706"
RED = "#D9485F"

FEATURES = [
    "Gender", "Age", "Height", "Weight",
    "Duration", "Heart_Rate", "Body_Temp"
]
RANGES = {
    "Age": (20, 79),
    "Height": (123, 222),
    "Weight": (36, 132),
    "Duration": (1, 30),
    "Heart_Rate": (67, 128),
    "Body_Temp": (37.1, 41.5),
}
MODEL_NAMES = [
    "Decision Tree",
    "Linear Regression",
    "Polynomial Regression",
    "SVR",
    "XGBoost",
]


def find_dataset():
    # This script lives in GUI/, so the project root is one level above it.
    project_root = Path(__file__).resolve().parent.parent
    dataset = project_root / "data" / "calories.csv"
    return dataset if dataset.exists() else None


class CaloriePredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1260x800")
        self.root.minsize(1080, 700)
        self.root.configure(bg=BG)

        self.dataset_path = None
        self.df = None
        self.models = {}
        self.metrics = {}
        self.history = []
        self.model_ready = False
        self.loading = True

        self._configure_styles()
        self._build_shell()
        self._show_loading()

        threading.Thread(target=self._load_and_train, daemon=True).start()

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"), foreground=TEXT)
        style.configure("Sub.TLabel", font=("Segoe UI", 10), foreground=MUTED)
        style.configure("Card.TFrame", background=CARD, relief="flat")
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=(13, 9))
        style.configure("Accent.TButton", background=ACCENT, foreground="white")
        style.map("Accent.TButton", background=[("active", "#244BE0")])
        style.configure("Treeview", rowheight=34, font=("Segoe UI", 10),
                        background="white", fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"),
                        background="#E9EEF7", foreground=TEXT, padding=9)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(18, 11), font=("Segoe UI", 10, "bold"))

    def _build_shell(self):
        self.shell = tk.Frame(self.root, bg=BG)
        self.shell.pack(fill="both", expand=True)

        self.sidebar = tk.Frame(self.shell, bg=SIDEBAR, width=225)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        tk.Label(self.sidebar, text="CALORIE", bg=SIDEBAR, fg="white",
                 font=("Segoe UI", 19, "bold")).pack(anchor="w", padx=25, pady=(28, 0))
        tk.Label(self.sidebar, text="P R E D I C T O R", bg=SIDEBAR, fg="#AAB8D0",
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=27, pady=(0, 35))

        self.nav_buttons = {}
        for key, label in [
            ("Overview", "01   Overview"),
            ("Prediction", "02   New prediction"),
            ("Evaluation", "03   Compare Model Metrics"),
            ("History", "04   Prediction records"),
        ]:
            btn = tk.Button(
                self.sidebar, text=label, anchor="w", relief="flat",
                bg=SIDEBAR, fg="#C6D1E2", activebackground="#263A5A",
                activeforeground="white", font=("Segoe UI", 10),
                padx=20, pady=13, command=lambda k=key: self.show_page(k)
            )
            btn.pack(fill="x", padx=10, pady=3)
            self.nav_buttons[key] = btn

        tk.Frame(self.sidebar, bg="#34445E", height=1).pack(fill="x", padx=22, pady=(35, 14))
        tk.Label(self.sidebar, text="MACHINE LEARNING PROJECT", bg=SIDEBAR,
                 fg="#AAB8D0", font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=22)
        tk.Label(self.sidebar, text="Python desktop prototype", bg=SIDEBAR,
                 fg="#7185A4", font=("Segoe UI", 8)).pack(anchor="w", padx=22, pady=(5, 0))

        self.main = tk.Frame(self.shell, bg=BG)
        self.main.pack(side="left", fill="both", expand=True)
        self.page_container = tk.Frame(self.main, bg=BG)
        self.page_container.pack(fill="both", expand=True, padx=30, pady=25)

        self.status_var = tk.StringVar(value="Loading dataset and training models...")
        status = tk.Label(self.main, textvariable=self.status_var, anchor="w",
                          bg="#E9EEF7", fg=MUTED, font=("Segoe UI", 9), padx=18, pady=8)
        status.pack(side="bottom", fill="x")

    def _show_loading(self):
        self._clear_page()
        tk.Label(self.page_container, text="Preparing your models",
                 bg=BG, fg=TEXT, font=("Segoe UI", 22, "bold")).pack(anchor="w", pady=(20, 8))
        tk.Label(self.page_container,
                 text="The app is loading calories.csv and training the five final models.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w")
        self.progress = ttk.Progressbar(self.page_container, mode="indeterminate", length=420)
        self.progress.pack(anchor="w", pady=25)
        self.progress.start(12)
        self.loading_label = tk.Label(self.page_container, text="This may take a short while.",
                                      bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.loading_label.pack(anchor="w")

    def _load_and_train(self):
        try:
            if self.dataset_path is None:
                self.root.after(0, self._ask_dataset)
                return

            df = pd.read_csv(self.dataset_path)
            required = {"User_ID", "Gender", "Age", "Height", "Weight",
                        "Duration", "Heart_Rate", "Body_Temp", "Calories"}
            missing = required - set(df.columns)
            if missing:
                raise ValueError("Missing columns in dataset: " + ", ".join(sorted(missing)))
            if df[list(required)].isna().any().any():
                raise ValueError("The dataset contains missing values.")

            df = df.copy()
            df["Gender"] = df["Gender"].map({"female": 0, "male": 1})
            if df["Gender"].isna().any():
                raise ValueError("Gender must contain only 'male' or 'female'.")

            df = df.drop(columns=["User_ID"])
            X = df[FEATURES]
            y = df["Calories"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42
            )

            # Same tuned Decision Tree parameters recorded in DecisionTree.ipynb.
            tree = DecisionTreeRegressor(
                criterion="squared_error",
                max_depth=15,
                min_samples_leaf=2,
                min_samples_split=5,
                random_state=42
            )
            tree.fit(X_train, y_train)

            # Plain Multiple Linear Regression (LinearRegression.ipynb).
            linear_reg = LinearRegression()
            linear_reg.fit(X_train, y_train)

            # Same selected polynomial degree and Ridge alpha from polynomial-LinearRegression.ipynb.
            poly_ridge = Pipeline([
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=0.01)),
            ])
            poly_ridge.fit(X_train, y_train)

            # Reproduces the notebook's selected SVR settings and train-only scaling.
            svr_scaler = StandardScaler()
            X_train_scaled = svr_scaler.fit_transform(X_train)
            svr = SVR(C=100, epsilon=0.01, gamma="scale")
            svr.fit(X_train_scaled, y_train)

            # Same XGBoost GridSearchCV parameter grid used in XGBoost.ipynb.
            xgb_grid = {
                "n_estimators": [200, 400],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 1.0],
            }
            xgb_search = GridSearchCV(
                XGBRegressor(random_state=42),
                param_grid=xgb_grid,
                cv=5,
                scoring="neg_mean_squared_error",
                n_jobs=-1
            )
            xgb_search.fit(X_train, y_train)
            xgb_model = xgb_search.best_estimator_

            models = {
                "Decision Tree": tree,
                "Linear Regression": linear_reg,
                "Polynomial Regression": poly_ridge,
                "SVR": (svr_scaler, svr),
                "XGBoost": xgb_model,
            }

            metrics = {}
            for name, model in models.items():
                if name == "SVR":
                    predictions = model[1].predict(model[0].transform(X_test))
                else:
                    predictions = model.predict(X_test)
                mse = mean_squared_error(y_test, predictions)
                metrics[name] = {
                    "MAE": mean_absolute_error(y_test, predictions),
                    "MSE": mse,
                    "RMSE": float(np.sqrt(mse)),
                    "R²": r2_score(y_test, predictions),
                }
                print(f"\nModel: {name}")
                print("First 5 predictions:", predictions[:5])
                print("MAE:", mean_absolute_error(y_test, predictions))
                print("MSE:", mean_squared_error(y_test, predictions))
                print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
                print("R2:", r2_score(y_test, predictions))

            self.df = df
            self.models = models
            self.metrics = metrics
            self.model_ready = True
            self.root.after(0, self._on_training_complete)
        except Exception as exc:
            self.root.after(0, lambda e=exc: self._show_error(str(e)))

    def _ask_dataset(self):
        self.progress.stop()
        selected = filedialog.askopenfilename(
             title="Select calories.csv",
             initialdir=Path(__file__).resolve().parent.parent / "data",
             filetypes=[("CSV files", "*.csv")]
)
        if not selected:
            self._show_error("No dataset was selected. Close the app and run it again after placing calories.csv in the data folder.")
            return
        self.dataset_path = Path(selected)
        self._show_loading()
        threading.Thread(target=self._load_and_train, daemon=True).start()

    def _on_training_complete(self):
        self.progress.stop()
        self.status_var.set(
            f"Models ready  |  {len(self.df):,} dataset rows  |  "
            f"{int(len(self.df) * 0.8):,} training / {int(len(self.df) * 0.2):,} test"
        )
        self.show_page("Overview")

    def _show_error(self, message):
        self.loading = False
        messagebox.showerror("Could not start the application", message)
        self.status_var.set("Dataset or model setup needs attention.")

    def _clear_page(self):
        for widget in self.page_container.winfo_children():
            widget.destroy()

    def show_page(self, page):
        if not self.model_ready:
            return
        for key, btn in self.nav_buttons.items():
            btn.configure(bg="#263A5A" if key == page else SIDEBAR,
                          fg="white" if key == page else "#C6D1E2")
        self._clear_page()
        if page == "Overview":
            self._build_overview()
        elif page == "Prediction":
            self._build_prediction()
        elif page == "Evaluation":
            self._build_evaluation()
        elif page == "History":
            self._build_history()

    def _header(self, title, subtitle):
        tk.Label(self.page_container, text=title, bg=BG, fg=TEXT,
                 font=("Segoe UI", 23, "bold")).pack(anchor="w")
        tk.Label(self.page_container, text=subtitle, bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).pack(anchor="w", pady=(5, 20))

    def _card(self, parent, title, value, note, accent=ACCENT):
        frame = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground="#E6EAF1")
        tk.Label(frame, text=title.upper(), bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=17, pady=(15, 5))
        tk.Label(frame, text=value, bg=CARD, fg=accent,
                 font=("Segoe UI", 22, "bold")).pack(anchor="w", padx=17)
        tk.Label(frame, text=note, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=17, pady=(3, 15))
        return frame

    def _build_overview(self):
        self._header("Overview", "Summary of the dataset and the trained regression models.")
        best_name = min(self.metrics, key=lambda n: self.metrics[n]["RMSE"])
        cards = tk.Frame(self.page_container, bg=BG)
        cards.pack(fill="x")
        items = [
            ("Dataset records", f"{len(self.df):,}", "Calories dataset"),
            ("Available models", "05", "Final model versions"),
            ("Best test RMSE", f"{self.metrics[best_name]['RMSE']:.4f}", best_name),
            ("Average calories", f"{self.df['Calories'].mean():.1f}", "kcal per session"),
        ]
        for i, (title, value, note) in enumerate(items):
            card = self._card(cards, title, value, note, GREEN if i == 2 else ACCENT)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            cards.grid_columnconfigure(i, weight=1)

        lower = tk.Frame(self.page_container, bg=BG)
        lower.pack(fill="both", expand=True, pady=22)
        left = tk.Frame(lower, bg=CARD, highlightthickness=1, highlightbackground="#E6EAF1")
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        right = tk.Frame(lower, bg=CARD, highlightthickness=1, highlightbackground="#E6EAF1")
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        tk.Label(left, text="Model performance", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=18, pady=(17, 4))
        tk.Label(left, text="Test-set RMSE · lower is better", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=18, pady=(0, 16))
        max_rmse = max(m["RMSE"] for m in self.metrics.values()) or 1
        for name in MODEL_NAMES:
            row = tk.Frame(left, bg=CARD)
            row.pack(fill="x", padx=18, pady=9)
            tk.Label(row, text=name, bg=CARD, fg=TEXT,
                     font=("Segoe UI", 9)).pack(anchor="w")
            bar_bg = tk.Frame(row, bg="#E8EDF5", height=9)
            bar_bg.pack(fill="x", pady=(5, 3))
            bar_bg.pack_propagate(False)
            width = max(2, int(100 * self.metrics[name]["RMSE"] / max_rmse))
            tk.Frame(bar_bg, bg=ACCENT if name != best_name else GREEN,
                     width=width, height=9).pack(side="left")
            tk.Label(row, text=f"{self.metrics[name]['RMSE']:.4f} kcal",
                     bg=CARD, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="e")

        tk.Label(right, text="Dataset snapshot", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=18, pady=(17, 12))
        snapshot = [
            ("Training rows", "12,000"),
            ("Testing rows", "3,000"),
            ("Input features", "7"),
            ("Missing values", str(int(self.df.isna().sum().sum()))),
            ("Gender encoding", "Female = 0 · Male = 1"),
        ]
        for label, value in snapshot:
            line = tk.Frame(right, bg=CARD)
            line.pack(fill="x", padx=18, pady=10)
            tk.Label(line, text=label, bg=CARD, fg=MUTED,
                     font=("Segoe UI", 9)).pack(side="left")
            tk.Label(line, text=value, bg=CARD, fg=TEXT,
                     font=("Segoe UI", 9, "bold")).pack(side="right")

        tk.Label(self.page_container,
                 text="Metrics are calculated by this app using the same 80/20 split and random_state=42.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 3))

    def _build_prediction(self):
        self._header("New prediction", "Enter the exercise measurements, then choose a model.")
        body = tk.Frame(self.page_container, bg=BG)
        body.pack(fill="both", expand=True)

        form = tk.Frame(body, bg=CARD, highlightthickness=1, highlightbackground="#000000")
        form.pack(side="left", fill="both", expand=True, padx=(0, 12))
        result = tk.Frame(body, bg=CARD, highlightthickness=1, highlightbackground="#000000",
                          width=340)
        result.pack(side="left", fill="y", padx=(12, 0))
        result.pack_propagate(False)

        tk.Label(form, text="User and exercise measurements", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=22, pady=(20, 4))
        tk.Label(form, text="Use values within the dataset ranges shown under each field.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=22, pady=(0, 18))

        self.input_vars = {}
        fields = [
            ("Gender", "Male", ["Male", "Female"]),
            ("Age", "25", None),
            ("Height", "178", None),
            ("Weight", "76", None),
            ("Duration", "20", None),
            ("Heart_Rate", "100", None),
            ("Body_Temp", "40.2", None),
        ]
        grid = tk.Frame(form, bg=CARD)
        grid.pack(fill="x", padx=22)
        for i, (name, default, options) in enumerate(fields):
            r, c = divmod(i, 2)
            cell = tk.Frame(grid, bg=CARD)
            cell.grid(row=r, column=c, sticky="ew", padx=(0, 14), pady=8)
            label = "BODY TEMPERATURE (°C)" if name == "Body_Temp" else name.replace("_", " ").upper()
            tk.Label(cell, text=label, bg=CARD, fg=MUTED,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(0, 5))
            var = tk.StringVar(value=default)
            self.input_vars[name] = var
            if options:
                widget = ttk.Combobox(cell, textvariable=var, values=options,
                                      state="readonly", font=("Segoe UI", 10))
            else:
                widget = ttk.Entry(cell, textvariable=var, font=("Segoe UI", 10))
            widget.pack(fill="x", ipady=7)
            if name in RANGES:
                low, high = RANGES[name]
                tk.Label(cell, text=f"Range: {low} – {high}", bg=CARD, fg="#8994A7",
                         font=("Segoe UI", 8)).pack(anchor="w", pady=(3, 0))
        grid.grid_columnconfigure(0, weight=1)
        grid.grid_columnconfigure(1, weight=1)

        tk.Label(form, text="Select model", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=22, pady=(18, 8))
        self.model_var = tk.StringVar(value=MODEL_NAMES[0])
        ttk.Combobox(form, textvariable=self.model_var, values=MODEL_NAMES,
                     state="readonly", font=("Segoe UI", 10)).pack(fill="x", padx=22, ipady=6)

        tk.Button(form, text="Run prediction", command=self._run_prediction,
                   bg=ACCENT, fg="white", activebackground="#244BE0",
                   activeforeground="white", relief="flat", cursor="hand2",
                   font=("Segoe UI", 10, "bold"), padx=22, pady=10).pack(
                         anchor="w", padx=22, pady=22)

        tk.Label(result, text="PREDICTION RESULT", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=22, pady=(22, 15))
        self.result_value = tk.Label(result, text="—", bg=CARD, fg=ACCENT,
                                     font=("Segoe UI", 38, "bold"))
        self.result_value.pack(anchor="w", padx=22)
        tk.Label(result, text="kcal burned", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=24, pady=(0, 20))
        tk.Frame(result, bg="#040404", height=1).pack(fill="x", padx=22, pady=5)
        self.result_model = tk.Label(result, text="Selected model: —", bg=CARD,
                                     fg=TEXT, font=("Segoe UI", 9), wraplength=280, justify="left")
        self.result_model.pack(anchor="w", padx=22, pady=14)
        self.result_status = tk.Label(result, text="Waiting for input", bg="#E9EEF7",
                                      fg=MUTED, font=("Segoe UI", 9), padx=10, pady=7)
        self.result_status.pack(anchor="w", padx=22)

        ttk.Button(result, text="Compare all models", command=self._compare_predictions).pack(
            anchor="w", padx=22, pady=(24, 10)
        )
        self.compare_text = tk.Label(result, text="Enter measurements to compare predictions.",
                                     bg=CARD, fg=MUTED, font=("Segoe UI", 9),
                                     justify="left", wraplength=285)
        self.compare_text.pack(anchor="w", padx=22)

    def _get_input(self):
        values = {}
        for name, var in self.input_vars.items():
            raw = var.get().strip()
            if name == "Gender":
                values[name] = 1 if raw == "Male" else 0
                continue
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"Enter a valid number for {name.replace('_', ' ')}.")
            low, high = RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"{name.replace('_', ' ')} must be between {low} and {high}.")
            values[name] = value
        return pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES), values

    def _predict_one(self, model_name, row):
        model = self.models[model_name]
        if model_name == "SVR":
            return float(model[1].predict(model[0].transform(row))[0])
        return float(model.predict(row)[0])

    def _run_prediction(self):
        try:
            row, values = self._get_input()
            model_name = self.model_var.get()
            prediction = self._predict_one(model_name, row)
            self.result_value.configure(text=f"{prediction:.1f}")
            self.result_model.configure(text=f"Selected model: {model_name}")
            self.result_status.configure(text="Prediction complete", fg=WHITE, bg=GREEN)
            self.history.insert(0, {
                "Gender": "Male" if values["Gender"] == 1 else "Female",
                "Age": values["Age"], "Duration": values["Duration"],
                "Model": model_name, "Predicted Calories": round(prediction, 2)
            })
            self.compare_text.configure(text="Click Compare all models to view all five results.")
        except Exception as exc:
            messagebox.showerror("Check your input", str(exc))

    def _compare_predictions(self):
        try:
            row, _ = self._get_input()
            lines = ["Predictions for the same input (5 models)"]
            for name in MODEL_NAMES:
                value = self._predict_one(name, row)
                lines.append(f"{name}: {value:.1f} kcal")
            self.compare_text.configure(text="\n".join(lines))
        except Exception as exc:
            messagebox.showerror("Check your input", str(exc))


    def _build_evaluation(self):
        # The page is taller than the window, so draw it inside a scrollable frame.
        outer = self.page_container
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        def on_wheel(event):
            if canvas.winfo_exists():
                up = event.num == 4 or event.delta > 0
                canvas.yview_scroll(-3 if up else 3, "units")

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.bind_all(sequence, on_wheel)

        self.page_container = inner
        try:
            self._draw_evaluation()
        finally:
            self.page_container = outer

    def _draw_evaluation(self):
        self._header(
            "Compare Model Metrics",
            "Compare the performance of all five models using the same test dataset."
        )

        # Metric comparison table
        panel = tk.Frame(
            self.page_container,
            bg=CARD,
            highlightthickness=1,
            highlightbackground="#E6EAF1"
        )
        panel.pack(fill="x", pady=(0, 12))

        tk.Label(
            panel,
            text="Performance comparison",
            bg=CARD,
            fg=TEXT,
            font=("Segoe UI", 13, "bold")
        ).pack(anchor="w", padx=18, pady=(14, 4))

        tk.Label(
            panel,
            text="Lower MAE, MSE and RMSE are better. Higher R² is better.",
            bg=CARD,
            fg=MUTED,
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=18, pady=(0, 10))

        columns = ("model", "mae", "mse", "rmse", "r2")

        tree = ttk.Treeview(
            panel,
            columns=columns,
            show="headings",
            height=5
        )

        headings = [
            ("model", "MODEL", 300),
            ("mae", "MAE", 150),
            ("mse", "MSE", 150),
            ("rmse", "RMSE", 150),
            ("r2", "R²", 150)
        ]

        for col, title, width in headings:
            tree.heading(col, text=title)
            tree.column(
                col,
                width=width,
                anchor="w" if col == "model" else "center"
            )

        tree.pack(fill="x", padx=18, pady=(0, 15))

        for name in MODEL_NAMES:
            m = self.metrics[name]

            tree.insert(
                "",
                "end",
                values=(
                    name.strip(),
                    f"{m['MAE']:.8f}",
                    f"{m['MSE']:.8f}",
                    f"{m['RMSE']:.8f}",
                    f"{m['R²']:.8f}"
                )
            )

        # Metric leaders
        winners = [
            ("Lowest MAE", "MAE", min),
            ("Lowest MSE", "MSE", min),
            ("Lowest RMSE", "RMSE", min),
            ("Highest R²", "R²", max)
        ]

        leaders = tk.Frame(self.page_container, bg=BG)
        leaders.pack(fill="x", pady=(0, 12))

        for i, (label, metric, operation) in enumerate(winners):
            winner = operation(
                self.metrics,
                key=lambda name: self.metrics[name][metric]
            )

            value = self.metrics[winner][metric]

            card = self._card(
                leaders,
                label,
                f"{value:.6f}",
                winner.strip(),
                GREEN
            )

            card.grid(
                row=0,
                column=i,
                sticky="nsew",
                padx=(0 if i == 0 else 8, 0)
            )

            leaders.grid_columnconfigure(i, weight=1)

        # Visual comparison
        tk.Label(
            self.page_container,
            text="Visual metric comparison",
            bg=BG,
            fg=TEXT,
            font=("Segoe UI", 13, "bold")
        ).pack(anchor="w", pady=(0, 8))

        charts_container = tk.Frame(self.page_container, bg=BG)
        charts_container.pack(fill="both", expand=True)

        chart_metrics = [
            ("MAE", "Lower is better", min),
            ("MSE", "Lower is better", min),
            ("RMSE", "Lower is better", min),
            ("R²", "Higher is better", max)
        ]

        for index, (metric, description, operation) in enumerate(chart_metrics):

            row, col = divmod(index, 2)

            chart_frame = tk.Frame(
                charts_container,
                bg=CARD,
                highlightthickness=1,
                highlightbackground="#E6EAF1"
            )

            chart_frame.grid(
                row=row,
                column=col,
                sticky="nsew",
                padx=(0, 8) if col == 0 else (8, 0),
                pady=5
            )

            tk.Label(
                chart_frame,
                text=metric,
                bg=CARD,
                fg=TEXT,
                font=("Segoe UI", 11, "bold")
            ).pack(anchor="w", padx=14, pady=(9, 0))

            tk.Label(
                chart_frame,
                text=description,
                bg=CARD,
                fg=MUTED,
                font=("Segoe UI", 8)
            ).pack(anchor="w", padx=14, pady=(0, 5))

            best_name = operation(
                self.metrics,
                key=lambda name: self.metrics[name][metric]
            )

            max_value = max(
                self.metrics[name][metric]
                for name in MODEL_NAMES
            ) or 1

            for name in MODEL_NAMES:

                value = self.metrics[name][metric]

                line = tk.Frame(chart_frame, bg=CARD)
                line.pack(fill="x", padx=14, pady=3)

                tk.Label(
                    line,
                    text=name.strip(),
                    bg=CARD,
                    fg=TEXT,
                    font=("Segoe UI", 8),
                    width=19,
                    anchor="w"
                ).pack(side="left")

                bar_area = tk.Frame(
                    line,
                    bg="#E8EDF5",
                    height=10
                )
                bar_area.pack(
                    side="left",
                    fill="x",
                    expand=True,
                    padx=5
                )
                bar_area.pack_propagate(False)

                bar = tk.Frame(
                    bar_area,
                    bg=GREEN if name == best_name else ACCENT,
                    height=10
                )

                bar_width = int(
                    100 * value / max_value
                )

                bar.place(
                    x=0,
                    y=0,
                    relwidth=value / max_value,
                    height=10
                )

                tk.Label(
                    line,
                    text=f"{value:.5f}",
                    bg=CARD,
                    fg=TEXT,
                    font=("Segoe UI", 8),
                    width=11,
                    anchor="e"
                ).pack(side="right")

        charts_container.grid_columnconfigure(0, weight=1)
        charts_container.grid_columnconfigure(1, weight=1)
        charts_container.grid_rowconfigure(0, weight=1)
        charts_container.grid_rowconfigure(1, weight=1)

        # Training information
        note = (
            "Evaluation setup: 80% training / 20% testing | random_state = 42\n"
            "Decision Tree: depth 15, min_samples_split 5, min_samples_leaf 2\n"
            "Linear Regression: multiple linear regression (sklearn LinearRegression)\n"
            "Polynomial Regression: degree 3 + StandardScaler + Ridge alpha 0.01\n"
            "SVR: C 100, epsilon 0.01, gamma scale\n"
            "XGBoost: GridSearchCV, 5-fold CV\n"
            "All models use the same held-out test dataset."
        )

        tk.Label(
            self.page_container,
            text=note,
            bg=BG,
            fg=MUTED,
            justify="left",
            font=("Segoe UI", 8),
            wraplength=1150
        ).pack(anchor="w", pady=(8, 0))


    def _build_history(self):
        self._header("Prediction records", "Predictions generated during this app session.")
        panel = tk.Frame(self.page_container, bg=CARD, highlightthickness=1,
                         highlightbackground="#E6EAF1")
        panel.pack(fill="both", expand=True)
        top = tk.Frame(panel, bg=CARD)
        top.pack(fill="x", padx=18, pady=16)
        tk.Label(top, text="Recent predictions", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Button(top, text="Export CSV", command=self._export_history).pack(side="right")
        columns = ("gender", "age", "duration", "model", "calories")
        self.history_tree = ttk.Treeview(panel, columns=columns, show="headings")
        for col, title, width in [
            ("gender", "GENDER", 120), ("age", "AGE", 100),
            ("duration", "DURATION (MIN)", 140), ("model", "MODEL", 360),
            ("calories", "PREDICTED CALORIES", 190)
        ]:
            self.history_tree.heading(col, text=title)
            self.history_tree.column(col, width=width, anchor="w")
        self.history_tree.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        self._refresh_history()

    def _refresh_history(self):
        if not hasattr(self, "history_tree"):
            return
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        for item in self.history:
            self.history_tree.insert("", "end", values=(
                item["Gender"], item["Age"], item["Duration"],
                item["Model"], f'{item["Predicted Calories"]:.2f} kcal'
            ))

    def _export_history(self):
        if not self.history:
            messagebox.showinfo("No records", "Generate at least one prediction first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="prediction_records.csv"
        )
        if not path:
            return
        pd.DataFrame(self.history).to_csv(path, index=False)
        messagebox.showinfo("Export complete", f"Records saved to:\n{path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = CaloriePredictorApp(root)
    root.mainloop()