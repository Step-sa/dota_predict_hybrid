# gui/views/predict_view.py
import os
import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.ticker import MaxNLocator

from gui.controllers.predict_ctrl import PredictController


class PredictView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.controller = PredictController(self)
        self.selected_file = ""
        self._setup_ui()

    def _setup_ui(self):
        # --- Секция 1: Загрузка данных матча ---
        file_frame = ttk.LabelFrame(self, text=" 1. Данные матча (JSON) ")
        file_frame.pack(fill=tk.X, padx=10, pady=5)

        row_local = ttk.Frame(file_frame)
        row_local.pack(fill=tk.X, pady=2, padx=5)
        ttk.Button(row_local, text="📁 Выбрать файл", command=self._choose_file, width=15).pack(side=tk.LEFT)
        self.file_label = ttk.Label(row_local, text="Файл не выбран", foreground="gray")
        self.file_label.pack(side=tk.LEFT, padx=10)

        row_api = ttk.Frame(file_frame)
        row_api.pack(fill=tk.X, pady=2, padx=5)
        ttk.Label(row_api, text="Или скачать по ID:").pack(side=tk.LEFT)
        self.match_id_var = tk.StringVar()
        ttk.Entry(row_api, textvariable=self.match_id_var, width=15).pack(side=tk.LEFT, padx=5)
        ttk.Button(row_api, text="⬇ Скачать с OpenDota", command=self._on_download).pack(side=tk.LEFT, padx=5)

        # --- Секция 2: Настройки модели ---
        settings_frame = ttk.LabelFrame(self, text=" 2. Выбор обученной модели и диапазона минут ")
        settings_frame.pack(fill=tk.X, padx=10, pady=5)

        row1 = ttk.Frame(settings_frame)
        row1.pack(fill=tk.X, pady=5, padx=5)

        ttk.Label(row1, text="Mode (1-5):").pack(side=tk.LEFT)
        self.mode_var = tk.IntVar(value=3)
        self.mode_var.trace_add("write", self._on_mode_change)
        ttk.Spinbox(row1, from_=1, to=5, textvariable=self.mode_var, width=3).pack(side=tk.LEFT, padx=5)

        ttk.Label(row1, text="Минуты (От-До):").pack(side=tk.LEFT, padx=(15, 0))
        self.min_start_var = tk.IntVar(value=10)
        ttk.Spinbox(row1, from_=5, to=30, textvariable=self.min_start_var, width=4).pack(side=tk.LEFT, padx=2)
        ttk.Label(row1, text="-").pack(side=tk.LEFT)
        self.min_end_var = tk.IntVar(value=15)
        ttk.Spinbox(row1, from_=5, to=30, textvariable=self.min_end_var, width=4).pack(side=tk.LEFT, padx=2)

        row2 = ttk.Frame(settings_frame)
        row2.pack(fill=tk.X, pady=5, padx=5)

        ttk.Label(row2, text="Алгоритм:").pack(side=tk.LEFT)
        self.model_name_var = tk.StringVar(value="catboost")
        self.classic_models = ["catboost", "logistic_regression", "knn", "random_forest", "xgboost", "mlp_perceptron"]
        self.dl_models = ["hybrid", "1d_cnn"]
        self.combo = ttk.Combobox(row2, textvariable=self.model_name_var, values=self.classic_models, state="readonly",
                                  width=25)
        self.combo.pack(side=tk.LEFT, padx=5)

        # --- Секция 3: Запуск ---
        start_frame = ttk.Frame(self)
        start_frame.pack(fill=tk.X, padx=10, pady=5)
        style = ttk.Style()
        style.configure("Predict.TButton", font=("Helvetica", 10, "bold"))
        ttk.Button(start_frame, text="ПОСТРОИТЬ ГРАФИК ВЕРОЯТНОСТЕЙ", style="Predict.TButton",
                   command=self._on_predict).pack(fill=tk.X, ipady=3)

        # --- Секция 4: График и результаты ---
        self.result_frame = ttk.LabelFrame(self, text=" Результат (по последней предсказанной минуте) ")
        self.result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Прогресс-бары сверху
        bars_frame = ttk.Frame(self.result_frame)
        bars_frame.pack(fill=tk.X, pady=5)

        self.lbl_radiant = ttk.Label(bars_frame, text="Radiant: 0%", font=("Helvetica", 11, "bold"),
                                     foreground="#28a745")
        self.lbl_radiant.pack(anchor=tk.W, padx=10)
        self.prog_radiant = ttk.Progressbar(bars_frame, orient=tk.HORIZONTAL, length=100, mode='determinate')
        self.prog_radiant.pack(fill=tk.X, padx=10, pady=(0, 5))

        self.lbl_dire = ttk.Label(bars_frame, text="Dire: 0%", font=("Helvetica", 11, "bold"), foreground="#dc3545")
        self.lbl_dire.pack(anchor=tk.W, padx=10)
        self.prog_dire = ttk.Progressbar(bars_frame, orient=tk.HORIZONTAL, length=100, mode='determinate')
        self.prog_dire.pack(fill=tk.X, padx=10, pady=(0, 5))

        # Холст Matplotlib снизу
        self.fig = Figure(figsize=(6, 3), dpi=100)
        # Делаем темный фон фигуры
        self.fig.patch.set_facecolor('#1a1a1a')

        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.result_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self._init_empty_plot()

    def _apply_dark_theme(self):
        """Применяет темную дотерскую тему к графику"""
        self.ax.set_facecolor('#1a1a1a')
        self.ax.tick_params(colors='white')
        self.ax.xaxis.label.set_color('white')
        self.ax.title.set_color('white')
        for spine in self.ax.spines.values():
            spine.set_edgecolor('#404040')

    def _init_empty_plot(self):
        self.ax.clear()
        self._apply_dark_theme()

        self.ax.set_ylim(-50, 50)
        self.ax.axhline(0, color='gray', linestyle='-', alpha=0.8, linewidth=1.5)

        # Подписи оси Y
        self.ax.set_yticks([-50, -25, 0, 25, 50])
        self.ax.set_yticklabels(['100% Dire', '75% Dire', '50 / 50', '75% Radiant', '100% Radiant'])

        self.ax.set_xlabel("Минута матча")
        self.ax.set_title("Преимущество (Win Probability)")
        self.canvas.draw()

    def _on_mode_change(self, *args):
        try:
            mode = self.mode_var.get()
            if mode == 5:
                self.combo['values'] = self.dl_models
                self.model_name_var.set("hybrid")
            else:
                self.combo['values'] = self.classic_models
                if self.model_name_var.get() not in self.classic_models:
                    self.model_name_var.set("catboost")
        except tk.TclError:
            pass

    def _choose_file(self):
        file_path = filedialog.askopenfilename(title="Выберите JSON", filetypes=[("JSON files", "*.json")])
        if file_path:
            self.selected_file = file_path
            self.file_label.config(text="..." + file_path[-40:] if len(file_path) > 40 else file_path,
                                   foreground="black")

    def _on_download(self):
        match_id = self.match_id_var.get().strip()
        self.controller.download_match(match_id)

    def on_match_downloaded(self, file_path: str):
        self.after(0, self._set_downloaded_file, file_path)

    def _set_downloaded_file(self, file_path: str):
        self.selected_file = file_path
        self.file_label.config(text=f"Успешно скачан: {os.path.basename(file_path)}", foreground="#008800")

    def _on_predict(self):
        mode = self.mode_var.get()
        start_min = self.min_start_var.get()
        end_min = self.min_end_var.get()
        model_name = self.model_name_var.get()
        self.controller.start_prediction(self.selected_file, mode, start_min, end_min, model_name)

    def update_graph(self, minutes: list, radiant_probs: list, dire_probs: list):
        self.after(0, self._draw_graph, minutes, radiant_probs, dire_probs)

    def _draw_graph(self, minutes, r_probs, d_probs):
        # 1. Обновляем текст и бары (оставляем как есть, для последней минуты)
        if r_probs and d_probs:
            last_r, last_d = r_probs[-1], d_probs[-1]
            self.lbl_radiant.config(text=f"Свет (Radiant): {last_r:.1f}%")
            self.prog_radiant['value'] = last_r
            self.lbl_dire.config(text=f"Тьма (Dire): {last_d:.1f}%")
            self.prog_dire['value'] = last_d

        # 2. Подготовка данных для графика
        # Вычитаем 50, чтобы центрировать график вокруг нуля
        advantages = np.array([r - 50 for r in r_probs])
        min_arr = np.array(minutes)

        self.ax.clear()
        self._apply_dark_theme()

        # 3. Рисуем саму линию (Ярко зеленая, как у доты)
        self.ax.plot(min_arr, advantages, color='#93c47d', linewidth=2.5, marker='o', markersize=4)

        # 4. Заливка цветом (Fill between)
        # Если значение больше нуля - заливаем зеленым, если меньше - красным
        self.ax.fill_between(min_arr, 0, advantages, where=(advantages >= 0),
                             interpolate=True, color='#28a745', alpha=0.4)

        self.ax.fill_between(min_arr, 0, advantages, where=(advantages <= 0),
                             interpolate=True, color='#dc3545', alpha=0.4)

        # 5. Настройка сетки и осей
        self.ax.set_ylim(-50, 50)
        self.ax.axhline(0, color='white', linestyle='-', linewidth=1.2, alpha=0.5)  # Линия 50/50

        self.ax.set_yticks([-50, -25, 0, 25, 50])
        self.ax.set_yticklabels(['100% Dire', '75% Dire', '50 / 50', '75% Radiant', '100% Radiant'])

        self.ax.set_xlabel("Минута матча")
        self.ax.set_title("Динамика преимущества (Win Probability)")

        self.ax.grid(True, color='#404040', linestyle='--', alpha=0.5)
        self.ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        self.canvas.draw()