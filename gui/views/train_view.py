# gui/views/train_view.py
import tkinter as tk
from tkinter import ttk
from gui.controllers.train_ctrl import TrainController


class TrainView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.controller = TrainController(self)
        self._setup_ui()

    def _setup_ui(self):
        # --- Секция 1: Выбор режима (Mode) ---
        mode_frame = ttk.LabelFrame(self, text=" 1. Выберите режим (Датасет) ")
        mode_frame.pack(fill=tk.X, padx=10, pady=10)

        self.mode_var = tk.IntVar(value=3)  # По умолчанию Mode 3

        modes = [
            (1, "Mode 1: Baseline OHE (Только герои, без экономики)"),
            (2, "Mode 2: Advanced Economy (Сырое золото на 15 мин)"),
            (3, "Mode 3: Honest Synergy & Economy (Умные фичи + LOO-Сглаживание) - РЕКОМЕНДОВАНО"),
            (4, "Mode 4: TimeSeries Плоский (Динамика золота в таблице)"),
            (5, "Mode 5: PyTorch Deep Learning (1D-CNN и HybridNet)")
        ]

        for val, text in modes:
            ttk.Radiobutton(mode_frame, text=text, variable=self.mode_var,
                            value=val).pack(anchor=tk.W, padx=10, pady=5)

        # --- Секция 2: Настройки ---
        settings_frame = ttk.LabelFrame(self, text=" 2. Параметры времени ")
        settings_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(settings_frame, text="От минуты:").pack(side=tk.LEFT, padx=(10, 5), pady=10)
        self.min_start_var = tk.IntVar(value=10)
        ttk.Spinbox(settings_frame, from_=1, to=50, increment=1,
                    textvariable=self.min_start_var, width=5).pack(side=tk.LEFT)

        ttk.Label(settings_frame, text="До (включительно):").pack(side=tk.LEFT, padx=(20, 5))
        self.min_end_var = tk.IntVar(value=15)
        ttk.Spinbox(settings_frame, from_=1, to=50, increment=1,
                    textvariable=self.min_end_var, width=5).pack(side=tk.LEFT)

        ttk.Label(settings_frame, text="(Если нужна одна минута, поставьте одинаковые числа)",
                  foreground="gray").pack(side=tk.LEFT, padx=15)

        # --- Секция 3: Запуск ---
        start_frame = ttk.Frame(self)
        start_frame.pack(fill=tk.X, padx=10, pady=15)

        style = ttk.Style()
        style.configure("Start.TButton", font=("Helvetica", 10, "bold"))

        ttk.Button(start_frame, text="🚀 ЗАПУСТИТЬ ОБУЧЕНИЕ МОДЕЛЕЙ", style="Start.TButton",
                   command=self._on_start_training).pack(fill=tk.X, ipady=5)

    def _on_start_training(self):
        mode = self.mode_var.get()
        start_min = self.min_start_var.get()
        end_min = self.min_end_var.get()
        self.controller.start_training(mode, start_min, end_min)