# gui/views/data_view.py
import tkinter as tk
from tkinter import ttk
from gui.controllers.data_ctrl import DataController


class DataView(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.controller = DataController(self)
        self._setup_ui()

    def _setup_ui(self):
        # --- Секция 1: Работа с API ---
        api_frame = ttk.LabelFrame(self, text=" Сбор данных (OpenDota API) ")
        api_frame.pack(fill=tk.X, padx=10, pady=10)

        # 1. Обновление героев
        ttk.Button(api_frame, text="1. Обновить героев",
                   command=self.controller.update_heroes).pack(pady=5, padx=10, fill=tk.X)

        # 2. Сбор матчей (Обновленный блок)
        match_frame = ttk.LabelFrame(api_frame, text=" Парсер матчей ")
        match_frame.pack(fill=tk.X, padx=10, pady=5)

        # Строка ввода параметров
        row_params = ttk.Frame(match_frame)
        row_params.pack(fill=tk.X, pady=5, padx=5)

        ttk.Label(row_params, text="Кол-во:").pack(side=tk.LEFT)
        self.match_count_var = tk.IntVar(value=100)
        ttk.Spinbox(row_params, from_=10, to=10000, increment=10,
                    textvariable=self.match_count_var, width=8).pack(side=tk.LEFT, padx=5)

        ttk.Label(row_params, text="Less Than ID (Опционально):").pack(side=tk.LEFT, padx=(10, 2))
        self.less_id_var = tk.StringVar()
        ttk.Entry(row_params, textvariable=self.less_id_var, width=15).pack(side=tk.LEFT, padx=5)

        # Строка кнопок (Старт / Стоп)
        row_buttons = ttk.Frame(match_frame)
        row_buttons.pack(fill=tk.X, pady=5, padx=5)

        ttk.Button(row_buttons, text="▶ Начать сбор",
                   command=self._on_start_collect).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        ttk.Button(row_buttons, text="⏹ Остановить сбор",
                   command=self.controller.stop_collection).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))

        # --- Секция 2: Внутренние расчеты БД ---
        db_frame = ttk.LabelFrame(self, text=" Обработка локальной БД ")
        db_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Button(db_frame, text="3. Рассчитать синергию, матчапы, и темп",
                   command=self.controller.calculate_synergy).pack(pady=5, padx=10, fill=tk.X)

        # --- Секция 3: Опасная зона ---
        danger_frame = ttk.LabelFrame(self, text=" Опасная зона ")
        danger_frame.pack(fill=tk.X, padx=10, pady=10)

        style = ttk.Style()
        style.configure("Danger.TButton", foreground="red", font=("Helvetica", 9, "bold"))

        ttk.Button(danger_frame, text="Полный сброс таблиц базы данных",
                   style="Danger.TButton",
                   command=self.controller.reset_database).pack(pady=10, padx=10, fill=tk.X)

    def _on_start_collect(self):
        """Извлекает данные из полей и передает в контроллер"""
        n = self.match_count_var.get()
        less_id = self.less_id_var.get()
        self.controller.collect_matches(n, less_id)