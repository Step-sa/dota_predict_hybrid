# gui/app.py
import tkinter as tk
#вот эту хрень заменить
from tkinter import ttk
import sys

from gui.base_ui import ThreadSafeConsole
from gui.views.data_view import DataView
from gui.views.train_view import TrainView
from gui.views.predict_view import PredictView


class DotaMLApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dota 2 ML Framework")
        self.geometry("900x750")
        self.configure(padx=10, pady=10)

        self._setup_ui()
        self._setup_logger()

    def _setup_ui(self):
        # 1. Создаем PanedWindow (разделитель, который можно двигать вверх/вниз)
        self.paned_window = ttk.PanedWindow(self, orient=tk.VERTICAL)
        self.paned_window.pack(fill=tk.BOTH, expand=True)

        # 2. --- ВЕРХНЯЯ ЧАСТЬ (Вкладки) ---
        self.notebook = ttk.Notebook(self.paned_window)
        # weight=3 означает, что при расширении окна вкладки заберут 75% свободного места
        self.paned_window.add(self.notebook, weight=3)

        # Инициализация страниц
        self.data_tab = DataView(self.notebook)
        self.train_tab = TrainView(self.notebook)
        self.predict_tab = PredictView(self.notebook)

        # Добавление страниц во вкладки
        self.notebook.add(self.data_tab, text=" 1. Сбор данных ")
        self.notebook.add(self.train_tab, text=" 2. Обучение ")
        self.notebook.add(self.predict_tab, text=" 3. Предсказание ")

        # 3. --- НИЖНЯЯ ЧАСТЬ (Консоль) ---
        log_frame = ttk.LabelFrame(self.paned_window, text=" Терминал (Логи) ")
        # weight=1 означает, что консоль заберет 25% места по умолчанию
        self.paned_window.add(log_frame, weight=1)

        # Текстовое поле (Уменьшил базовую высоту до 8, чтобы не съедало место)
        self.console_text = tk.Text(
            log_frame, height=8, state=tk.NORMAL,
            bg="#1e1e1e", fg="#00ff00", font=("Monospace", 10)
        )
        self.console_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Скроллбар
        scrollbar = ttk.Scrollbar(log_frame, command=self.console_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
        self.console_text.config(yscrollcommand=scrollbar.set)

    def _setup_logger(self):
        # Подменяем стандартный вывод Python (print) на наш компонент
        self.logger = ThreadSafeConsole(self.console_text)
        sys.stdout = self.logger

        print("Добро пожаловать в Dota 2 ML Framework!")
        print("Инициализация графического интерфейса успешно завершена.")