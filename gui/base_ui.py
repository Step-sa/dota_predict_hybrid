# gui/base_ui.py
import sys
import queue
import tkinter as tk


class ThreadSafeConsole:
    """Перехватывает print() и безопасно выводит их в Tkinter Text виджет из любого потока."""

    def __init__(self, text_widget):
        self.text_widget = text_widget
        self.log_queue = queue.Queue()
        self.update_gui_process()

    def write(self, message):
        # Игнорируем пустые переносы, чтобы консоль не была слишком "дырявой"
        if message != '\n':
            self.log_queue.put(message)

    def flush(self):
        pass  # Требуется для совместимости с sys.stdout

    def update_gui_process(self):
        """Рекурсивно проверяет очередь сообщений в главном потоке GUI"""
        while not self.log_queue.empty():
            msg = self.log_queue.get()
            self.text_widget.insert(tk.END, msg + '\n')
            self.text_widget.see(tk.END)  # Автоскролл вниз

        # Планируем следующую проверку через 100 мс (не блокирует интерфейс)
        self.text_widget.after(100, self.update_gui_process)