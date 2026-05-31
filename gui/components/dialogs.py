# gui/components/dialogs.py
import tkinter as tk
from tkinter import ttk, messagebox


class CriticalConfirmDialog:
    """Защищенный диалог для критических операций с БД."""

    @staticmethod
    def ask_confirmation(parent, title: str, message: str, confirm_word: str = "DELETE") -> bool:
        dialog = tk.Toplevel(parent)
        dialog.title(title)
        dialog.geometry("380x150")
        dialog.transient(parent)  # Привязываем к главному окну
        dialog.grab_set()  # Блокируем главное окно, пока открыт диалог

        ttk.Label(dialog, text=message, wraplength=350, justify=tk.CENTER).pack(pady=10)

        entry_var = tk.StringVar()
        entry = ttk.Entry(dialog, textvariable=entry_var)
        entry.pack(pady=5)
        entry.focus()

        result = [False]  # Мутабельный список для извлечения результата из callback'а

        def on_confirm():
            if entry_var.get() == confirm_word:
                result[0] = True
                dialog.destroy()
            else:
                messagebox.showerror("Ошибка", f"Нужно ввести: {confirm_word}", parent=dialog)

        ttk.Button(dialog, text="Подтвердить удаление", command=on_confirm).pack(pady=5)

        parent.wait_window(dialog)  # Ждем закрытия диалога
        return result[0]