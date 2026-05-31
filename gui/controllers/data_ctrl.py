# gui/controllers/data_ctrl.py
import threading
from infrastructure.database.setup import DatabaseSetup
from services.data_ingestion import DataIngestionService
from gui.components.dialogs import CriticalConfirmDialog


class DataController:
    """Контроллер для связи View (интерфейса) и сервисов сбора данных."""

    def __init__(self, parent_view):
        self.view = parent_view
        self.service = DataIngestionService()

    def _run_in_thread(self, target_func, *args):
        """ШАГ 2: Универсальный метод для запуска тяжелых задач без фриза UI."""
        thread = threading.Thread(target=target_func, args=args, daemon=True)
        thread.start()

    def reset_database(self):
        # 1. Спрашиваем подтверждение (блокирует интерфейс, это нормально)
        is_confirmed = CriticalConfirmDialog.ask_confirmation(
            self.view,
            "Сброс таблиц БД",
            "ВНИМАНИЕ! Это удалит все матчи и синергии.\nВведите слово 'DELETE' для подтверждения:"
        )

        # 2. Если подтвердили - запускаем удаление в фоне!
        if is_confirmed:
            print("\n[DB] Начат сброс базы данных...")
            self._run_in_thread(self._db_reset_task)
        else:
            print("\n[DB] Операция сброса отменена пользователем.")

    def _db_reset_task(self):
        DatabaseSetup.reset_heroes_table()
        DatabaseSetup.reset_matches_tables()
        DatabaseSetup.reset_matchups_table()
        DatabaseSetup.reset_synergy_table()
        print("[DB] Все таблицы успешно пересозданы! База чиста.")

    def update_heroes(self):
        print("\n[API] Запуск обновления героев и матчапов...")
        self._run_in_thread(self._update_heroes_task)

    def _update_heroes_task(self):
        self.service.update_hero_metadata()
        # Если хочешь качать матчапы по API, раскомментируй строку ниже:
        # self.service.update_all_matchups()
        print("[API] Обновление героев завершено.")

    def collect_matches(self, n_matches: int, less_than_match_id: str):
        # Превращаем пустую строку в None, иначе конвертируем в int
        less_id = int(less_than_match_id) if less_than_match_id.strip() else None

        print(f"\n[API] Старт сбора матчей (Цель: {n_matches}, Start ID: {less_id})...")
        self._run_in_thread(self.service.collect_matches, n_matches, less_id)

    def stop_collection(self):
        """Мягкая остановка парсинга"""
        self.service.is_running = False
        print("\n[!] Отправлен сигнал остановки. Процесс завершится после обработки текущего матча...")

    def calculate_synergy(self):
        print("\n[DB] Старт расчета синергии и темпа по локальной БД...")
        self._run_in_thread(self._calc_synergy_task)

    def _calc_synergy_task(self):
        DatabaseSetup.calculate_heroes_tempo()
        DatabaseSetup.calculate_and_store_synergy(alpha=5)
        DatabaseSetup.calculate_and_store_matchups(alpha=5)
        print("[DB] Расчеты завершены.")