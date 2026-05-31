# gui/controllers/predict_ctrl.py
import os
import json
import threading
from app_predict import PredictorApp
from infrastructure.opendota_client import OpenDotaClient
from domain.match_processor import MatchProcessor


class PredictController:
    def __init__(self, view):
        self.view = view
        self.api_client = OpenDotaClient()

    def download_match(self, match_id_str: str):
        if not match_id_str.isdigit():
            print("[ОШИБКА] Match ID должен состоять только из цифр!")
            return

        match_id = int(match_id_str)
        print(f"\n[API] Скачивание матча {match_id} с OpenDota...")

        thread = threading.Thread(target=self._download_task, args=(match_id,), daemon=True)
        thread.start()

    def _download_task(self, match_id: int):
        try:
            data = self.api_client.get_match_details(match_id)
            if not data:
                print(f"[ОШИБКА] Не удалось скачать матч {match_id}. Возможно, неверный ID или лимит API.")
                return

            if not data.get('players') or not data['players'][0].get('gold_t'):
                print(f"[ОШИБКА] Матч {match_id} НЕ ЗАПАРШЕН на OpenDota (нет истории золота).")
                return

            processed_data = MatchProcessor.process_match(data)
            if not processed_data:
                print(f"[ОШИБКА] Не удалось определить роли 1-5 позиций для матча {match_id}.")
                return

            os.makedirs("test_matches", exist_ok=True)
            file_path = f"test_matches/{match_id}.json"

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(processed_data, f, indent=4)

            print(f"[УСПЕХ] Матч успешно скачан, обработан и сохранен: {file_path}")
            self.view.on_match_downloaded(file_path)

        except Exception as e:
            print(f"[ОШИБКА СКАЧИВАНИЯ] {str(e)}")

    def start_prediction(self, json_path: str, mode: int, start_min: int, end_min: int, model_name: str):
        if not json_path:
            print("[ОШИБКА] Пожалуйста, выберите JSON файл матча или скачайте его по ID!")
            return
        if start_min > end_min:
            print("[ОШИБКА] Начальная минута не может быть больше конечной!")
            return

        print(f"\n[Инициализация] Mode: {mode}, Range: {start_min}-{end_min} min, Model: {model_name}...")

        thread = threading.Thread(
            target=self._predict_task_batch,
            args=(json_path, mode, start_min, end_min, model_name),
            daemon=True
        )
        thread.start()

    def _predict_task_batch(self, json_path, mode, start_min, end_min, model_name):
        minutes_list = []
        radiant_probs = []
        dire_probs = []

        print(f"\n{'=' * 40}\nРАСЧЕТ ВЕРОЯТНОСТЕЙ ПО МИНУТАМ\n{'=' * 40}")

        for minute in range(start_min, end_min + 1):
            try:
                # Инициализируем предсказатель для конкретной минуты
                app = PredictorApp(mode=mode, minute=minute, model_name=model_name)
                prob_radiant, prob_dire = app.predict(json_path)

                minutes_list.append(minute)
                radiant_probs.append(prob_radiant)
                dire_probs.append(prob_dire)

            except FileNotFoundError:
                print(f"[ПРОПУСК] Отсутствует обученная модель для {minute} минуты.")
            except Exception as e:
                print(f"[ОШИБКА ПРЕДСКАЗАНИЯ НА {minute} МИНУТЕ] {str(e)}")

        if not minutes_list:
            print("[ОШИБКА] Ни одна модель в заданном диапазоне не была найдена. Обучите модели!")
            return

        print(f"\n[УСПЕХ] График вероятностей построен!")
        # Передаем массивы в GUI
        self.view.update_graph(minutes_list, radiant_probs, dire_probs)