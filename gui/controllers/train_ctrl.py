# gui/controllers/train_ctrl.py
import threading
import pandas as pd
from infrastructure.database.dataset_repository import DatasetRepository
from ml.datasets import TabularDataset
from ml.classic_trainer import ClassicModelsTrainer
from ml.nn_trainer import HybridTrainer, CnnTrainer


class TrainController:
    def __init__(self, view):
        self.view = view

    def _run_in_thread(self, target_func, *args):
        thread = threading.Thread(target=target_func, args=args, daemon=True)
        thread.start()

    def start_training(self, mode: int, start_min: int, end_min: int):
        if start_min > end_min:
            print("[ОШИБКА] Начальная минута не может быть больше конечной!")
            return

        if start_min == end_min:
            print(f"\n[{'=' * 40}]\nСТАРТ ОБУЧЕНИЯ (Mode: {mode}, Минута: {start_min})\n[{'=' * 40}]")
        else:
            print(
                f"\n[{'=' * 40}]\nСТАРТ МАССОВОГО ОБУЧЕНИЯ (Mode: {mode}, Диапазон: {start_min} - {end_min})\n[{'=' * 40}]")

        self._run_in_thread(self._training_batch_task, mode, start_min, end_min)

    def _training_batch_task(self, mode: int, start_min: int, end_min: int):
        """Цикл по диапазону минут"""
        for minute in range(start_min, end_min + 1):
            print(f"\n\n---> ИНИЦИАЛИЗАЦИЯ ОБУЧЕНИЯ ДЛЯ {minute} МИНУТЫ <---")
            try:
                self._train_single_minute(mode, minute)
            except Exception as e:
                print(f"\n[ERROR] Ошибка на {minute} минуте: {str(e)}")
                print("Переход к следующей минуте...")
                continue  # Если одна минута упала, продолжаем следующие!

        print(f"\n[{'=' * 40}]\nПРОЦЕСС ОБУЧЕНИЯ УСПЕШНО ЗАВЕРШЕН!\n[{'=' * 40}]")

    def _train_single_minute(self, mode: int, minute: int):
        """Чистая логика обучения для одной минуты"""
        # === КЛАССИЧЕСКИЕ МОДЕЛИ ===
        if mode in [1, 2, 3, 4]:
            if mode == 1:
                df = DatasetRepository.get_ml_dataset()
                hero_cols = ['r1_hero', 'r2_hero', 'r3_hero', 'r4_hero', 'r5_hero',
                             'd1_hero', 'd2_hero', 'd3_hero', 'd4_hero', 'd5_hero']
                df[hero_cols] = df[hero_cols].astype(str)
                df = pd.get_dummies(df, columns=hero_cols)
                target = df.pop('radiant_win')
                df['radiant_win'] = target
                dataset = TabularDataset(df, "Mode 1: Baseline OHE")

            elif mode == 2:
                df = DatasetRepository.get_dataset_2_advanced(minute)
                dataset = TabularDataset(df, f"Mode 2: Advanced Economy (Min {minute})")

            elif mode == 3:
                df = DatasetRepository.get_dataset_3_advanced(minute)
                dataset = TabularDataset(df, "Mode 3: Honest Synergy & Economy")

            elif mode == 4:
                df = DatasetRepository.get_dataset_4_time_series(limit_minute=minute)
                dataset = TabularDataset(df, f"Mode 4: TimeSeries (Min {minute})")

            print(f"Датасет '{dataset.name}' успешно загружен! Обучаем классику...")
            trainer = ClassicModelsTrainer(dataset, normalize=True)
            trainer.train_all()
            trainer.save_models(sub_dir=f"mode_{mode}/{minute}")
            print(f"[+] Обучение Mode {mode} на {minute} мин. успешно завершено!")

        # === НЕЙРОННЫЕ СЕТИ ===
        elif mode == 5:
            print("Загрузка данных для 1D-CNN (Только золото)...")
            X_ts, y = DatasetRepository.get_dataset_cnn_timeseries(limit_minute=minute)
            cnn_trainer = CnnTrainer(X_ts, y, epochs=50)
            cnn_trainer.train_and_evaluate()
            cnn_trainer.save_model(sub_dir=f"mode_5_cnn/{minute}")

            print("\nЗагрузка данных для HybridNet (Золото + Драфты)...")
            df_tab, X_ts, y = DatasetRepository.get_hybrid_dataset(limit_minute=minute)
            X_tab = TabularDataset(df_tab, "Temp").data

            hybrid_trainer = HybridTrainer(X_tab, X_ts, y, epochs=50)
            hybrid_trainer.train_and_evaluate()
            hybrid_trainer.save_model(sub_dir=f"mode_5_hybrid/{minute}")

            print(f"[+] Обучение Нейросетей на {minute} мин. успешно завершено!")