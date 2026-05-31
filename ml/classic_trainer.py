
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from config.settings import settings
from ml.datasets import TabularDataset
from ml.metrics import ModelEvaluator

class ClassicModelsTrainer:

    def __init__(self, dataset: TabularDataset, test_size=0.25, normalize=True):
        self.dataset = dataset
        self.scaler = StandardScaler() if normalize else None
        self.best_models = {}

        print(f"Инициализация тренера. Датасет: {dataset.name}")
        print(f"Экземпляров: {dataset.shape[0]} | Признаков: {dataset.shape[1]}")

        # Делим данные, прихватывая массив ID матчей
        self.X_train, self.X_test, self.y_train, self.y_test, self.m_train, self.m_test = train_test_split(
            dataset.data, dataset.target, dataset.match_ids, test_size=test_size, random_state=42
        )

        if self.scaler:
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)

    def get_model_configs(self) -> dict:
        # Возвращает словарь {Имя_Модели: (Объект_модели, Сетка_параметров)}
        return {
            "Logistic Regression": (
                LogisticRegression(class_weight='balanced', max_iter=1000),
                None
            ),
            "KNN": (
                KNeighborsClassifier(),
                {'n_neighbors': list(range(3, 20)), 'metric': ['euclidean', 'manhattan']}
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=42),
                {'n_estimators': [50, 100], 'max_depth': [3, 5, 7]}
            ),
            "XGBoost": (
                XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
                {'n_estimators': [50, 100], 'max_depth': [3, 5], 'learning_rate': [0.05, 0.1]}
            ),
            "CatBoost": (
                CatBoostClassifier(verbose=False),
                {'iterations': [50, 100], 'depth': [4, 6], 'learning_rate': [0.05, 0.1]}
            ),
            "MLP (Perceptron)": (
                MLPClassifier(hidden_layer_sizes=(100, 50), activation='relu', solver='adam', max_iter=500),
                None
            )
        }

    def train_all(self):
        configs = self.get_model_configs()

        print("\nНачинаем обучение моделей...")
        for name, (model, param_grid) in configs.items():
            print(f"[{name}] Приступил к расчету...")

            if param_grid:
                grid = GridSearchCV(model, param_grid, n_jobs=-1, cv=3)
                grid.fit(self.X_train, self.y_train)
                best_model = grid.best_estimator_
            else:
                model.fit(self.X_train, self.y_train)
                best_model = model

            self.best_models[name] = best_model

            preds = best_model.predict(self.X_test)
            metrics = ModelEvaluator.calculate_metrics(self.y_test, preds)
            ModelEvaluator.print_metrics(name, metrics)

    def show_probabilities(self, num_matches=5):
        print(f"\n{'=' * 50}\nПРОГНОЗЫ ДЛЯ {num_matches} МАТЧЕЙ (ТЕСТОВАЯ ВЫБОРКА)\n{'=' * 50}")
        limit = min(num_matches, len(self.X_test))

        for i in range(limit):
            match_id = self.m_test[i]
            actual_winner = "Radiant" if self.y_test[i] == 1 else "Dire"
            print(f"\n[МАТЧ ID: {match_id}] -> Фактический победитель: {actual_winner}")

            for model_name, model in self.best_models.items():
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(self.X_test[i].reshape(1, -1))[0]
                    print(f"  {model_name:<20} | Radiant: {probs[1] * 100:>5.1f}% | Dire: {probs[0] * 100:>5.1f}%")

    def save_models(self, sub_dir: str):
        save_path = os.path.join(settings.ml.model_save_dir, sub_dir)
        os.makedirs(save_path, exist_ok=True)

        if self.scaler:
            joblib.dump(self.scaler, os.path.join(save_path, "scaler.pkl"))
            print(f"[+] Скейлер сохранен в {save_path}")

        for model_name, model in self.best_models.items():
            safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
            file_path = os.path.join(save_path, f"{safe_name}.pkl")

            if model_name == 'CatBoost':
                model.save_model(file_path.replace(".pkl", ".cbm"))
            else:
                joblib.dump(model, file_path)
            print(f"[+] Модель {model_name} сохранена.")