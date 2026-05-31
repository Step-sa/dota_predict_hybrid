# app_predict.py
import os
import json
import joblib
import pandas as pd
import numpy as np
import torch
from catboost import CatBoostClassifier

from config.settings import settings
from infrastructure.database.repository import DictionaryRepository
from domain.feature_engineer import DotaFeatureEngineer
from ml.models.neural_nets import DotaCNN, DotaHybridNet


class PredictorApp:
    def __init__(self, mode=3, minute=15, model_name="catboost"):
        self.mode = mode
        self.minute = minute
        self.model_name = model_name.lower()

        if self.mode == 5:
            if self.model_name == "1d_cnn":
                self.model_dir = os.path.join(settings.ml.model_save_dir, f"mode_5_cnn/{minute}")
            else:
                self.model_dir = os.path.join(settings.ml.model_save_dir, f"mode_5_hybrid/{minute}")
        else:
            self.model_dir = os.path.join(settings.ml.model_save_dir, f"mode_{mode}/{minute}")

        if self.mode == 5:
            with open(os.path.join(self.model_dir, "meta.json"), "r") as f:
                self.max_gold = json.load(f)["max_gold"]

            # Скейлер для таблиц нужен только гибридной сети
            if self.model_name == "hybrid":
                self.scaler = joblib.load(os.path.join(self.model_dir, "tabular_scaler.pkl"))
        else:
            self.scaler = joblib.load(os.path.join(self.model_dir, "scaler.pkl"))
            if self.model_name == "catboost":
                self.model = CatBoostClassifier()
                self.model.load_model(os.path.join(self.model_dir, "catboost.cbm"))
            else:
                self.model = joblib.load(os.path.join(self.model_dir, f"{self.model_name}.pkl"))

        meta_dict = DictionaryRepository.load_meta_dict()
        mu_dict = DictionaryRepository.load_matchup_dict()
        syn_dict = DictionaryRepository.load_synergy_dict()
        self.engineer = DotaFeatureEngineer(meta_dict, mu_dict, syn_dict)

    def extract_features_from_json(self, json_path: str) -> pd.DataFrame:
        with open(json_path, 'r', encoding='utf-8') as f:
            match_data = json.load(f)

        match_dict = {}
        heroes_by_team = {'Radiant': [], 'Dire': []}

        for p in match_data['players']:
            team = p['team']
            pos = p['assigned_role']
            h_id = p['hero_id']
            prefix = f"{team}_{pos}"

            heroes_by_team[team].append(h_id)

            gold_array = p.get('gold_t', [])
            gold_idx = min(self.minute, len(gold_array) - 1)
            gold_curr = gold_array[gold_idx] if gold_array else 0

            match_dict[f'win_rate_{prefix}'] = self.engineer.meta_dict.get(h_id, {}).get('win_rate', 0.5)
            match_dict[f'pick_rate_{prefix}'] = self.engineer.meta_dict.get(h_id, {}).get('pick_rate', 0)

            match_dict[f'gold_curr_{prefix}'] = gold_curr
            match_dict[f'hero_id_{prefix}'] = h_id

            if self.mode in [3, 5]:
                match_dict[f'base_wr_{prefix}'] = match_dict[f'win_rate_{prefix}']
                del match_dict[f'win_rate_{prefix}']
                match_dict[f'avg_win_duration_{prefix}'] = self.engineer.meta_dict.get(h_id, {}).get('avg_win_duration',
                                                                                                     2000.0)

        for team in ['Radiant', 'Dire']:
            opp_team = 'Dire' if team == 'Radiant' else 'Radiant'

            if self.mode == 2:
                team_gold = sum([match_dict[f'gold_curr_{team}_{pos}'] for pos in range(1, 6)])
                match_dict[f'total_gold_curr_{team}'] = team_gold

            if self.mode in [3, 5]:
                match_dict[f'team_synergy_{team}'] = self.engineer.calc_team_synergy(heroes_by_team[team],
                                                                                     apply_loo=False)

            for pos in range(1, 6):
                my_gold = match_dict[f'gold_curr_{team}_{pos}']
                opp_gold = match_dict[f'gold_curr_{opp_team}_{pos}']

                match_dict[f'ratio_curr_{team}_{pos}'] = self.engineer.calc_gold_ratio(my_gold, opp_gold)

                if self.mode in [3, 5]:
                    my_hero = match_dict[f'hero_id_{team}_{pos}']
                    match_dict[f'mu_score_{team}_{pos}'] = self.engineer.calc_matchup_score(my_hero,
                                                                                            heroes_by_team[opp_team])

        keys_to_delete = [k for k in match_dict.keys() if 'hero_id_' in k or 'gold_curr_' in k]
        for k in keys_to_delete:
            del match_dict[k]

        df = pd.DataFrame([match_dict])

        df = df.reindex(sorted(df.columns), axis=1)
        return df

    def extract_ts_features_from_json(self, json_path: str) -> np.ndarray:
        with open(json_path, 'r', encoding='utf-8') as f:
            match_data = json.load(f)

        # Матрица (Batch=1, SeqLen=minute, Features=10 игроков)
        X_ts = np.zeros((1, self.minute, 10))

        for p in match_data['players']:
            team = p['team']
            role = p.get('assigned_role', 1)
            col_idx = (role - 1) if team == 'Radiant' else (role - 1 + 5)

            gold_array = p.get('gold_t', [])
            hist_len = min(self.minute, len(gold_array))
            X_ts[0, :hist_len, col_idx] = gold_array[:hist_len]

        return X_ts

    def predict(self, json_path: str):
        if self.mode == 5:
            X_ts = self.extract_ts_features_from_json(json_path)
            X_ts = X_ts / self.max_gold
            t_ts = torch.FloatTensor(X_ts)

            if self.model_name == "1d_cnn":
                print("[DL] Инициализация 1D-CNN (Только экономика)...")
                model = DotaCNN(sequence_length=self.minute, num_features=10)
                model.load_state_dict(torch.load(os.path.join(self.model_dir, "cnn_net.pth")))
                model.eval()
                with torch.no_grad():
                    pred = model(t_ts).item()

            elif self.model_name == "hybrid":
                print("[DL] Инициализация HybridNet (Экономика + Драфты)...")
                df_features = self.extract_features_from_json(json_path)
                X_scaled_tab = self.scaler.transform(df_features.values)
                t_tab = torch.FloatTensor(X_scaled_tab)

                model = DotaHybridNet(seq_len=self.minute, ts_features=10, tab_features=X_scaled_tab.shape[1])
                model.load_state_dict(torch.load(os.path.join(self.model_dir, "hybrid_net.pth")))
                model.eval()
                with torch.no_grad():
                    pred = model(t_ts, t_tab).item()

            prob_radiant = pred * 100
            prob_dire = (1 - pred) * 100

        else:
            df_features = self.extract_features_from_json(json_path)
            X_scaled_tab = self.scaler.transform(df_features.values)
            probs = self.model.predict_proba(X_scaled_tab)[0]
            class_map = {cls: idx for idx, cls in enumerate(self.model.classes_)}
            prob_radiant = probs[class_map.get(1)] * 100
            prob_dire = probs[class_map.get(0)] * 100

        print(f"\n[РЕЗУЛЬТАТ ПРЕДСКАЗАНИЯ]")
        print(f"Победа Света (Radiant): {prob_radiant:.1f}%")
        print(f"Победа Тьмы (Dire):    {prob_dire:.1f}%")

        return prob_radiant, prob_dire