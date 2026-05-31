import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from infrastructure.database.connection import db_connection
from infrastructure.database.repository import DictionaryRepository
from domain.feature_engineer import DotaFeatureEngineer


class DatasetRepository:
    # Датасет 1
    @staticmethod
    def get_ml_dataset() -> pd.DataFrame:
        query = """
                    SELECT 
                        m.match_id,
                        MAX(CASE WHEN mp.team = 'Radiant' AND mp.assigned_role = 1 THEN mp.hero_id END) AS r1_hero,
                        MAX(CASE WHEN mp.team = 'Radiant' AND mp.assigned_role = 2 THEN mp.hero_id END) AS r2_hero,
                        MAX(CASE WHEN mp.team = 'Radiant' AND mp.assigned_role = 3 THEN mp.hero_id END) AS r3_hero,
                        MAX(CASE WHEN mp.team = 'Radiant' AND mp.assigned_role = 4 THEN mp.hero_id END) AS r4_hero,
                        MAX(CASE WHEN mp.team = 'Radiant' AND mp.assigned_role = 5 THEN mp.hero_id END) AS r5_hero,

                        MAX(CASE WHEN mp.team = 'Dire' AND mp.assigned_role = 1 THEN mp.hero_id END) AS d1_hero,
                        MAX(CASE WHEN mp.team = 'Dire' AND mp.assigned_role = 2 THEN mp.hero_id END) AS d2_hero,
                        MAX(CASE WHEN mp.team = 'Dire' AND mp.assigned_role = 3 THEN mp.hero_id END) AS d3_hero,
                        MAX(CASE WHEN mp.team = 'Dire' AND mp.assigned_role = 4 THEN mp.hero_id END) AS d4_hero,
                        MAX(CASE WHEN mp.team = 'Dire' AND mp.assigned_role = 5 THEN mp.hero_id END) AS d5_hero,

                        m.radiant_win
                    FROM matches m
                    JOIN match_players mp ON m.match_id = mp.match_id
                    GROUP BY m.match_id, m.radiant_win
                    ORDER BY m.match_id;
                """
        return pd.read_sql(query, db_connection.connect())

    # Датасет 2
    @staticmethod
    def get_dataset_2_advanced(minute: int = 15) -> pd.DataFrame:
        sql_idx = minute + 1
        query = f"""
                        SELECT 
                            m.match_id,
                            m.radiant_win,
                            mp.team,
                            mp.assigned_role,
                            h.win_rate,
                            h.pick_rate,
                            mp.gold_t[{sql_idx}] AS gold_curr
                        FROM matches m
                        JOIN match_players mp ON m.match_id = mp.match_id
                        JOIN heroes h ON mp.hero_id = h.id
                        WHERE array_length(mp.gold_t, 1) >= {sql_idx};
                    """

        df = pd.read_sql(query, db_connection.connect())

        df['player_key'] = df['team'] + '_' + df['assigned_role'].astype(str)
        pivot_df = df.pivot(index=['match_id', 'radiant_win'],
                            columns='player_key',
                            values=['win_rate', 'pick_rate', 'gold_curr'])

        pivot_df.columns = [f'{col[0]}_{col[1]}' for col in pivot_df.columns]
        pivot_df.reset_index(inplace=True)

        # Относительный перевес золота
        for team in ['Radiant', 'Dire']:
            opp_team = 'Dire' if team == 'Radiant' else 'Radiant'

            # Общее золото команды на выбранной минуте
            team_cols = [f'gold_curr_{team}_{pos}' for pos in range(1, 6)]
            pivot_df[f'total_gold_curr_{team}'] = pivot_df[team_cols].sum(axis=1)

            for pos in range(1, 6):
                my_gold = pivot_df[f'gold_curr_{team}_{pos}']
                opp_gold = pivot_df[f'gold_curr_{opp_team}_{pos}']

                pivot_df[f'ratio_curr_{team}_{pos}'] = my_gold / (my_gold + opp_gold + 1e-9)

        cols_to_drop = [c for c in pivot_df.columns if 'gold_curr_' in c]
        pivot_df.drop(columns=cols_to_drop, inplace=True)

        target = pivot_df.pop('radiant_win')
        pivot_df['radiant_win'] = target

        return pivot_df

    # Датасет 3
    @staticmethod
    def get_dataset_3_advanced(minute=15) -> pd.DataFrame:
        meta_dict = DictionaryRepository.load_meta_dict()
        mu_dict = DictionaryRepository.load_matchup_dict()
        syn_dict = DictionaryRepository.load_synergy_dict()

        engineer = DotaFeatureEngineer(meta_dict, mu_dict, syn_dict)

        sql_idx = minute + 1
        query = f"""
                    SELECT m.match_id, m.radiant_win, mp.team, mp.assigned_role, mp.hero_id,
                           h.win_rate as base_wr, h.pick_rate, COALESCE(h.avg_win_duration, 2000.0) as avg_win_duration, 
                           mp.gold_t[{sql_idx}] AS gold_curr
                    FROM matches m
                    JOIN match_players mp ON m.match_id = mp.match_id 
                    JOIN heroes h ON mp.hero_id = h.id
                    WHERE array_length(mp.gold_t, 1) >= {sql_idx};
                """
        df = pd.read_sql(query, db_connection.connect())

        df['player_key'] = df['team'] + '_' + df['assigned_role'].astype(str)

        pivot_df = df.pivot(
            index=['match_id', 'radiant_win'],
            columns='player_key',
            values=['hero_id', 'base_wr', 'pick_rate', 'avg_win_duration', 'gold_curr']
        )

        pivot_df.columns = [f'{col[0]}_{col[1]}' for col in pivot_df.columns]
        pivot_df.reset_index(inplace=True)

        for team in ['Radiant', 'Dire']:
            opp_team = 'Dire' if team == 'Radiant' else 'Radiant'

            # Матчапы
            for pos in range(1, 6):
                pivot_df[f'mu_score_{team}_{pos}'] = pivot_df.apply(
                    lambda row: engineer.calc_matchup_score(
                        row[f'hero_id_{team}_{pos}'],
                        [row[f'hero_id_{opp_team}_{i}'] for i in range(1, 6)],
                        is_win=1 if (team == 'Radiant' and row['radiant_win']) or (
                                    team == 'Dire' and not row['radiant_win']) else 0,
                        apply_loo=True
                    ), axis=1
                )

            # Синергия
            pivot_df[f'team_synergy_{team}'] = pivot_df.apply(
                lambda row: engineer.calc_team_synergy(
                    [row[f'hero_id_{team}_{i}'] for i in range(1, 6)],
                    is_win=1 if (team == 'Radiant' and row['radiant_win']) or (
                                team == 'Dire' and not row['radiant_win']) else 0,
                    apply_loo=True
                ), axis=1
            )

            # Экономика
            for pos in range(1, 6):
                pivot_df[f'ratio_curr_{team}_{pos}'] = pivot_df.apply(
                    lambda row: engineer.calc_gold_ratio(
                        row[f'gold_curr_{team}_{pos}'],
                        row[f'gold_curr_{opp_team}_{pos}']
                    ), axis=1
                )

        cols_to_drop = [c for c in pivot_df.columns if 'hero_id_' in c or 'gold_curr_' in c]
        pivot_df.drop(columns=cols_to_drop, inplace=True)

        target = pivot_df.pop('radiant_win')
        pivot_df['radiant_win'] = target

        return pivot_df

    # Датасет 4
    @staticmethod
    def get_dataset_4_time_series(limit_minute: int = 15) -> pd.DataFrame:
        query = f"""
                    SELECT 
                        m.match_id, m.radiant_win, mp.team, mp.assigned_role,
                        mp.gold_t[1:{limit_minute + 1}] as gold_history
                    FROM matches m
                    JOIN match_players mp ON m.match_id = mp.match_id
                    WHERE array_length(mp.gold_t, 1) >= {limit_minute + 1};
                """
        df = pd.read_sql(query, db_connection.connect())

        rows = []
        for match_id, group in df.groupby(['match_id', 'radiant_win']):
            match_dict = {'match_id': match_id[0], 'radiant_win': match_id[1]}

            for _, row in group.iterrows():
                prefix = f"{row['team']}_{row['assigned_role']}"
                history = row['gold_history']

                for minute, gold in enumerate(history):
                    match_dict[f"{prefix}_min_{minute}"] = gold

            rows.append(match_dict)

        result_df = pd.DataFrame(rows)

        target = result_df.pop('radiant_win')
        result_df['radiant_win'] = target

        return result_df

    # Датасет 1d CNN
    @staticmethod
    def get_dataset_cnn_timeseries(limit_minute: int = 15):
        query = f"""
                    SELECT 
                        m.match_id, 
                        m.radiant_win, 
                        mp.team, 
                        mp.assigned_role,
                        mp.gold_t[1:{limit_minute}] as gold_history
                    FROM matches m
                    JOIN match_players mp ON m.match_id = mp.match_id
                    WHERE array_length(mp.gold_t, 1) >= {limit_minute};
                """

        df = pd.read_sql(query, db_connection.connect())

        X_list = []
        y_list = []

        # Группируем по матчу
        for match_id, group in df.groupby(['match_id', 'radiant_win']):
            radiant_win = match_id[1]

            match_matrix = np.zeros((limit_minute, 10))

            for _, row in group.iterrows():
                team = row['team']
                role = row['assigned_role']
                history = row['gold_history']

                col_idx = (role - 1) if team == 'Radiant' else (role - 1 + 5)

                # Заполняем историю нетворсов этого игрока построчно
                match_matrix[:, col_idx] = history[:limit_minute]

            X_list.append(match_matrix)
            y_list.append(int(radiant_win))

        # Возвращаем X как 3D numpy массив и y как 1D массив
        return np.array(X_list), np.array(y_list)

    # Датасет для гибридной
    @staticmethod
    def get_hybrid_dataset(limit_minute: int = 15):
        df_tabular = DatasetRepository.get_dataset_3_advanced()

        match_ids = df_tabular['match_id'].tolist()

        query = f"""
                    SELECT 
                        match_id, team, assigned_role,
                        gold_t[1:{limit_minute}] as gold_history
                    FROM match_players
                    WHERE match_id IN %s;
                """
        df_ts = pd.read_sql(query, db_connection.connect(), params=(tuple(match_ids),))

        X_ts_list = []

        # Группируем выгруженные ряды по матчам
        grouped_ts = df_ts.groupby('match_id')

        for m_id in match_ids:
            match_matrix = np.zeros((limit_minute, 10))
            group = grouped_ts.get_group(m_id)
            for _, row in group.iterrows():
                team = row['team']
                role = row['assigned_role']
                history = row['gold_history']

                col_idx = (role - 1) if team == 'Radiant' else (role - 1 + 5)

                hist_len = min(limit_minute, len(history))
                match_matrix[:hist_len, col_idx] = history[:hist_len]

            X_ts_list.append(match_matrix)

        X_timeseries = np.array(X_ts_list)

        y = df_tabular['radiant_win'].values.astype(int)
        f = open("C:/Users/user/PycharmProjects/pythonProject2/model.txt", "a")
        f.write(f'{df_tabular.shape[0]} {limit_minute} ')
        f.close()
        print(f"Готово! Таблицы: {df_tabular.shape}, Временные ряды: {X_timeseries.shape}")

        return df_tabular, X_timeseries, y

    # Вывод матриц корреляций
    @staticmethod
    def plot_correlation_matrix(dataset_choice: int):
        if dataset_choice == 1:
            df = DatasetRepository.get_ml_dataset()

        elif dataset_choice == 2:
            df = DatasetRepository.get_dataset_2_advanced()

        elif dataset_choice == 3:
            df = DatasetRepository.get_dataset_3_advanced()

        elif dataset_choice == 4:
            df = DatasetRepository.get_dataset_4_time_series()

        elif dataset_choice == 5:
            X, y = DatasetRepository.get_dataset_cnn_timeseries()
            n_samples, n_time, n_features = X.shape
            X_2d = X.reshape(n_samples, -1)

            col_names = [f"P{player}_Min{minute}" for minute in range(n_time) for player in range(n_features)]
            df = pd.DataFrame(X_2d, columns=col_names)
            df['radiant_win'] = y

        # 2. Очистка данных
        if 'match_id' in df.columns:
            df = df.drop(columns=['match_id'])

        df = df.select_dtypes(include=[np.number])

        corr_matrix = df.corr()

        plt.figure(figsize=(14, 12))

        sns.heatmap(corr_matrix,
                    annot=False,
                    cmap='coolwarm',
                    center=0,
                    square=True,
                    linewidths=0.5,
                    cbar_kws={"shrink": 0.75})

        plt.title(f'Матрица корреляций (Dataset {dataset_choice})', fontsize=18, pad=20)
        plt.tight_layout()
        plt.show()

        return corr_matrix


if __name__ == "__main__":
    DatasetRepository.plot_correlation_matrix(3)