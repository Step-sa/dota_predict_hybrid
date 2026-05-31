from infrastructure.database.connection import db_connection
import pandas as pd

class MatchRepository:
    @staticmethod
    def match_exists(match_id: int) -> bool:
        with db_connection.get_cursor() as cur:
            cur.execute("SELECT 1 FROM matches WHERE match_id = %s;", (match_id,))
            return cur.fetchone() is not None

    @staticmethod
    def insert_processed_match(match_data: dict):
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute("""
                INSERT INTO matches (match_id, start_time, duration, patch, radiant_win)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (match_id) DO NOTHING;
            """, (
                match_data['match_id'], match_data['start_time'],
                match_data['duration'], match_data['patch'], match_data['radiant_win']
            ))

            for p in match_data['players']:
                cur.execute("""
                    INSERT INTO match_players (match_id, team, assigned_role, hero_id, gold_t)
                    VALUES (%s, %s, %s, %s, %s);
                """, (
                    match_data['match_id'], p['team'], p['assigned_role'],
                    p['hero_id'], p['gold_t']
                ))


class HeroRepository:
    @staticmethod
    def upsert_hero_stats(heroes_list: list):
        with db_connection.get_cursor(commit_on_success=True) as cur:
            for hero in heroes_list:
                cur.execute("""
                    INSERT INTO heroes (id, name, pick_rate, win_rate)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name,
                        pick_rate = EXCLUDED.pick_rate,
                        win_rate = EXCLUDED.win_rate;
                """, (hero['id'], hero['name'], hero['pick_rate'], hero['win_rate']))
        print(f"Статистика для {len(heroes_list)} героев успешно обновлена.")

    @staticmethod
    def upsert_matchups(hero_id: int, matchups: list):
        with db_connection.get_cursor(commit_on_success=True) as cur:
            for m in matchups:
                cur.execute("""
                    INSERT INTO hero_matchups (hero_id, opponent_id, games_played, wins)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (hero_id, opponent_id) DO UPDATE SET
                        games_played = EXCLUDED.games_played,
                        wins = EXCLUDED.wins;
                """, (hero_id, m['hero_id'], m['games_played'], m['wins']))


class DictionaryRepository:
    @staticmethod
    def load_meta_dict() -> dict:
        # Возвращает: {hero_id: {'win_rate': 0.5, 'pick_rate': 100}}
        query = "SELECT id, win_rate, pick_rate FROM heroes"
        df = pd.read_sql(query, db_connection.connect())
        return df.set_index('id').to_dict('index')

    @staticmethod
    def load_matchup_dict() -> dict:
        # Возвращает: {(hero_id, opponent_id): matchup_winrate}
        query = "SELECT hero_id, opponent_id, wins, games_played FROM hero_matchups"
        df = pd.read_sql(query, db_connection.connect())
        df['wr'] = df['wins'] / df['games_played'].replace(0, 1)
        return df.set_index(['hero_id', 'opponent_id'])['wr'].to_dict()

    @staticmethod
    def load_synergy_dict() -> dict:
        # Возвращает: {(hero1, hero2): {'games': X, 'wins': Y}}
        query = "SELECT hero1_id, hero2_id, games_played, wins FROM hero_synergy"
        df = pd.read_sql(query, db_connection.connect())
        syn_dict = {}
        for _, row in df.iterrows():
            stat = {'games': row['games_played'], 'wins': row['wins']}
            syn_dict[(row['hero1_id'], row['hero2_id'])] = stat
            syn_dict[(row['hero2_id'], row['hero1_id'])] = stat
        return syn_dict