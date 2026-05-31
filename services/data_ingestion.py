from infrastructure.opendota_client import OpenDotaClient
from infrastructure.database.repository import HeroRepository, MatchRepository
from domain.match_processor import MatchProcessor
from infrastructure.database.connection import db_connection
import pandas as pd

class DataIngestionService:

    def __init__(self):
        self.client = OpenDotaClient()
        self.is_running = False

    def update_hero_metadata(self):
        print("Загрузка статистики героев с OpenDota...")
        raw_heroes = self.client.get_hero_stats()
        if not raw_heroes:
            return

        processed_heroes = []
        for h in raw_heroes:
            total_picks = sum([h.get(f"{i}_pick", 0) for i in range(1, 9)])
            total_wins = sum([h.get(f"{i}_win", 0) for i in range(1, 9)])
            win_rate = (total_wins / total_picks) if total_picks > 0 else 0

            processed_heroes.append({
                "id": h['id'],
                "name": h['localized_name'],
                "pick_rate": total_picks,
                "win_rate": round(win_rate, 4)
            })

        HeroRepository.upsert_hero_stats(processed_heroes)

    def update_all_matchups(self):
        df = pd.read_sql("SELECT id, name FROM heroes;", db_connection.connect())
        heroes = df.values.tolist()

        print(f"Начинаем загрузку матчапов для {len(heroes)} героев...")
        for hero_id, name in heroes:
            print(f"Загрузка матчапов для: {name}...")
            matchups_data = self.client.get_hero_matchups(hero_id)
            if matchups_data:
                HeroRepository.upsert_matchups(hero_id, matchups_data)

        print("Все матчапы успешно загружены!")

    def collect_matches(self, n: int, less_than_match_id=None):
        collected = 0
        self.is_running = True
        print(f"Начинаем сбор {n} матчей...")

        while collected < n and self.is_running:
            if self.client.tokens_used >= self.client.max_tokens:
                print("Сбор остановлен: достигнут лимит API.")
                break

            parsed_matches = self.client.get_parsed_matches(less_than_match_id)
            if not parsed_matches:
                break

            print("Получил список запаршенных матчей.")

            for match_info in parsed_matches:
                if collected >= n or not self.is_running:
                    print("flag - govno")
                    break

                match_id = match_info['match_id']
                if MatchRepository.match_exists(match_id):
                    print(f"Матч {match_id} уже есть в БД. Пропускаем...")
                    continue
                raw_data = self.client.get_match_details(match_id)
                if not raw_data:
                    continue
                if raw_data.get('game_mode') != 22:
                    continue
                print("запуск парсера")
                processed_data = MatchProcessor.process_match(raw_data)
                print("парсер закончил работу")
                if not processed_data:
                    print(f"Матч {match_id} забракован алгоритмом. Пропускаем.")
                    continue

                MatchRepository.insert_processed_match(processed_data)
                collected += 1
                print(f"Матч {match_id} успешно сохранен. Собрано: {collected}/{n}. Токенов: {self.client.tokens_used}")

            less_than_match_id = parsed_matches[-1]['match_id']

        print("Процесс сбора данных остановлен!")