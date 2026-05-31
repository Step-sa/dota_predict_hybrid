import requests
import time
from config.settings import settings


# Класс обеспечивающий общение с API
class OpenDotaClient:

    def __init__(self):
        self.session = requests.Session()
        self.base_url = settings.api.base_url
        self.max_tokens = settings.api.max_tokens
        self.tokens_used = 0 # по хорошему нужно это через файлик делать

    def _safe_get(self, endpoint: str, params: dict = None, sleep_time: float = 1.2):
        if self.tokens_used >= self.max_tokens:
            print("Достигнут лимит API-запросов на сессию!")
            return None
        url = f"{self.base_url}/{endpoint}"
        resp = self.session.get(url, params=params)
        self.tokens_used += 1
        # Лимит API, чтобы не словить бан
        time.sleep(sleep_time)

        if resp.status_code != 200:
            print(f"Ошибка API {resp.status_code} на {url}. Ждем 30 сек...")
            time.sleep(30)
            return None

        return resp.json()

    def get_hero_stats(self):
        return self._safe_get("heroStats")

    def get_hero_matchups(self, hero_id: int):
        return self._safe_get(f"heroes/{hero_id}/matchups", sleep_time=1.1)

    def get_parsed_matches(self, less_than_match_id: int = None):
        params = {'less_than_match_id': less_than_match_id} if less_than_match_id else {}
        return self._safe_get("parsedMatches", params=params)

    def get_match_details(self, match_id: int):
        return self._safe_get(f"matches/{match_id}")