import itertools


# Класс для генерации признаков синергии матчапа и темпа
class DotaFeatureEngineer:
    def __init__(self, meta_dict: dict, mu_dict: dict, syn_dict: dict, laplace_alpha: int = 5):
        self.meta_dict = meta_dict
        self.mu_dict = mu_dict
        self.syn_dict = syn_dict
        self.alpha = laplace_alpha

    def calc_team_synergy(self, team_heroes: list, is_win: int = None, apply_loo: bool = False) -> float:
        pairs = list(itertools.combinations(team_heroes, 2))
        scores = []

        for pair in pairs:
            stat = self.syn_dict.get(pair, {'games': 0, 'wins': 0})
            games = stat['games']
            wins = stat['wins']
            # Leave-One-Out
            if apply_loo and is_win is not None:
                games = max(0, games - 1)
                wins = max(0, wins - is_win)

            score = (wins + self.alpha) / (games + 2 * self.alpha)
            scores.append(score)

        return sum(scores) / len(scores) if scores else 0.5

    def calc_matchup_score(self, my_hero: int, opp_heroes: list, is_win: int = None, apply_loo: bool = False) -> float:
        scores = []
        for opp in opp_heroes:
            # Извлекаем games, wins, если истории нет берем 0
            stat = self.mu_dict.get((my_hero, opp), {'games': 0, 'wins': 0})
            # проверка на оответсвите словарю
            if isinstance(stat, float):
                scores.append(stat)
                continue

            games = stat['games']
            wins = stat['wins']

            # Leave-One-Out
            if apply_loo and is_win is not None:
                games = max(0, games - 1)
                wins = max(0, wins - is_win)

            score = (wins + self.alpha) / (games + 2 * self.alpha)
            scores.append(score)

        return sum(scores) / len(scores) if scores else 0.5

    # Считает долю золота игрока на линии относительно оппонента.
    @staticmethod
    def calc_gold_ratio(my_gold: float, opp_gold: float) -> float:
        return my_gold / (my_gold + opp_gold + 1e-9)