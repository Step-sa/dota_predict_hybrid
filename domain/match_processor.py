# Класс обработки матча
class MatchProcessor:
    @staticmethod
    def process_match(raw_match_data: dict) -> dict:
        if raw_match_data.get('human_players') != 10 or not raw_match_data.get('players'):
            return None

        players = raw_match_data['players']
        if len(players) != 10:
            return None

        radiant_players = [p for p in players if p.get('isRadiant')]
        dire_players = [p for p in players if not p.get('isRadiant')]

        processed_radiant = MatchProcessor._assign_roles(radiant_players)
        processed_dire = MatchProcessor._assign_roles(dire_players)

        if not processed_radiant or not processed_dire:
            return None

        return {
            "match_id": raw_match_data['match_id'],
            "start_time": raw_match_data.get('start_time'),
            "duration": raw_match_data.get('duration'),
            "patch": raw_match_data.get('patch'),
            "radiant_win": raw_match_data.get('radiant_win'),
            "players": processed_radiant + processed_dire
        }

    # Метод определяет роли героев
    @staticmethod
    def _assign_roles(team_players: list) -> list:
        roles = {}
        unassigned = []
        safe_lane, off_lane = [], []

        for p in team_players:
            lane_role = p.get('lane_role')
            is_roaming = p.get('is_roaming')

            if lane_role == 2 and not is_roaming and 2 not in roles:
                roles[2] = p
            elif lane_role == 1 and not is_roaming:
                safe_lane.append(p)
            elif lane_role == 3 and not is_roaming:
                off_lane.append(p)
            else:
                unassigned.append(p)

        if len(safe_lane) == 2:
            core, supp = MatchProcessor._vote_for_core_support(safe_lane[0], safe_lane[1])
            roles[1], roles[5] = core, supp
        else:
            unassigned.extend(safe_lane)

        if len(off_lane) == 2:
            core, supp = MatchProcessor._vote_for_core_support(off_lane[0], off_lane[1])
            roles[3], roles[4] = core, supp
        else:
            unassigned.extend(off_lane)

        missing_roles = [r for r in [1, 2, 3, 4, 5] if r not in roles]
        if missing_roles and len(unassigned) == len(missing_roles):
            unassigned.sort(key=lambda x: x.get('gold_t', [0])[-1] if x.get('gold_t') else 0, reverse=True)
            missing_roles.sort()
            for i, role_num in enumerate(missing_roles):
                roles[role_num] = unassigned[i]

        if len(roles) != 5:
            return None

        final_team_data = []
        for role_num in range(1, 6):
            p_data = roles[role_num]
            final_team_data.append({
                "assigned_role": role_num,
                "team": "Radiant" if p_data.get('isRadiant', p_data.get('player_slot', 0) < 128) else "Dire",
                "hero_id": p_data.get('hero_id'),
                "gold_t": p_data.get('gold_t', [])
            })

        return final_team_data

    # Методом голосования определяет это герой основы или поддержки
    @staticmethod
    def _vote_for_core_support(player_a: dict, player_b: dict):
        gold_a = player_a.get('gold_t', [])
        gold_b = player_b.get('gold_t', [])

        if not gold_a or not gold_b:
            if player_a.get('gold', 0) >= player_b.get('gold', 0):
                return player_a, player_b
            return player_b, player_a

        votes_a, votes_b = 0, 0
        min_len = min(len(gold_a), len(gold_b))
        for i in range(min_len):
            if gold_a[i] > gold_b[i]:
                votes_a += 1
            elif gold_b[i] > gold_a[i]:
                votes_b += 1

        return (player_a, player_b) if votes_a >= votes_b else (player_b, player_a)