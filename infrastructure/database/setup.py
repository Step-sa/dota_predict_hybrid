from infrastructure.database.connection import db_connection


# Отвечает за создание, удаление таблиц и перерасчет базы.
class DatabaseSetup:
    @staticmethod
    def reset_heroes_table():
        """Создает таблицу для метаданных героев"""
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute("""
                    DROP TABLE IF EXISTS heroes CASCADE;
                    CREATE TABLE heroes (
                        id INTEGER PRIMARY KEY,
                        name VARCHAR(100),
                        pick_rate INTEGER,
                        win_rate REAL,
                        avg_win_duration REAL
                    );
                """)
        print("Таблица heroes успешно пересоздана.")

    @staticmethod
    def reset_matches_tables():
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute("""
                DROP TABLE IF EXISTS match_players CASCADE;
                DROP TABLE IF EXISTS matches CASCADE;

                CREATE TABLE matches (
                    match_id BIGINT PRIMARY KEY,
                    start_time INTEGER,
                    duration INTEGER,
                    patch INTEGER,
                    radiant_win BOOLEAN
                );

                CREATE TABLE match_players (
                    player_id BIGSERIAL PRIMARY KEY,
                    match_id BIGINT REFERENCES matches(match_id) ON DELETE CASCADE,
                    team VARCHAR(10),
                    assigned_role INTEGER,
                    hero_id INTEGER REFERENCES heroes(id),
                    gold_t INTEGER[]
                );
            """)
        print("Таблицы matches и match_players успешно пересозданы.")

    @staticmethod
    def reset_matchups_table():
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute("""
                DROP TABLE IF EXISTS hero_matchups;
                CREATE TABLE hero_matchups (
                    hero_id INTEGER REFERENCES heroes(id),
                    opponent_id INTEGER REFERENCES heroes(id),
                    games_played INTEGER,
                    wins INTEGER,
                    matchup_score REAL,
                    PRIMARY KEY (hero_id, opponent_id)
                );
            """)
        print("Таблица hero_matchups успешно пересоздана.")

    @staticmethod
    def reset_synergy_table():
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute("""
                DROP TABLE IF EXISTS hero_synergy;
                CREATE TABLE hero_synergy (
                    hero1_id INTEGER REFERENCES heroes(id),
                    hero2_id INTEGER REFERENCES heroes(id),
                    games_played INTEGER,
                    wins INTEGER,
                    synergy_score REAL,
                    PRIMARY KEY (hero1_id, hero2_id)
                );
            """)
        print("Таблица hero_synergy успешно пересоздана.")

    @staticmethod
    def calculate_and_store_synergy(alpha=5):
        print("Рассчитываем синергию героев по нашей базе...")
        query = f"""
                WITH Pairs AS (
                    SELECT 
                        LEAST(mp1.hero_id, mp2.hero_id) AS hero1_id,
                        GREATEST(mp1.hero_id, mp2.hero_id) AS hero2_id,
                        m.radiant_win,
                        mp1.team
                    FROM match_players mp1
                    JOIN match_players mp2 
                        ON mp1.match_id = mp2.match_id 
                        AND mp1.team = mp2.team 
                        AND mp1.hero_id < mp2.hero_id
                    JOIN matches m ON mp1.match_id = m.match_id
                ),
                Aggregated AS (
                    SELECT 
                        hero1_id, hero2_id,
                        COUNT(*) as games_played,
                        SUM(CASE WHEN (team = 'Radiant' AND radiant_win = TRUE) OR 
                                      (team = 'Dire' AND radiant_win = FALSE) 
                                 THEN 1 ELSE 0 END) as wins
                    FROM Pairs
                    GROUP BY hero1_id, hero2_id
                )
                INSERT INTO hero_synergy (hero1_id, hero2_id, games_played, wins, synergy_score)
                SELECT 
                    hero1_id, hero2_id, games_played, wins,
                    CAST((wins + {alpha}) AS REAL) / (games_played + {2 * alpha}) AS synergy_score
                FROM Aggregated
                ON CONFLICT (hero1_id, hero2_id) DO UPDATE SET
                    games_played = EXCLUDED.games_played,
                    wins = EXCLUDED.wins,
                    synergy_score = EXCLUDED.synergy_score;
            """
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute(query)
        print("Синергия успешно рассчитана и сохранена/обновлена в БД!")

    @staticmethod
    def calculate_and_store_matchups(alpha=5):
        print("Рассчитываем матчапы героев по нашей базе...")
        query = f"""
                WITH MatchupPairs AS (
                    -- Взгляд со стороны Radiant
                    SELECT 
                        r.hero_id AS hero_id,
                        d.hero_id AS opponent_id,
                        CASE WHEN m.radiant_win THEN 1 ELSE 0 END AS is_win
                    FROM match_players r
                    JOIN match_players d ON r.match_id = d.match_id
                    JOIN matches m ON r.match_id = m.match_id
                    WHERE r.team = 'Radiant' AND d.team = 'Dire'

                    UNION ALL

                    -- Взгляд со стороны Dire
                    SELECT 
                        d.hero_id AS hero_id,
                        r.hero_id AS opponent_id,
                        CASE WHEN m.radiant_win THEN 0 ELSE 1 END AS is_win
                    FROM match_players r
                    JOIN match_players d ON r.match_id = d.match_id
                    JOIN matches m ON r.match_id = m.match_id
                    WHERE r.team = 'Radiant' AND d.team = 'Dire'
                ),
                Aggregated AS (
                    SELECT 
                        hero_id, 
                        opponent_id,
                        COUNT(*) AS games_played,
                        SUM(is_win) AS wins
                    FROM MatchupPairs
                    GROUP BY hero_id, opponent_id
                )
                INSERT INTO hero_matchups (hero_id, opponent_id, games_played, wins, matchup_score)
                SELECT 
                    hero_id, opponent_id, games_played, wins,
                    CAST((wins + {alpha}) AS REAL) / (games_played + {2 * alpha}) AS matchup_score
                FROM Aggregated
                -- ИСПРАВЛЕНИЕ ЗДЕСЬ: Обновление при конфликте
                ON CONFLICT (hero_id, opponent_id) DO UPDATE SET
                    games_played = EXCLUDED.games_played,
                    wins = EXCLUDED.wins,
                    matchup_score = EXCLUDED.matchup_score;
            """
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute(query)
        print("Матчапы успешно рассчитаны и сохранены/обновлены в БД!")

    @staticmethod
    def calculate_heroes_tempo():
        print("Рассчитываем лейт-потенциал (Tempo) героев...")
        with db_connection.get_cursor(commit_on_success=True) as cur:
            cur.execute("""
                    ALTER TABLE heroes 
                    ADD COLUMN IF NOT EXISTS avg_win_duration REAL;
                """)

            cur.execute("""
                    WITH HeroWins AS (
                        SELECT 
                            mp.hero_id, 
                            AVG(m.duration) as avg_duration
                        FROM match_players mp
                        JOIN matches m ON mp.match_id = m.match_id
                        WHERE (mp.team = 'Radiant' AND m.radiant_win = TRUE)
                           OR (mp.team = 'Dire' AND m.radiant_win = FALSE)
                        GROUP BY mp.hero_id
                    )
                    UPDATE heroes h
                    SET avg_win_duration = hw.avg_duration
                    FROM HeroWins hw
                    WHERE h.id = hw.hero_id;
                """)
        print("Темп героев успешно рассчитан и сохранен в БД!")