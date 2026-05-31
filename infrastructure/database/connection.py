import psycopg2
from contextlib import contextmanager
from config.settings import settings


class DatabaseConnection:
    def __init__(self):
        self._conn = None

    def connect(self):
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(
                dbname=settings.db.dbname,
                user=settings.db.user,
                password=settings.db.password,
                host=settings.db.host,
                port=settings.db.port
            )
        return self._conn


    # Контекстный менеджер для работы с курсором. Автоматически закрывает курсор. Если commit_on_success=True,
    # делает commit() при успешном выполнении или rollback() при ошибке.
    @contextmanager
    def get_cursor(self, commit_on_success=False):
        conn = self.connect()
        cur = conn.cursor()
        try:
            yield cur
            if commit_on_success:
                conn.commit()
        except Exception as e:
            if commit_on_success:
                conn.rollback()
            raise e
        finally:
            cur.close()

    def close(self):
        if self._conn is not None and not self._conn.closed:
            self._conn.close()


db_connection = DatabaseConnection()