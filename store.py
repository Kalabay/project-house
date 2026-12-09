import os
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import RealDictCursor


TOPIC = "flat-batch-results"


@contextmanager
def database():
    connection = psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=5)
    try:
        with connection, connection.cursor(cursor_factory=RealDictCursor) as cursor:
            yield cursor
    finally:
        connection.close()