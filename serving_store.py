"""Load the compact recommendation serving release from PostgreSQL."""

from contextlib import closing
from urllib.parse import urlsplit

import pandas as pd


PREDICTION_COLUMNS = ("target_year", "cutoff_month", "importer_iso3", "hs6", "partner_code", "observation_year",
                      "country", "product", "annual_share", "ytd_share", "ytd_share_change_pp", "probability",
                      "recommended", "china_share", "world_usd")


def open_database(dsn, *, local=False):
    import psycopg

    parsed = urlsplit(dsn)
    if parsed.scheme not in ("postgres", "postgresql") or not parsed.hostname:
        raise ValueError("Use a PostgreSQL connection URL")
    options = {"connect_timeout": 8}
    if not local:
        import certifi

        # libpq's bundled OpenSSL may not load the Windows trust store.
        options.update(sslmode="verify-full", sslrootcert=certifi.where())
    return psycopg.connect(dsn, **options)


def load_release(dsn, *, local=False):
    with closing(open_database(dsn, local=local)) as connection, connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        cursor.execute("""SELECT r.release_id, r.evaluation FROM china_plus_one.active_release AS a
                          JOIN china_plus_one.releases AS r USING (release_id)""")
        release = cursor.fetchone()
        if release is None:
            raise ValueError("No recommendation release has been published")
        # Column names are fixed application constants. The release ID is a bound parameter.
        cursor.execute(f"""SELECT {', '.join(PREDICTION_COLUMNS)} FROM china_plus_one.predictions
                           WHERE release_id = %s ORDER BY target_year, cutoff_month, importer_iso3, hs6, partner_code""",
                       (release[0],))
        rows = pd.DataFrame(cursor.fetchall(), columns=PREDICTION_COLUMNS).rename(columns={"partner_code": "partnerCode"})
    return rows, release[1]
