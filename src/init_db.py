from src.config import get_settings
from src.db import create_tables, make_engine


def main():
    settings = get_settings()
    engine = make_engine(settings["mysql_dsn"])
    create_tables(engine)
    print(f"DB_INIT_OK host={settings['mysql_host']} port={settings['mysql_port']} db={settings['mysql_database']}")


if __name__ == "__main__":
    main()
