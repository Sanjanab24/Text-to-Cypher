"""Quick preflight for the financial Neo4j database."""

from neo4j_utils import get_driver


def main():
    driver = get_driver()
    try:
        for label in ("Bank", "Entity", "Account"):
            result = driver.execute_query(f"MATCH (n:{label}) RETURN count(n) AS n", database_="aml")
            print(f"{label}: {result.records[0]['n']:,}")
        result = driver.execute_query(
            "MATCH ()-[t:TRANSFERRED_TO]->() RETURN count(t) AS n", database_="aml")
        transfers = result.records[0]["n"]
        print(f"Transfers: {transfers:,}")
        if not transfers:
            raise RuntimeError("The aml database has no transfers")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
