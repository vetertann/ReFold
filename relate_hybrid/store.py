"""A thin wrapper around one Relate database file that holds a whole origami run."""

import time
from pathlib import Path

import relate


class GraphStore:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"{self.path} exists; use a new --out directory for each run")
        self.conn = relate.connect(str(self.path))
        self.log = []

    def run(self, cypher, params=None, name=None):
        start = time.perf_counter()
        rows = [dict(r) for r in self.conn.execute(cypher, params or {}).fetchall()]
        if name:
            self.log.append({"query": name, "rows": len(rows),
                             "ms": round(1000 * (time.perf_counter() - start), 2)})
        return rows

    def one(self, cypher, params=None, name=None):
        rows = self.run(cypher, params, name)
        return rows[0] if rows else {}

    def bulk(self, cypher, rows, size=500):
        for i in range(0, len(rows), size):
            self.run(cypher, {"rows": rows[i:i + size]})

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.commit()
        self.conn.close()
