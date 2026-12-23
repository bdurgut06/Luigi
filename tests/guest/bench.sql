-- sqlite3 workload: 300k rows inserted in one transaction, indexed, then aggregated, in memory.
CREATE TABLE rows(a INTEGER, b TEXT, c REAL);
BEGIN;
WITH RECURSIVE n(x) AS (
    SELECT 1
    UNION ALL
    SELECT x + 1 FROM n WHERE x < 300000
)
INSERT INTO rows
SELECT x, hex(randomblob(8)), x * 1.5 FROM n;
COMMIT;
CREATE INDEX rows_b ON rows(b);
SELECT count(*), sum(a), avg(c) FROM rows;
SELECT b FROM rows ORDER BY b LIMIT 5;
SELECT a % 100 AS bucket, count(*), max(c) FROM rows GROUP BY bucket ORDER BY bucket LIMIT 5;
