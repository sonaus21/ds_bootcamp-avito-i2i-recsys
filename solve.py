import argparse
import csv
from pathlib import Path

import duckdb

DAY_US = 86_400_000_000


def query(db, sql, params=None):
    return db.execute(sql, params or [])


def load(db, path, mode, cutoff, request_file, validation_limit, validation_window_hours):
    db.read_parquet(str(path / "history.parquet")).create_view("history")
    if mode == "predict":
        db.read_parquet(str(path / "catalog.parquet")).create_view("catalog")
        db.read_parquet(str(path / request_file)).create_view("requests")
        if cutoff is None:
            cutoff = query(db, "SELECT max(event_time_offset_us) + 1 FROM history").fetchone()[0]
        if cutoff is None:
            raise ValueError("Пустая история. Укажи --cutoff явно.")
    else:
        if cutoff is None:
            cutoff = query(db, "SELECT max(event_time_offset_us) - $day FROM history", {"day": DAY_US}).fetchone()[0]
        if cutoff is None:
            raise ValueError("Для валидации нужна история событий.")
        # Доступность из прошлого приближаем объявлениями, уже встречавшимися в логе.
        query(db, """
            CREATE TEMP TABLE validation_catalog AS
            SELECT item_id, microcat_id, region_id, location_id
            FROM history WHERE event_time_offset_us < $t
            QUALIFY row_number() OVER (
                PARTITION BY item_id ORDER BY event_time_offset_us DESC,
                microcat_id, region_id, location_id
            ) = 1
        """, {"t": cutoff})
        query(db, "CREATE OR REPLACE TEMP VIEW catalog AS SELECT * FROM validation_catalog")
        # A six-hour window approximates the request file. The legacy protocol remains available.
        group = "item_id" if validation_window_hours else "microcat_id, region_id"
        window = validation_window_hours * DAY_US // 24 if validation_window_hours else DAY_US
        query(db, f"""
            CREATE TEMP TABLE requests AS
            SELECT row_number() OVER (ORDER BY user_id, microcat_id, region_id, item_id,
                                              event_time_offset_us) AS request_id,
                   user_id, item_id AS anchor_item_id, event_time_offset_us AS anchor_view_offset_us
            FROM history
            WHERE event_type = 'view' AND event_time_offset_us >= $t - $day
              AND event_time_offset_us < $t
            QUALIFY row_number() OVER (
                PARTITION BY user_id, {group}
                ORDER BY event_time_offset_us DESC, item_id DESC
            ) = 1
            ORDER BY hash(user_id, microcat_id, region_id), request_id
            LIMIT $limit
        """, {"t": cutoff, "day": window, "limit": validation_limit})
    if query(db, "SELECT count(*) FROM requests WHERE anchor_view_offset_us >= $t", {"t": cutoff}).fetchone()[0]:
        raise ValueError("Общий момент отсечения должен быть позже времени всех опорных просмотров.")
    return cutoff


def features(db, cutoff, include_neighbors, lookback_days, include_session, include_location, include_seeds):
    # Метаданные опорного объявления берём из события, если оно есть.
    print("1/4: requests", flush=True)
    query(db, """
        CREATE TEMP TABLE anchors AS
        SELECT q.request_id, q.user_id, q.anchor_item_id,
               coalesce(any_value(h.microcat_id ORDER BY h.microcat_id, h.region_id, h.location_id), c.microcat_id) AS microcat_id,
               coalesce(any_value(h.region_id ORDER BY h.microcat_id, h.region_id, h.location_id), c.region_id) AS region_id,
               coalesce(any_value(h.location_id ORDER BY h.microcat_id, h.region_id, h.location_id), c.location_id) AS location_id
        FROM requests q
        LEFT JOIN history h ON h.user_id = q.user_id AND h.item_id = q.anchor_item_id
             AND h.event_time_offset_us = q.anchor_view_offset_us AND h.event_type = 'view'
        LEFT JOIN catalog c ON c.item_id = q.anchor_item_id
        GROUP BY q.request_id, q.user_id, q.anchor_item_id, c.microcat_id, c.region_id, c.location_id
    """)
    print("2/4: history", flush=True)
    # Keep all historical contacts for filtering. Train the scores on recent events.
    start = cutoff - lookback_days * DAY_US if lookback_days else -(2**63)
    query(db, f"""
        CREATE TEMP VIEW past AS
        SELECT user_id, item_id, event_type, event_time_offset_us, microcat_id, region_id
        FROM history WHERE event_time_offset_us >= {start} AND event_time_offset_us < {cutoff}
          AND event_type IN ('view', 'favorite', 'first_text_message')
    """)
    query(db, """
        CREATE TEMP TABLE personal AS
        SELECT h.user_id, h.item_id,
               bool_or(h.event_type = 'first_text_message') AS contacted,
               bool_or(h.event_type = 'favorite') AS favorite,
               max(h.event_time_offset_us) AS last_seen
        FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM anchors) a USING (user_id)
        WHERE h.event_time_offset_us < $t
            AND (h.event_type = 'first_text_message'
                 OR (h.event_time_offset_us >= $start AND h.event_type IN ('view', 'favorite')))
        GROUP BY h.user_id, h.item_id
    """, {"t": cutoff, "start": start})
    # Популярность считается по всем покупателям, включая тех, кого нет в requests.
    print("3/4: popularity", flush=True)
    query(db, """
        CREATE TEMP TABLE popular AS
        WITH groups AS (
            SELECT DISTINCT microcat_id, region_id FROM anchors
        ), counts AS (
            SELECT item_id, count(*) FILTER (WHERE event_type = 'first_text_message') AS messages,
                   count(*) FILTER (WHERE event_type = 'favorite') AS favorites,
                   count(*) FILTER (WHERE event_type = 'view') AS views
            FROM past SEMI JOIN groups USING (microcat_id, region_id)
            GROUP BY item_id
        )
        SELECT c.*,
               row_number() OVER (
                   PARTITION BY c.microcat_id, c.region_id
                   ORDER BY coalesce(p.messages, 0) DESC, coalesce(p.favorites, 0) DESC,
                            coalesce(p.views, 0) DESC, c.item_id
               ) AS pop_rank
        FROM catalog c SEMI JOIN groups USING (microcat_id, region_id)
        LEFT JOIN counts p USING (item_id)
    """)
    if include_location:
        query(db, """
            CREATE TEMP TABLE location_candidates AS
            SELECT p.microcat_id, p.region_id, p.location_id, p.item_id,
                   row_number() OVER (
                       PARTITION BY p.microcat_id, p.region_id, p.location_id ORDER BY p.pop_rank
                   ) AS local_rank
            FROM popular p SEMI JOIN (
                SELECT DISTINCT microcat_id, region_id, location_id FROM anchors
            ) a USING (microcat_id, region_id, location_id)
            QUALIFY local_rank <= 100
        """)
    else:
        query(db, """
            CREATE TEMP VIEW location_candidates AS
            SELECT microcat_id, region_id, location_id, item_id, 0 AS local_rank
            FROM popular WHERE false
        """)
    if include_seeds:
        query(db, """
            CREATE TEMP TABLE personal_seeds AS
            SELECT h.user_id, h.item_id AS seed_item_id, p.microcat_id, p.region_id,
                   row_number() OVER (
                       PARTITION BY h.user_id, p.microcat_id, p.region_id
                       ORDER BY h.last_seen DESC, h.favorite DESC, h.item_id
                   ) AS seed_rank
            FROM personal h JOIN popular p USING (item_id)
            SEMI JOIN (SELECT DISTINCT user_id, microcat_id, region_id FROM anchors) a
                USING (user_id, microcat_id, region_id)
            QUALIFY seed_rank <= 4
        """)
    else:
        query(db, """
            CREATE TEMP VIEW personal_seeds AS
            SELECT user_id, anchor_item_id AS seed_item_id, microcat_id, region_id, 0 AS seed_rank
            FROM anchors WHERE false
        """)
    if include_session:
        print("Short-session neighbors", flush=True)
        query(db, """
            CREATE TEMP TABLE session_neighbors AS
            WITH seed_items AS (
                SELECT anchor_item_id, microcat_id, region_id FROM anchors
                UNION
                SELECT seed_item_id, microcat_id, region_id FROM personal_seeds
            ), anchor_events AS (
                SELECT h.user_id, h.item_id AS anchor_item_id, h.microcat_id, h.region_id,
                       h.event_time_offset_us,
                       CAST(floor(h.event_time_offset_us / 1800000000.0) AS BIGINT) AS bucket
                FROM past h SEMI JOIN seed_items a
                 ON h.item_id = a.anchor_item_id AND h.microcat_id = a.microcat_id
                    AND h.region_id = a.region_id
                WHERE h.event_type = 'view'
            ), lookup AS (
                SELECT a.*, a.bucket + offsets.i AS candidate_bucket
                FROM anchor_events a CROSS JOIN range(-1, 2) offsets(i)
            ), events AS (
                SELECT *, CAST(floor(event_time_offset_us / 1800000000.0) AS BIGINT) AS candidate_bucket
                FROM past
            ), evidence AS (
                SELECT a.anchor_item_id, h.item_id, a.microcat_id, a.region_id, a.user_id,
                       max(CASE h.event_type WHEN 'first_text_message' THEN 8
                                WHEN 'favorite' THEN 4 ELSE 1 END) AS vote
                FROM lookup a JOIN events h
                    USING (user_id, microcat_id, region_id, candidate_bucket)
                WHERE a.anchor_item_id <> h.item_id
                    AND abs(h.event_time_offset_us - a.event_time_offset_us) <= 1800000000
                    AND (h.event_type = 'view' OR h.event_time_offset_us >= a.event_time_offset_us)
                GROUP BY ALL
            )
            SELECT anchor_item_id, item_id, microcat_id, region_id, sum(vote) AS session_score
            FROM evidence
            GROUP BY anchor_item_id, item_id, microcat_id, region_id
            QUALIFY row_number() OVER (
                PARTITION BY anchor_item_id, microcat_id, region_id
                ORDER BY session_score DESC, item_id
            ) <= 150
        """)
    else:
        query(db, """
            CREATE TEMP VIEW session_neighbors AS
            SELECT anchor_item_id, anchor_item_id AS item_id, microcat_id, region_id, 0 AS session_score
            FROM anchors WHERE false
        """)
    # На одно событие берём максимум один предыдущий просмотр в той же группе.
    # ASOF JOIN избегает перебора всех пар событий покупателя.
    if not include_neighbors:
        query(db, """
            CREATE TEMP VIEW neighbors AS
            SELECT anchor_item_id, anchor_item_id AS item_id, microcat_id, region_id, 0 AS pair_score
            FROM anchors WHERE false
        """)
        return
    print("4/4: item-to-item", flush=True)
    query(db, """
        CREATE TEMP TABLE neighbors AS
        WITH views AS (
            SELECT user_id, microcat_id, region_id, event_time_offset_us, min(item_id) AS item_id
            FROM past SEMI JOIN (SELECT DISTINCT microcat_id, region_id FROM anchors) a
                USING (microcat_id, region_id)
            WHERE event_type = 'view' GROUP BY ALL
        ), transitions AS (
            SELECT v.item_id AS anchor_item_id, h.item_id, h.microcat_id, h.region_id,
                   h.event_type
            FROM past h ASOF JOIN views v
              ON h.user_id = v.user_id AND h.microcat_id = v.microcat_id
             AND h.region_id = v.region_id AND h.event_time_offset_us > v.event_time_offset_us
            WHERE h.item_id <> v.item_id AND h.event_time_offset_us - v.event_time_offset_us <= $day
        )
        SELECT t.anchor_item_id, t.item_id, t.microcat_id, t.region_id,
               sum(CASE t.event_type WHEN 'first_text_message' THEN 12
                        WHEN 'favorite' THEN 4 ELSE 1 END) AS pair_score
        FROM transitions t SEMI JOIN (
            SELECT DISTINCT anchor_item_id, microcat_id, region_id FROM anchors
        ) a USING (anchor_item_id, microcat_id, region_id)
        GROUP BY t.anchor_item_id, t.item_id, t.microcat_id, t.region_id
        QUALIFY row_number() OVER (
            PARTITION BY t.anchor_item_id, t.microcat_id, t.region_id
            ORDER BY pair_score DESC, t.item_id
        ) <= 200
    """, {"day": DAY_US})


RANKING_WEIGHTS = {
    # Pair strength, favorite, prior interaction, recency half-life in days.
    "popular": (0.0, 0.0, 0.0, 1.0),
    "hybrid": (2.0, 3.0, 2.0, 1.0),
    "recent": (1.0, 4.0, 7.0, 1.0),
    "personal": (0.7, 5.0, 12.0, 2.0),
    "fresh": (0.7, 4.0, 12.0, 0.25),
    "session": (0.8, 4.0, 7.0, 1.0),
    "location": (1.0, 4.0, 7.0, 1.0),
    "session_location": (0.8, 4.0, 7.0, 1.0),
    "seed_location": (1.0, 4.0, 7.0, 1.0),
    "seed_backfill": (0.7, 5.0, 12.0, 2.0),
}


def rank(db, method, cutoff):
    pair, favorite, seen, decay = RANKING_WEIGHTS[method]
    use_session = method in ("session", "session_location")
    use_location = method in ("location", "session_location", "seed_location", "seed_backfill")
    use_seeds = method in ("seed_location", "seed_backfill")
    query(db, """
        CREATE OR REPLACE TEMP TABLE ranked AS
        WITH blocked AS (
            SELECT p.user_id, count(*) AS n
            FROM personal p SEMI JOIN active_anchors a USING (user_id)
            WHERE p.contacted GROUP BY p.user_id
        ), budgets AS (
            SELECT a.microcat_id, a.region_id, 101 + max(coalesce(b.n, 0)) AS cap
            FROM active_anchors a LEFT JOIN blocked b USING (user_id)
            GROUP BY a.microcat_id, a.region_id
        ), pop_pool AS MATERIALIZED (
            SELECT p.* FROM popular p JOIN budgets b USING (microcat_id, region_id)
            WHERE p.pop_rank <= b.cap
        ), request_seeds AS MATERIALIZED (
            SELECT a.request_id, s.seed_item_id, s.microcat_id, s.region_id, s.seed_rank
            FROM active_anchors a JOIN personal_seeds s USING (user_id, microcat_id, region_id)
            WHERE $use_seeds AND s.seed_item_id <> a.anchor_item_id
        ), seed_neighbors AS MATERIALIZED (
            SELECT *, row_number() OVER (
                PARTITION BY anchor_item_id, microcat_id, region_id
                ORDER BY session_score DESC, item_id
            ) AS neighbor_rank
            FROM session_neighbors SEMI JOIN (
                SELECT DISTINCT seed_item_id AS anchor_item_id, microcat_id, region_id FROM request_seeds
            ) s USING (anchor_item_id, microcat_id, region_id)
            QUALIFY neighbor_rank <= 25
        ), candidates AS (
            SELECT a.request_id, p.item_id, 0 AS pair_score, 0 AS session_score, NULL::BIGINT AS local_rank
            FROM active_anchors a LEFT JOIN blocked b USING (user_id)
            JOIN pop_pool p USING (microcat_id, region_id)
            WHERE p.pop_rank <= 101 + coalesce(b.n, 0)
            UNION ALL
            SELECT a.request_id, n.item_id, n.pair_score, 0, NULL::BIGINT
            FROM active_anchors a JOIN neighbors n USING (anchor_item_id, microcat_id, region_id)
            WHERE $hybrid
            UNION ALL
            SELECT a.request_id, p.item_id, 0, 0, NULL::BIGINT
            FROM active_anchors a JOIN personal h ON h.user_id = a.user_id AND NOT h.contacted
            JOIN popular p ON p.item_id = h.item_id
                AND p.microcat_id = a.microcat_id AND p.region_id = a.region_id
            WHERE $hybrid
            UNION ALL
            SELECT a.request_id, n.item_id, 0, n.session_score, NULL::BIGINT
            FROM active_anchors a JOIN session_neighbors n USING (anchor_item_id, microcat_id, region_id)
            WHERE $use_session
            UNION ALL
            SELECT a.request_id, l.item_id, 0, 0, l.local_rank
            FROM active_anchors a JOIN location_candidates l USING (microcat_id, region_id, location_id)
            WHERE $use_location
            UNION ALL
            SELECT s.request_id, n.item_id, 0, n.session_score / (1.0 + s.seed_rank), NULL::BIGINT
            FROM request_seeds s
            JOIN seed_neighbors n ON n.anchor_item_id = s.seed_item_id AND n.microcat_id = s.microcat_id
                AND n.region_id = s.region_id
        ), unique_candidates AS MATERIALIZED (
            SELECT request_id, item_id, max(pair_score) AS pair_score,
                   max(session_score) AS session_score, min(local_rank) AS local_rank
            FROM candidates GROUP BY request_id, item_id
        ), scored AS (
            SELECT a.request_id, p.item_id, p.pop_rank,
                   CASE WHEN $hybrid THEN
                       $pair * ln(1 + c.pair_score)
                       + CASE WHEN $backfill AND h.last_seen IS NOT NULL THEN 0
                              ELSE 1.4 * ln(1 + c.session_score)
                                   + coalesce(1.75 / sqrt(c.local_rank), 0)
                         END
                       + CASE WHEN h.favorite THEN $favorite ELSE 0 END
                       + CASE WHEN h.last_seen IS NOT NULL
                              THEN $seen / (1 + ($t - h.last_seen) / $decay_us) ELSE 0 END
                       + CASE WHEN p.location_id = a.location_id THEN 0.25 ELSE 0 END
                       + 1 / sqrt(p.pop_rank)
                   ELSE 0 END AS score
            FROM unique_candidates c JOIN active_anchors a USING (request_id)
            JOIN popular p ON p.item_id = c.item_id
                 AND p.microcat_id = a.microcat_id AND p.region_id = a.region_id
            LEFT JOIN personal h ON h.user_id = a.user_id AND h.item_id = p.item_id
            WHERE p.item_id <> a.anchor_item_id AND NOT coalesce(h.contacted, false)
        )
        SELECT request_id, item_id,
               row_number() OVER (
                   PARTITION BY request_id ORDER BY score DESC, pop_rank, item_id
               ) AS position
        FROM scored QUALIFY position <= 100
    """, {
        "hybrid": method != "popular", "t": cutoff, "pair": pair,
        "favorite": favorite, "seen": seen, "decay_us": decay * DAY_US,
        "use_session": use_session, "use_location": use_location, "use_seeds": use_seeds,
        "backfill": method == "seed_backfill",
    })


def labels(db, cutoff):
    query(db, """
        CREATE TEMP TABLE truth AS
        SELECT DISTINCT a.request_id, h.item_id
        FROM anchors a JOIN history h USING (user_id)
        JOIN catalog c ON c.item_id = h.item_id
             AND c.microcat_id = a.microcat_id AND c.region_id = a.region_id
        LEFT JOIN personal p ON p.user_id = h.user_id AND p.item_id = h.item_id
        WHERE h.event_type = 'first_text_message'
          AND h.event_time_offset_us >= $t AND h.event_time_offset_us < $t + $day
          AND h.item_id <> a.anchor_item_id AND NOT coalesce(p.contacted, false)
    """, {"t": cutoff, "day": DAY_US})


def evaluate(db):
    n, ndcg, recall = query(db, """
        WITH ideal AS (
            SELECT request_id, count(*) AS relevant FROM truth GROUP BY request_id
        ), hits AS (
            SELECT t.request_id, count(*) AS hits100,
                   sum(CASE WHEN r.position <= 10 THEN 1 / log2(r.position + 1)
                            ELSE 0 END) AS dcg
            FROM truth t JOIN ranked r USING (request_id, item_id)
            GROUP BY t.request_id
        )
        SELECT count(*),
               avg(coalesce(h.dcg, 0) / (
                   SELECT sum(1 / log2(i + 1))
                   FROM range(1, least(x.relevant, 10) + 1) AS positions(i)
               )),
               avg(coalesce(h.hits100, 0) / x.relevant)
        FROM ideal x LEFT JOIN hits h USING (request_id)
    """).fetchone()
    if not n:
        raise ValueError("Нет запросов с релевантными объявлениями. Попробуй другую дату --cutoff.")
    print(f"Запросов с таргетом: {n:,} | NDCG@10: {ndcg:.6f} | Recall@100: {recall:.6f}")


def export_csv(db, output, method, cutoff):
    # Limit the size of the candidate joins for the larger extra request file.
    batch_size = 4000 if method.startswith("seed_") else 25000
    query(db, f"""
        CREATE TEMP TABLE numbered AS
        SELECT *, (row_number() OVER (ORDER BY request_id) - 1) // {batch_size} AS batch
        FROM anchors
    """)
    total_batches = query(db, "SELECT coalesce(max(batch) + 1, 0) FROM numbered").fetchone()[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    total = short = 0
    partial = output.with_name(output.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        for batch in range(total_batches):
            query(db, f"CREATE OR REPLACE TEMP VIEW active_anchors AS SELECT * FROM numbered WHERE batch = {batch}")
            rank(db, method, cutoff)
            rows = query(db, """
                SELECT q.request_id,
                       coalesce(string_agg(CAST(r.item_id AS VARCHAR), ' ' ORDER BY r.position), '')
                FROM active_anchors q
                LEFT JOIN ranked r ON q.request_id = r.request_id AND r.position <= 10
                GROUP BY q.request_id ORDER BY q.request_id
            """)
            for identifier, items in rows.fetchall():
                writer.writerow((identifier, items))
                total += 1
                short += len(items.split()) < 10
            print(f"CSV: {batch + 1}/{total_batches}", flush=True)
    partial.replace(output)
    print(f"Requests written: {total:,} | shorter than 10: {short:,} | {output}")

def main():
    parser = argparse.ArgumentParser(description="Рекомендации объявлений по истории и каталогу")
    parser.add_argument("mode", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--requests", default="requests.parquet")
    parser.add_argument("--validation-limit", type=int, default=50_000)
    parser.add_argument("--validation-window-hours", type=int, choices=[0, 6], default=0,
                        help="6: sample requests like the public request file")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--cutoff", type=int, help="Общий момент отсечения в микросекундах")
    parser.add_argument("--method", choices=RANKING_WEIGHTS, default="hybrid")
    parser.add_argument("--temp", type=Path, default=Path("duckdb_tmp"))
    parser.add_argument("--memory", default="2GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lookback-days", type=int, default=7, help="0 uses all available history")
    args = parser.parse_args()
    if args.lookback_days < 0:
        parser.error("--lookback-days must be nonnegative")
    args.temp.mkdir(parents=True, exist_ok=True)
    config = {"temp_directory": str(args.temp), "memory_limit": args.memory, "threads": args.threads}
    with duckdb.connect(config=config) as db:
        query(db, "SET preserve_insertion_order = false")
        cutoff = load(db, args.data, args.mode, args.cutoff, args.requests, args.validation_limit,
                      args.validation_window_hours)
        print(f"Отсечение: {cutoff}", flush=True)
        validate = args.mode == "validate"
        features(
            db, cutoff, validate or args.method != "popular", args.lookback_days,
            validate or args.method in ("session", "session_location", "seed_location", "seed_backfill"),
            validate or args.method in ("location", "session_location", "seed_location", "seed_backfill"),
            validate or args.method in ("seed_location", "seed_backfill"),
        )
        if args.mode == "validate":
            labels(db, cutoff)
            # The validation metric averages over requests with a nonempty target.
            query(db, """
                CREATE TEMP VIEW active_anchors AS
                SELECT a.* FROM anchors a SEMI JOIN truth USING (request_id)
            """)
            for method in RANKING_WEIGHTS:
                rank(db, method, cutoff)
                print(method, end=" | ")
                evaluate(db)
        else:
            export_csv(db, args.output, args.method, cutoff)


if __name__ == "__main__":
    main()





