"""queue_schema.py — the order-queue tables the TypeScript order sidecar (nba-bot/trader/clob-ts) reads and writes.

Copied unchanged from nba-bot/trader/clob/migrate_clob_orders.py on 2026-12-11 (nba-bot commit 6588ae8). The crypto trader keeps its own
queue in its own database, served by its own copy of the sidecar process, so nothing here touches the NBA bot's queue.
If the NBA bot's schema changes, copy it again: the sidecar expects exactly these columns.
"""

CREATE_CLOB_ORDERS = """
CREATE TABLE IF NOT EXISTS clob_orders (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,

    -- ── intent (Python writes once, never mutates) ──
    espn_game_id    TEXT    NOT NULL,
    strategy_name   TEXT    NOT NULL,
    tier            TEXT,                                    -- '1'..'5'
    side            TEXT    NOT NULL CHECK(side IN ('buy','sell')),
    token_id        TEXT    NOT NULL,                        -- Polymarket ERC-1155 token id (decimal string)
    price           REAL    NOT NULL CHECK(price > 0 AND price < 1),
    size            REAL    NOT NULL CHECK(size > 0),        -- shares (NOT dollars)
    order_type      TEXT    NOT NULL DEFAULT 'GTC'
                    CHECK(order_type IN ('GTC','FOK','GTD','FAK')),
    expires_at      TEXT,                                    -- ISO-8601, only for GTD
    intent_ts       TEXT    NOT NULL,                        -- ISO-8601, when Python wrote the row

    -- ── ts-side state machine ──
    status          TEXT    NOT NULL DEFAULT 'pending'
                    CHECK(status IN (
                        'pending',           -- Python wrote it, TS hasn't seen it
                        'in_flight',         -- TS claimed it, mid-submit
                        'posted',            -- CLOB accepted it, resting on book
                        'filled',            -- fully filled
                        'partially_filled',  -- some fill, then canceled/expired
                        'canceled',          -- canceled cleanly (by us or by CLOB)
                        'rejected',          -- CLOB refused (validation, balance, etc.)
                        'expired',           -- GTD elapsed
                        'cancel_requested'   -- Python asking TS to cancel a posted order
                    )),

    -- ── ts-process bookkeeping (TS writes as it advances state) ──
    picked_up_ts    TEXT,                                    -- when TS moved pending→in_flight
    clob_order_id   TEXT,                                    -- Polymarket's id (UUID-ish)
    posted_ts       TEXT,                                    -- when CLOB accepted
    last_polled_ts  TEXT,                                    -- last /orders/<id> poll

    -- ── fill state (updated as fills come in) ──
    filled_size     REAL    DEFAULT 0,
    avg_fill_price  REAL,
    fees_paid       REAL    DEFAULT 0,

    -- ── terminal ──
    final_status    TEXT,                                    -- mirror of terminal status
    final_ts        TEXT,
    error_msg       TEXT,                                    -- populated on rejected / submit errors

    -- ── audit link back to paper-side ──
    -- For shadow/parity comparison: which paper trade row does this live order
    -- correspond to? NULL until Phase B-7 wires them up.
    paper_trade_id  INTEGER
);
"""

CREATE_INDEX_STATUS = """
CREATE INDEX IF NOT EXISTS idx_clob_orders_status
    ON clob_orders(status);
"""

CREATE_INDEX_GAME = """
CREATE INDEX IF NOT EXISTS idx_clob_orders_game
    ON clob_orders(espn_game_id);
"""

CREATE_INDEX_INTENT_TS = """
CREATE INDEX IF NOT EXISTS idx_clob_orders_intent_ts
    ON clob_orders(intent_ts);
"""

CREATE_INDEX_CLOB_ID = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_clob_orders_clob_id
    ON clob_orders(clob_order_id)
    WHERE clob_order_id IS NOT NULL;
"""

CREATE_HEARTBEAT = """
CREATE TABLE IF NOT EXISTS clob_executor_heartbeat (
    id                  INTEGER PRIMARY KEY CHECK (id = 1),
    last_ts             TEXT    NOT NULL,            -- ISO-8601 UTC
    pid                 INTEGER,
    version             TEXT,                        -- TS service version string
    api_key_fingerprint TEXT,                        -- last 4 chars of POLY_API_KEY, for sanity
    creds_loaded_at     TEXT,                        -- when the running process loaded creds
    orders_processed    INTEGER DEFAULT 0,           -- since process start
    last_error          TEXT,
    last_error_ts       TEXT
);
"""

SEED_HEARTBEAT = """
INSERT OR IGNORE INTO clob_executor_heartbeat (id, last_ts, pid, version)
VALUES (1, '1970-01-01T00:00:00Z', NULL, NULL);
"""

ALL = [CREATE_CLOB_ORDERS, CREATE_INDEX_STATUS, CREATE_INDEX_GAME, CREATE_INDEX_INTENT_TS, CREATE_INDEX_CLOB_ID, CREATE_HEARTBEAT, SEED_HEARTBEAT]
