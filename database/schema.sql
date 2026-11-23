CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    nickname TEXT NOT NULL,
    version TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    kind TEXT NOT NULL CHECK(kind IN ('group', 'private')),
    peer_id TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL,
    PRIMARY KEY(account_id, kind, peer_id)
);
CREATE TABLE IF NOT EXISTS targets (
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    PRIMARY KEY(account_id, kind, peer_id),
    FOREIGN KEY(account_id, kind, peer_id) REFERENCES conversations(account_id, kind, peer_id)
);
CREATE TABLE IF NOT EXISTS bot_learning_groups (
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'group' CHECK(kind='group'),
    group_id TEXT NOT NULL,
    PRIMARY KEY(account_id, group_id),
    FOREIGN KEY(account_id, kind, group_id) REFERENCES targets(account_id, kind, peer_id)
);
CREATE TABLE IF NOT EXISTS history_coverage (
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    status TEXT NOT NULL,
    pages INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    PRIMARY KEY(account_id,kind,peer_id),
    FOREIGN KEY(account_id,kind,peer_id) REFERENCES conversations(account_id,kind,peer_id)
);
CREATE TABLE IF NOT EXISTS history_checkpoints (
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    cursor TEXT NOT NULL,
    sent_at INTEGER NOT NULL,
    real_seq INTEGER NOT NULL,
    high_cursor TEXT NOT NULL,
    high_sent_at INTEGER NOT NULL,
    high_real_seq INTEGER NOT NULL,
    PRIMARY KEY(account_id,kind,peer_id),
    FOREIGN KEY(account_id,kind,peer_id) REFERENCES conversations(account_id,kind,peer_id)
);
CREATE TABLE IF NOT EXISTS history_anchors (
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    high_cursor TEXT NOT NULL,
    high_sent_at INTEGER NOT NULL,
    high_real_seq INTEGER NOT NULL,
    PRIMARY KEY(account_id,kind,peer_id),
    FOREIGN KEY(account_id,kind,peer_id) REFERENCES conversations(account_id,kind,peer_id)
);
INSERT OR IGNORE INTO history_anchors
    SELECT c.account_id,c.kind,c.peer_id,c.high_cursor,c.high_sent_at,c.high_real_seq
    FROM history_checkpoints c JOIN history_coverage h USING(account_id,kind,peer_id)
    WHERE h.status IN ('source_boundary','overlap_found') AND c.high_cursor!='0';
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    real_seq TEXT,
    sender_id TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    sent_at INTEGER NOT NULL,
    text TEXT NOT NULL,
    raw_message TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('history', 'event')),
    recalled INTEGER NOT NULL DEFAULT 0,
    first_seen_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE(account_id, kind, peer_id, message_id),
    FOREIGN KEY(account_id, kind, peer_id) REFERENCES conversations(account_id, kind, peer_id)
);
CREATE INDEX IF NOT EXISTS messages_timeline ON messages(account_id, kind, peer_id, sent_at, id);
CREATE INDEX IF NOT EXISTS messages_sender ON messages(account_id,sender_id);
CREATE INDEX IF NOT EXISTS messages_real_seq ON messages(account_id, kind, peer_id, real_seq);
CREATE TABLE IF NOT EXISTS message_segments (
    message_row_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    type TEXT NOT NULL,
    data_json TEXT NOT NULL,
    PRIMARY KEY(message_row_id, position)
);
CREATE TABLE IF NOT EXISTS events (
    event_key TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    post_type TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    received_at INTEGER NOT NULL,
    FOREIGN KEY(account_id, kind, peer_id) REFERENCES conversations(account_id, kind, peer_id)
);
CREATE TABLE IF NOT EXISTS sync_runs (
    id INTEGER PRIMARY KEY,
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    finished_at INTEGER,
    status TEXT NOT NULL DEFAULT 'running',
    pages INTEGER NOT NULL DEFAULT 0,
    fetched INTEGER NOT NULL DEFAULT 0,
    inserted INTEGER NOT NULL DEFAULT 0,
    cursor TEXT NOT NULL DEFAULT '0',
    error TEXT,
    FOREIGN KEY(account_id, kind, peer_id) REFERENCES conversations(account_id, kind, peer_id)
);
CREATE TABLE IF NOT EXISTS sync_state (
    account_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    cursor TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY(account_id, kind, peer_id),
    FOREIGN KEY(account_id, kind, peer_id) REFERENCES conversations(account_id, kind, peer_id)
);
CREATE TABLE IF NOT EXISTS capabilities (
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    action TEXT NOT NULL,
    description TEXT NOT NULL,
    schema_json TEXT NOT NULL,
    observed_at INTEGER NOT NULL,
    PRIMARY KEY(account_id, action)
);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(text, content='messages', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF text ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO messages_fts(rowid, text) VALUES (new.id, new.text);
END;
PRAGMA user_version = 1;
