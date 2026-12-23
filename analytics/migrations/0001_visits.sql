CREATE TABLE events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('view', 'section', 'cv_open', 'cv_download')),
  path TEXT NOT NULL,
  ref TEXT NOT NULL,
  ip TEXT NOT NULL,
  country TEXT NOT NULL,
  region TEXT NOT NULL,
  city TEXT NOT NULL,
  asn INTEGER,
  org TEXT NOT NULL,
  network TEXT NOT NULL,
  device TEXT NOT NULL
);
CREATE INDEX events_at ON events(at);
CREATE INDEX events_ip ON events(ip, at);

CREATE TABLE sessions (
  digest TEXT PRIMARY KEY,
  expires INTEGER NOT NULL
);
