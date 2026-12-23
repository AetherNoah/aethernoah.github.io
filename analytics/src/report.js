import { isIP } from 'node:net';

const day = 86400000;
const offset = 8 * 3600000;
const events = {
  all: '1', view: "kind='view'", section: "kind='section'",
  cv: "kind IN ('cv_open','cv_download')", cv_download: "kind='cv_download'", cv_open: "kind='cv_open'"
};

export async function report(db, filter, now = Date.now()) {
  if (!filter || ![1,7,30].includes(filter.days) || !Object.hasOwn(events, filter.kind) ||
      typeof filter.query !== 'string' || filter.query.length > 200 ||
      (filter.ip && !isIP(filter.ip)) || (filter.before && !Number.isSafeInteger(filter.before))) {
    return new Response(null, { status:400 });
  }
  const start = Math.floor((now + offset) / day) * day - offset - (filter.days - 1) * day;
  const where = ['at >= ?', events[filter.kind]];
  const args = [start];
  if (filter.academic) where.push("network IN ('高校','科研机构','科研教育网')");
  if (filter.ip) { where.push('ip = ?'); args.push(filter.ip); }
  if (filter.query.trim()) {
    where.push(`instr(lower(org || ' AS' || coalesce(asn,'') || ' ' || ip || ' ' || path || ' ' || ref || ' ' || city || ' ' || network), lower(?)) > 0`);
    args.push(filter.query.trim());
  }
  const from = ' FROM events WHERE ' + where.join(' AND ');
  const counts = `coalesce(sum(kind='view'),0) AS views,
    count(DISTINCT ip) AS ips,
    coalesce(sum(kind='cv_open'),0) AS opens,
    coalesce(sum(kind='cv_download'),0) AS downloads`;
  const details = db.prepare(`SELECT *, (SELECT count(*) FROM events AS history
      WHERE history.ip=events.ip AND history.at >= ? AND history.kind='view') AS ip_views`
      + from + (filter.before ? ' AND id < ?' : '') + ' ORDER BY id DESC LIMIT 51')
    .bind(start, ...args, ...(filter.before ? [filter.before] : []));
  const [totals, daily, networks, rows] = await db.batch([
    db.prepare('SELECT count(*) AS total, ' + counts + from).bind(...args),
    db.prepare(`SELECT date(at / 1000, 'unixepoch', '+8 hours') AS date, ${counts}` + from + ' GROUP BY date ORDER BY date').bind(...args),
    db.prepare('SELECT org, network, asn, ' + counts + from +
      " AND org <> '' GROUP BY org, network, asn ORDER BY views DESC, opens + downloads DESC, org LIMIT 6").bind(...args),
    details
  ]);
  return Response.json({
    start, totals: totals.results[0], daily: daily.results, networks: networks.results,
    rows: rows.results.slice(0,50), more: rows.results.length > 50
  });
}

export async function clean(db, now = Date.now()) {
  await db.batch([
    db.prepare('DELETE FROM events WHERE at < ?').bind(now - 30 * day),
    db.prepare('DELETE FROM sessions WHERE expires <= ?').bind(now)
  ]);
}
