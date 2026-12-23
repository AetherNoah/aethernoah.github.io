import { timingSafeEqual, createHash, randomBytes } from 'node:crypto';
import { Buffer } from 'node:buffer';
import { collect } from './events.js';
import { report, clean } from './report.js';
import { render } from './ui.js';

const cookie = '__Host-visit-session';
const ttl = 8 * 60 * 60;
const digest = str => createHash('sha256').update(str).digest('hex');
const empty = status => new Response(null, { status });

function redirect(token) {
  return new Response(null, { status:303, headers:{
    Location: '/', 'Set-Cookie': `${cookie}=${token}; Path=/; HttpOnly; Secure; SameSite=Strict; Max-Age=${token ? ttl : 0}`
  }});
}

async function route(req, env) {
  const url = new URL(req.url);
  const path = url.pathname;
  const post = req.method === 'POST';
  if (!/^[0-9a-f]{64}$/.test(env.ADMIN_HASH || '')) return empty(503);
  if (post && (!req.headers.has('Content-Length') || Number(req.headers.get('Content-Length')) > 2048)) return empty(413);
  if (path === '/event') return collect(req, env);
  if (path === '/robots.txt') return new Response('User-agent: *\nDisallow: /');
  if (post && req.headers.get('Origin') !== url.origin) return empty(403);
  if (post && path === '/login') {
    const key = req.headers.get('CF-Connecting-IP') || 'unknown';
    if (!(await env.LOGIN_LIMIT.limit({key})).success) return render(false, '尝试次数过多，请稍后再试。', 429);
    const form = new URLSearchParams(await req.text());
    const hash = digest(form.get('password') || '');
    if (!timingSafeEqual(Buffer.from(hash), Buffer.from(env.ADMIN_HASH))) {
      return render(false, '访问密钥不正确。', 401);
    }
    const token = randomBytes(32).toString('hex');
    await env.DB.prepare('INSERT INTO sessions (digest,expires) VALUES (?,?)')
      .bind(digest(token + env.ADMIN_HASH), Date.now() + ttl * 1000).run();
    return redirect(token);
  }

  const token = req.headers.get('Cookie')?.match(/(?:^|;\s*)__Host-visit-session=([0-9a-f]{64})(?:;|$)/)?.[1];
  const id = token && digest(token + env.ADMIN_HASH);
  if (post && path === '/logout') {
    if (id) await env.DB.prepare('DELETE FROM sessions WHERE digest=?').bind(id).run();
    return redirect('');
  }
  const authorized = id && await env.DB.prepare('SELECT 1 FROM sessions WHERE digest=? AND expires>?')
    .bind(id, Date.now()).first();
  if (path === '/' && req.method === 'GET') return render(Boolean(authorized));
  if (post && path === '/report') {
    if (!authorized) return empty(401);
    return report(env.DB, await req.json().catch(() => null));
  }
  return empty(404);
}

export default {
  async fetch(req, env) {
    let res;
    try { res = await route(req, env); }
    catch { res = empty(500); }
    res.headers.set('Cache-Control','private, no-store');
    res.headers.set('Referrer-Policy','same-origin');
    res.headers.set('X-Robots-Tag','noindex, nofollow, noarchive');
    res.headers.set('X-Content-Type-Options','nosniff');
    res.headers.set('X-Frame-Options','DENY');
    return res;
  },
  async scheduled(_event, env) { await clean(env.DB); }
};
