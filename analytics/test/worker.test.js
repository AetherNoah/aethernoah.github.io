import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { readFileSync } from 'node:fs';
import worker from '../src/worker.js';
import { networkType } from '../src/events.js';
import { report, clean } from '../src/report.js';

const origin = 'https://example.workers.dev';
const site = 'https://aethernoah.github.io';
const password = randomUUID();
const sample = {kind:'view', path:'/cv/', ref:'example.com'};
const filter = {days:7,kind:'all',query:''};

function fixture() {
  const db = new DatabaseSync(':memory:');
  db.exec(readFileSync(new URL('../migrations/0001_visits.sql',import.meta.url),'utf8'));
  const limit = () => ({success:true});
  const env = {
    ADMIN_HASH:createHash('sha256').update(password).digest('hex'),
    WRITE_LIMIT:{limit}, LOGIN_LIMIT:{limit},
    DB:{
      prepare(sql) {
        const s = db.prepare(sql);
        return { bind: (...p) => ({ first:()=>s.get(...p),run:()=>s.run(...p),all:()=>s.all(...p) }) };
      },
      batch(list) { return list.map(stmt=>({results:stmt.all()})); }
    }
  };
  const post = (path, data, extra={}) => {
    const body = typeof data === 'string' ? data : JSON.stringify(data);
    const req = new Request(origin+path,{method:'POST',body,headers:{
      Origin:path==='/event' ? site : origin,
      'Content-Length':String(Buffer.byteLength(body)),
      'User-Agent':'Macintosh Safari/605.1',
      'CF-Connecting-IP':'2001:db8::1',...extra
    }});
    req.cf={asOrganization:'Example University',asn:64500,city:'Test city'};
    return worker.fetch(req,env);
  };
  return {env,db,post};
}

test('login, private data, invalid credentials, logout, expiry and disabled deployment',async()=>{
  const {env,post,db}=fixture();
  assert.equal((await post('/report',filter)).status,401);
  assert.equal((await post('/login','password=wrong')).status,401);
  assert.equal((await post('/login','password='+password,{Origin:site})).status,403);
  const login=await post('/login','password='+password);
  assert.equal(login.status,303);
  const cookie=login.headers.get('set-cookie');
  assert.match(cookie,/HttpOnly; Secure; SameSite=Strict/);
  const headers={Cookie:cookie.split(';')[0]};
  await post('/event',sample,{'X-Forwarded-For':'203.0.113.45'});
  const response=await post('/report',filter,headers);
  assert.match(response.headers.get('cache-control'),/no-store/);
  assert.equal(response.headers.get('access-control-allow-origin'),null);
  const data=await response.json();
  assert.equal(data.rows[0].ip,'2001:db8::1');
  assert.equal(data.rows[0].device,'macOS · Safari');
  assert.equal(data.networks[0].network,'高校');
  assert.equal((await post('/report',filter,{...headers,Origin:site})).status,403);
  await post('/logout','',headers);
  assert.equal((await post('/report',filter,headers)).status,401);
  const again=await post('/login','password='+password);
  db.exec('UPDATE sessions SET expires=1');
  assert.equal((await post('/report',filter,{Cookie:again.headers.get('set-cookie')})).status,401);
  delete env.ADMIN_HASH;
  assert.equal((await post('/event',sample)).status,503);
});

test('collection accepts limited fields, honors opt-out and rate limits',async()=>{
  const {post,env,db}=fixture();
  assert.equal((await post('/event',sample,{Origin:'https://other.example'})).status,403);
  for (const change of [{ip:'192.0.2.3'},{path:'/cv/?k=key'},{ref:'example.com/x'},{path:'/privacy/'},{kind:'bad'}]) {
    assert.equal((await post('/event',{...sample,...change})).status,400);
  }
  for (const headers of [{'Sec-GPC':'1'},{DNT:'1'},{'User-Agent':'Googlebot/2.1'}]) {
    assert.equal((await post('/event',sample,headers)).status,204);
  }
  env.WRITE_LIMIT.limit = () => ({success:false});
  assert.equal((await post('/event',sample)).status,429);
  assert.equal(db.prepare('SELECT count(*) n FROM events').get().n,0);
});

test('Beijing date boundaries, CV counts, filtering, pagination and cleanup',async()=>{
  const {post,env,db}=fixture();
  const now=Date.parse('2026-12-22T16:02:00Z');
  for (const kind of ['view','cv_open','cv_download']) await post('/event',{...sample,kind});
  db.exec(`UPDATE events SET at=${now}; UPDATE events SET at=${now-180000} WHERE kind='view'`);
  const query=async changes=>(await report(env.DB,{...filter,...changes},now)).json();
  assert.deepEqual((await query({})).totals,{views:1,ips:1,opens:1,downloads:1,total:3});
  assert.equal((await query({days:1})).totals.views,0);
  assert.equal((await query({kind:'cv',academic:true,query:'example uni'})).totals.total,2);
  assert.equal((await query({ip:'192.0.2.101'})).totals.total,0);
  assert.equal((await query({query:"' OR 1=1 --"})).totals.total,0);
  assert.deepEqual((await query({})).daily.map(row=>row.date),['2026-12-22','2026-12-23']);
  for(let i=0;i<50;i++) await post('/event',sample);
  const page=await query({});
  assert.equal(page.more,true);
  assert.equal((await query({before:page.rows.at(-1).id})).rows.length,3);
  db.exec("UPDATE events SET at=0 WHERE kind='cv_open'; INSERT INTO sessions VALUES('expired',1)");
  await clean(env.DB,now);
  assert.equal(db.prepare('SELECT count(*) n FROM events').get().n,52);
  assert.equal(db.prepare('SELECT count(*) n FROM sessions').get().n,0);
});

test('shared academic backbones, universities and carriers are distinct',()=>{
  assert.equal(networkType('China Education and Research Network Center'),'科研教育网');
  assert.equal(networkType('Massachusetts Institute of Technology'),'高校');
  assert.equal(networkType('Chinese Academy of Sciences'),'科研机构');
  assert.equal(networkType('China Telecom'),'运营商');
  assert.equal(networkType('Amazon.com, Inc.'),'云及数据中心');
  assert.equal(networkType(''),'其他或未知');
});
