import { isIP } from 'node:net';

const site = 'https://aethernoah.github.io';
const fields = ['kind', 'path', 'ref'];
const section = /^\/#(research|projects|notebook|fragments)$/;
const page = /^\/(?:[a-zA-Z0-9_%-]+\/)*$/;
const domain = /^[a-z0-9][a-z0-9.-]{0,252}$/i;

export function networkType(name) {
  if (/cernet|cstnet|china education and research|china science and technology network|internet2|janet consortium|geant association|edu(?:cation|cational) (?:and )?research network|教育和科研|教育科研网|科技网/i.test(name)) return '科研教育网';
  if (/universit|universidad|college|polytechnic|politecnico|institute of technology|école|ecole normale|大学|大學|学院|學院|高等学校/i.test(name)) return '高校';
  if (/laborator|research (?:center|centre|institute)|academy of sciences|institute (?:for|of) .*research|科学院|研究所|研究院|实验室/i.test(name)) return '科研机构';
  if (/cloud|amazon|digitalocean|linode|hosting|datacenter|microsoft corporation|google llc|hetzner|aliyun|腾讯云|阿里云/i.test(name)) return '云及数据中心';
  if (/telecom|mobile|unicom|communications|comcast|broadband|verizon|电信|移动|联通/i.test(name)) return '运营商';
  return '其他或未知';
}

function device(ua) {
  const os = /iPhone|iPad|iPod/i.test(ua) ? 'iOS' : /Android/i.test(ua) ? 'Android' :
    /Windows/i.test(ua) ? 'Windows' : /Macintosh/i.test(ua) ? 'macOS' : /Linux/i.test(ua) ? 'Linux' : '其他';
  const browser = /Edg[AiOS]*\//i.test(ua) ? 'Edge' : /Firefox|FxiOS/i.test(ua) ? 'Firefox' :
    /Chrome|CriOS/i.test(ua) ? 'Chrome' : /Safari/i.test(ua) ? 'Safari' : '其他';
  return os + ' · ' + browser;
}

export async function collect(req, env) {
  const headers = req.headers;
  const ip = headers.get('CF-Connecting-IP');
  if (req.method !== 'POST' || headers.get('Origin') !== site || !isIP(ip || '')) return new Response(null, {status: 403});
  const reply = status => new Response(null, {status, headers: {'Access-Control-Allow-Origin': site, 'Vary':'Origin'}});
  const ua = headers.get('User-Agent') || '';
  if (headers.get('Sec-GPC') === '1' || headers.get('DNT') === '1' || /bot\b|crawler|spider|lighthouse|slurp/i.test(ua)) return reply(204);
  if (!(await env.WRITE_LIMIT.limit({key:ip})).success) return reply(429);
  if (!/^text\/plain(?:;|$)/i.test(headers.get('Content-Type') || '')) return reply(415);
  const event = await req.json().catch(() => null);
  if (!event || Object.keys(event).length !== 3 ||
    !fields.every(key => typeof event[key] === 'string')) return reply(400);
  const { kind, path, ref } = event;
  if (!['view','section','cv_open','cv_download'].includes(kind) ||
      path.length > 300 || (kind === 'section' ? !section.test(path) : !page.test(path)) ||
      path.startsWith('/privacy/') || (ref !== '' && !domain.test(ref))) return reply(400);

  const cf = req.cf || {};
  const org = (cf.asOrganization || '').slice(0,200);
  await env.DB.prepare(`INSERT INTO events
    (at,kind,path,ref,ip,country,region,city,asn,org,network,device)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)`)
    .bind(Date.now(), kind, path, ref.toLowerCase(), ip, cf.country || '', cf.region || '', cf.city || '',
      cf.asn || null, org, networkType(org), device(ua)).run();
  return reply(204);
}
