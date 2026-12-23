export const client = String.raw`
const $ = id => document.getElementById(id);
const dates = ms => new Date(ms + 8 * 3600000).toISOString();
const labels = {view:'浏览页面',section:'点击分区',cv_open:'打开 CV',cv_download:'点击下载 CV'};
const regions = new Intl.DisplayNames('zh-CN', {type:'region'});
let ip = '', cursor = null, current = null, pending;

function add(parent, tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  parent.append(el);
  return el;
}
function reset() {
  $('filters').reset();
  ip = '';
}
function details(row) {
  const tr = add($('records'),'tr');
  const stamp = dates(row.at);
  add(add(tr,'td',stamp.slice(5,10),'time'),'small',stamp.slice(11,19));
  const operation = add(tr,'td',labels[row.kind],row.kind.startsWith('cv') ? 'cv' : '');
  add(operation,'small',row.path);
  const address = add(tr,'td');
  const link = add(address,'button',row.ip);
  link.title = '查看同一 IP 的全部操作';
  if (row.ip_views > 1) add(address,'small','浏览 ' + row.ip_views + ' 次');
  link.onclick = () => { reset(); ip = row.ip; load(); window.scrollTo(0,0); };
  const country = /^[A-Z]{2}$/.test(row.country) ? regions.of(row.country) : '';
  const place = [...new Set([country,row.region,row.city].filter(Boolean))].join(' · ');
  add(address,'small',place || '位置未知');
  const org = add(tr,'td',row.org || '未知网络');
  add(org,'small',row.network + (row.asn ? ' · AS' + row.asn : ''));
  const source = row.ref === 'aethernoah.github.io' ? '站内' : row.ref || '直接或未知';
  add(add(tr,'td',source),'small',row.device);
}
function overview(data) {
  for (const field of ['views','ips','downloads','opens']) $(field).textContent = data.totals[field];
  $('count').textContent = data.totals.total + ' 条 · 点击 IP 查看轨迹';
  $('empty').hidden = data.totals.total > 0;
  $('orgs').replaceChildren();
  if (!data.networks.length) add(add($('orgs'),'tr'),'td','暂无网络信息').colSpan = 4;
  for (const net of data.networks) {
    const tr = add($('orgs'),'tr');
    const cell = add(tr,'td');
    const name = add(cell,'button', net.org);
    name.title = '按网络名称筛选';
    name.onclick = () => { $('query').value = net.org; load(); };
    add(cell,'small',net.network + (net.asn ? ' · AS' + net.asn : ''));
    for (const count of [net.views,net.ips,net.opens+net.downloads]) add(tr,'td',count);
  }
  $('chart').replaceChildren();
  $('axis').replaceChildren();
  const peak = Math.max(1,...data.daily.flatMap(d => [d.views,d.opens+d.downloads]));
  for (let i=0; i<current.days; i++) {
    const date = dates(data.start + i*86400000).slice(0,10);
    if (current.days < 8 || i % 6 === 0 || i === current.days-1) add($('axis'),'span',date.slice(5));
    const d = data.daily.find(r => r.date === date) || {views:0,opens:0,downloads:0};
    const button = add($('chart'),'button');
    const text = date + '　浏览 ' + d.views + '　打开 ' + d.opens + '　点击下载 ' + d.downloads;
    button.setAttribute('aria-label',text);
    const select = () => {
      $('point').textContent = text;
      $('chart').querySelector('.chosen')?.classList.remove('chosen');
      button.classList.add('chosen');
    };
    button.onclick = button.onfocus = button.onmouseenter = select;
    const size = n => n ? Math.max(2,n/peak*96)+'%' : '0';
    add(button,'i').style.height = size(d.views);
    add(button,'i',null,'red').style.height = size(d.opens+d.downloads);
    if (i === current.days-1) select();
  }
}
async function load(append=false) {
  pending?.abort();
  const task = pending = new AbortController();
  $('more').disabled = true;
  $('message').textContent = '正在读取…';
  if (!append) {
    $('results').hidden = true;
    $('focus').hidden = !ip;
    $('unfocus').textContent = ip + ' ×';
    current = { days:Number($('days').value), kind:$('kind').value, query:$('query').value, academic:$('academic').checked, ip };
    cursor = null;
  }
  try {
    const res = await fetch('/report',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...current,before:cursor}),signal:task.signal});
    if (res.status===401) return location.replace('/');
    if (!res.ok) throw Error();
    const data = await res.json();
    if (task.signal.aborted) return;
    if (!append) { $('records').replaceChildren(); overview(data); }
    for (const row of data.rows) details(row);
    cursor = data.rows.at(-1)?.id;
    $('more').hidden = !data.more;
    $('results').hidden = false;
    $('message').textContent = '';
  } catch {
    if (!task.signal.aborted) $('message').textContent = '读取失败，请刷新重试。';
  } finally {
    if (!task.signal.aborted) $('more').disabled = false;
  }
}
$('filters').onsubmit = event => { event.preventDefault(); load(); };
$('reset').onclick = () => { reset(); load(); };
$('unfocus').onclick = () => { ip=''; load(); };
$('days').onchange = $('kind').onchange = $('academic').onchange = $('refresh').onclick = () => load();
$('more').onclick = () => load(true);
window.addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
load();
`;
