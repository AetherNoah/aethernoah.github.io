import { client } from './client.js';

export function render(authorized, message = '', status = 200) {
  const nonce = crypto.randomUUID();
  return new Response(`<!doctype html><html lang="zh-CN"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>${authorized ? '访问记录' : '登录'} · Haoran Qian</title>
    <style nonce="${nonce}">${css}</style>
  </head><body>${authorized ? dashboard + '<script nonce="' + nonce + '">' + client + '</script>' : login(message)}
  </body></html>`, {
    status, headers:{
      'Content-Type':'text/html; charset=utf-8',
      'Content-Security-Policy':`default-src 'none'; script-src 'nonce-${nonce}'; style-src 'nonce-${nonce}'; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'`
    }
  });
}

const brand = '<div class="brand"><b>haoran<span>.</span></b> <small>个人主页  /  私人统计</small></div>';
const login = message => `<main id="login">${brand}
  <h1>站主登录</h1>
  <form method="post" action="/login">
    <input type="hidden" name="username" value="owner" autocomplete="username">
    <label for="password">访问密钥</label>
    <input id="password" type="password" name="password" required autofocus autocomplete="current-password">
    <button class="primary">登录</button>
    <p role="alert">${message}</p>
  </form></main>`;

const dashboard = `<header>${brand}<form method="post" action="/logout"><button>退出登录</button></form></header>
<main>
  <div class="heading"><div><h1>访问记录</h1><small>北京时间 · 保留 30 天</small></div>
  <div class="controls"><select aria-label="日期范围" id="days"><option value="1">今天</option><option value="7" selected>近 7 天</option><option value="30">近 30 天</option></select><button id="refresh">刷新</button></div></div>
  <form id="filters">
    <input id="query" type="search" maxlength="200" aria-label="搜索" placeholder="机构、ASN、IP、页面或来源">
    <select id="kind" aria-label="事件类型">
      <option value="all">全部记录</option><option value="view">页面浏览</option><option value="section">首页分区点击</option>
      <option value="cv">所有 CV 点击</option><option value="cv_open">打开 CV</option><option value="cv_download">点击下载 CV</option>
    </select>
    <label><input id="academic" type="checkbox"> 高校与科研网络</label>
    <button class="primary">搜索</button><button type="button" id="reset">重置</button>
  </form>
  <div id="focus" hidden>正在查看同一 IP 的访问轨迹　<button id="unfocus"></button></div>
  <p id="message" role="status"></p>
  <div id="results" hidden>
    <section class="stats">
      <div>页面浏览<strong id="views"></strong></div><div>独立 IP<strong id="ips"></strong></div>
      <div>打开 CV<strong id="opens"></strong></div><div>点击下载 CV<strong id="downloads"></strong></div>
    </section>
    <div class="summary">
      <section><h2>每日趋势</h2><small><i></i>页面浏览　<i class="red"></i>CV 点击</small>
        <div id="chart"></div><div id="axis"></div><p id="point"></p>
      </section>
      <section><h2>网络归属</h2><small>按浏览量排序 · 前 6 个网络</small>
        <table><thead><tr><th>登记名称</th><th>浏览</th><th>IP</th><th>CV</th></tr></thead><tbody id="orgs"></tbody></table>
      </section>
    </div>
    <p class="note">网络类型由 ASN 登记名称推测。共享网络、VPN 和代理会影响判断，同一 IP 可能对应多人。CV 点击不代表已下载或阅读。</p>
    <section><div class="heading"><h2>访问明细</h2><small id="count"></small></div>
      <div class="scroll"><table class="details"><thead><tr><th>时间 ↓</th><th>操作 / 页面</th><th>IP / 地区</th><th>机构 / 网络</th><th>来源 / 设备</th></tr></thead>
      <tbody id="records"></tbody></table></div>
      <p id="empty" hidden>这个范围内还没有记录。</p>
      <button id="more" hidden>加载更早的记录</button>
    </section>
  </div>
</main>`;

const css = `
:root{--paper:#f8f6f0;--ink:#252823;--muted:#646a63;--line:#d9dbd1;--green:#315b4a;--red:#b55336;--serif:Georgia,"Songti SC","SimSun",serif}
*{box-sizing:border-box}
body{margin:auto;padding:0 5% 60px;max-width:1490px;background:var(--paper);color:var(--ink);font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif}
header,.heading,.brand,.controls,#filters{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.heading{justify-content:space-between}
header{padding:22px 0;border-bottom:1px solid var(--line)}
.brand b{font:600 29px var(--serif);letter-spacing:-1.2px}
.brand span,.stats div:nth-child(n+3) strong,#message,#login p{color:var(--red)}
.brand small{padding-left:13px;border-left:1px solid var(--line);letter-spacing:.1em}
small,.note,#point{color:var(--muted);font-size:13px}
h1,h2{font-family:var(--serif);margin:0;font-weight:600}
h1{font-size:36px;letter-spacing:.03em}h2{font-size:21px}
main>.heading{margin:32px 0 24px}
input,select,button{color:inherit;font:inherit;border-radius:5px;padding:8px 13px;background:#fffdf8;border:1px solid #c8cbc0;max-width:100%}
button,select,label{cursor:pointer}button:hover{border-color:var(--green);background:#edf1e9}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--green);outline-offset:3px}
button:disabled{opacity:.6}
.primary{background:var(--green);border-color:var(--green);color:white}
.primary:hover{background:#244535}
#login{width:min(390px,100%);margin:18vh auto 0}
#login h1{border-top:1px solid var(--line);margin:22px 0;padding-top:32px}
#password,#login button{width:100%;margin:8px 0}
#filters input[type=search]{flex:1;min-width:225px}
input[type=checkbox]{accent-color:var(--green)}
#focus{margin-top:15px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid var(--line);margin:24px 0 30px;padding:24px 0;row-gap:16px}
.stats div{border-left:1px solid var(--line);padding-left:12%;color:var(--muted)}
.stats div:first-child{border:0;padding-left:0}
strong{display:block;font:40px/1.2 var(--serif);margin-top:6px;color:var(--green);font-variant-numeric:tabular-nums}
.summary{display:grid;grid-template-columns:1fr 1fr;gap:5%;align-items:start}
section{min-width:0}
i{display:inline-block;width:9px;height:9px;background:var(--green);margin-right:6px;border-radius:1px}
.red{background:var(--red)}
#chart{display:flex;height:171px;margin-top:26px;border-block:1px solid var(--line);background:repeating-linear-gradient(0deg,transparent 0 54px,#e4e5dd 55px 56px)}
#chart button{flex:1;min-width:0;border:0;border-radius:0;padding:0;display:flex;justify-content:center;align-items:end;background:transparent;gap:2%}
#chart button:hover,#chart .chosen{background:#e8ece3}
#chart i{margin:0;width:36%;max-width:27px;border-radius:2px 2px 0 0}
#point{font-variant-numeric:tabular-nums}
#axis{display:flex;justify-content:space-between;color:var(--muted);font:12px/2.3 system-ui}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin-top:14px}
th,td{border-bottom:1px solid var(--line);text-align:left;padding:11px 12px 11px 0;vertical-align:top}
th{font-weight:500;color:var(--muted);font-size:12px;white-space:nowrap}
td{overflow-wrap:anywhere}
td small{display:block;font-size:12px;margin-top:3px}
td button{border:0;background:none;padding:0;color:var(--green);text-align:left;overflow-wrap:anywhere}
td button:hover{text-decoration:underline}
.summary td{padding-block:6px}.summary td:not(:first-child){width:12%}
.note{margin:20px 0 32px}
.scroll{overflow:auto}
.details{table-layout:fixed;min-width:865px}
.details th:first-child{width:124px}.details th:nth-child(4){width:26%}
.details td{padding-block:15px}
.details button,.time{font:13px/1.65 Consolas,monospace}
.cv{color:var(--red)}
#more{margin-top:22px}
@media(max-width:800px){
  .summary{grid-template-columns:1fr;gap:15px}
  .stats{grid-template-columns:1fr 1fr}
  .stats div:nth-child(3){border:0;padding-left:0}
  strong{font-size:32px}
  h1{font-size:29px}
  .brand small{font-size:11px;letter-spacing:0}
  .controls,#filters{gap:8px}
  #filters{display:grid;grid-template-columns:1fr 1fr}
  #filters label{text-align:center}
  #query{grid-column:1/-1;min-width:0!important}
  input,button,select{padding:8px 10px}
  .details{min-width:0}
  .details thead{display:none}
  .details tr{display:grid;grid-template-columns:100px 1fr;gap:5px 10px;padding:14px 0;border-top:1px solid var(--line)}
  .details td{border:0;padding:0;min-width:0}
  .details td:nth-child(n+3){grid-column:1/-1}
  td small{display:inline;margin-left:7px}
  .details .time small{display:block;margin:0}
  .details td:nth-child(2) small{display:block;margin:0}
}
`;
