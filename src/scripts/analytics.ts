const preference = 'haoran:opt-out';

function privacySignal() {
  const nav = navigator as Navigator & { globalPrivacyControl?: boolean };
  return nav.globalPrivacyControl === true || nav.doNotTrack === '1';
}

function optedOut() {
  try { return privacySignal() || localStorage.getItem(preference) === '1'; }
  catch { return true; }
}

export function setupPreference(button: HTMLButtonElement, status: HTMLElement) {
  const show = () => {
    button.disabled = privacySignal();
    button.textContent = optedOut() ? 'Allow analytics' : 'Turn off analytics';
    status.textContent = privacySignal() ? 'Off by browser preference.' :
      optedOut() ? 'Analytics are off in this browser.' : 'Analytics are on in this browser.';
  };
  button.onclick = () => {
    try {
      if (optedOut()) localStorage.removeItem(preference);
      else localStorage.setItem(preference, '1');
      show();
    } catch { status.textContent = 'Browser storage is unavailable. Analytics stay off.'; }
  };
  show();
}

export function startAnalytics() {
  const settings = document.querySelector<HTMLElement>('[data-collector]')?.dataset;
  if (!settings?.collector || location.origin !== 'https://aethernoah.github.io' || window.top !== window) return;
  const url = settings.collector + '/event';
  let ref = '';
  try { if (document.referrer) ref = new URL(document.referrer).hostname; } catch { /* no valid referrer */ }
  function send(kind: 'view' | 'section' | 'cv_open' | 'cv_download', path = settings?.path) {
    if (optedOut()) return;
    // Keep the original navigation and PDF download independent of the request.
    void fetch(url, {
      method: 'POST', credentials: 'omit', keepalive: true, referrerPolicy: 'no-referrer',
      body: JSON.stringify({ kind, path, ref })
    }).catch(() => {});
  }
  const view = () => send('view');
  if ('prerendering' in document && document.prerendering) {
    document.addEventListener('prerenderingchange', view, { once: true });
  } else view();
  window.addEventListener('pageshow', event => { if (event.persisted) view(); });
  function onClick(event: MouseEvent) {
    if (!event.isTrusted || event.defaultPrevented || event.button !== (event.type === 'auxclick' ? 1 : 0)) return;
    const link = event.target instanceof Element ? event.target.closest<HTMLAnchorElement>('a[href]') : null;
    if (!link || link.origin !== location.origin) return;
    if (link.pathname === settings?.cv) {
      send(link.hasAttribute('download') ? 'cv_download' : 'cv_open');
    } else if (link.pathname === '/' && /^#(research|projects|notebook|fragments)$/.test(link.hash)) {
      send('section', '/' + link.hash);
    }
  }
  document.addEventListener('click', onClick);
  document.addEventListener('auxclick', onClick);
}
