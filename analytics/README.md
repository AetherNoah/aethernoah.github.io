# Private site analytics

The public Astro build sends events only when the repository variable `PUBLIC_ANALYTICS_ORIGIN` is set and the browser origin is the production site. Clear the variable and rebuild Pages to disable collection. The Worker is deployed separately. No login credentials, D1 identifiers, raw request logs or exports belong in Git.

## Development

From this directory with Node 24, run the following commands.

```sh
npm ci
npm test
npm run check
npx wrangler d1 migrations apply DB --local
```

For a local login, put the lowercase SHA-256 hex digest of a random throwaway password in `.dev.vars` as `ADMIN_HASH`, then run `npm run dev`. Open the local address and use the original password. The local binding has a placeholder ID. Local D1 is separate from production.

## Deployment and maintenance

1. Authenticate with Wrangler. Copy `wrangler.json` to the ignored `wrangler.production.json`. Replace the zero UUID with the ID of the existing `haoran-visits` database from `npx wrangler d1 list`. Use the existing database for upgrades.
2. Run `npx wrangler d1 migrations apply DB --remote -c wrangler.production.json`, then `npx wrangler deploy -c wrangler.production.json`. Deployments keep the existing secret.
3. On first use or rotation, generate a random 32-byte password encoded as base64url, store it in a password manager, and enter only its SHA-256 hex digest at `npx wrangler secret put ADMIN_HASH -c wrangler.production.json`. The password must have high entropy. Rotating it invalidates all sessions. Missing secrets disable the service.
4. Verify the login, then set `PUBLIC_ANALYTICS_ORIGIN` to the HTTPS Worker origin without a trailing slash and rebuild the Pages workflow. The site sends data only to the configured Worker. It never needs the admin secret.

The dashboard uses Beijing calendar dates. The IP count includes any matching event. Per-IP view counts span all views in the chosen date range. A network label is a name-based estimate. Shared backbones cannot identify an individual or a campus. Clicks do not confirm PDF delivery.

The collector accepts anonymous events. Origin checks and per-location limits reduce noise but cannot prove that an event came from a real visitor. The hourly cron removes events older than 30 days and expired sessions. Check Worker cron status and D1 usage periodically. D1 point-in-time recovery may retain deleted records for the backup window. For verified deletion requests, remove only matching rows from the private database. Avoid placing private data in URLs, issues or commit messages.
