# API Reference: Limits and Conventions

## Rate limits

API requests are limited per workspace:

- Starter: 60 requests per minute
- Team: 600 requests per minute
- Business: 3,000 requests per minute
- Enterprise: custom limits set in the contract

When a limit is exceeded, the API responds with HTTP status 429 and a Retry-After header that says how many seconds to wait.

## Request size

The maximum request body is 10 MB. File uploads larger than 10 MB must use the multipart upload endpoint, which accepts files up to 5 GB.

## API keys

API keys are created by workspace admins. Each key expires after one year and must be rotated before then. A workspace can have up to 20 active keys.

## Pagination

List endpoints return 25 items per page by default. Use the limit parameter to request up to 100 items per page, and the cursor value from the response to fetch the next page.

## Webhooks

Webhook deliveries that fail are retried 5 times with exponential backoff over 24 hours. Each delivery is signed with an HMAC-SHA256 signature in the X-Northwind-Signature header.

## Versioning

The API uses date-based versions, sent in the Northwind-Version header. Deprecations are announced at least 12 months before a version is switched off.
