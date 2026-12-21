# Huggi Web — foundation

This folder contains the first responsive web UI foundation for Huggi Web.

## Current stage
- Responsive desktop layout with a left navigation rail.
- Mobile layout with a compact header and bottom navigation.
- Huggi dark visual language and the existing Create / Gallery / Chat / Settings information architecture.
- The UI intentionally does not send API requests, store API tokens, or pretend authentication/generation is working yet.

## Planned architecture
- Frontend: this static `web/` directory, deployed to Cloudflare Pages.
- Authentication and user profiles: Supabase Auth (separate project for Huggi Web).
- User data: Supabase Postgres with Row Level Security; every row is scoped to the authenticated user.
- API: existing FastAPI service on Render, extended to verify Supabase access tokens.
- Personal Hugging Face credentials: encrypted server-side; never returned to the browser and never shared between users.
- Generation: the authenticated user's own Hugging Face token and selected Space. No shared generator-account pool for public users.
- Images and generation history: private per-user records; storage provider/quotas to be finalized before enabling public generation.

## Cloudflare Pages
Create a Pages project from this repository and set the production branch to `huggi-web-foundation` for preview, or `main` after merging. Set the build output directory to `web`; no build command is required for this static first stage.

A custom domain must be purchased separately. Cloudflare Pages hosting and DNS can be used on the free plan; domain registration/renewal is not free.

## Security requirements before public launch
1. Add Supabase Auth and email verification / abuse protection.
2. Verify Supabase JWTs in FastAPI; remove browser use of the shared `HUGGI_API_KEY`.
3. Store each user's Hugging Face token encrypted with a server-only key and associate it with the authenticated user ID.
4. Add per-user authorization checks and database isolation tests.
5. Add rate limits, request size limits, generation timeouts, and usage visibility.
6. Never log tokens or include them in API responses.
