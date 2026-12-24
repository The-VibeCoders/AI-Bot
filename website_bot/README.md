# Standalone Website Inquiry Bot

Strictly answers **client**, **job-hunter**, and **general inquiry** questions for websites.
Refuses sensitive, private, jailbreak, and off-topic requests before and after calling the LLM.
Zero imports from the main `app/` package.

## Quick Local Run
```bash
cp website_bot/.env.example website_bot/.env
# Add WEBSITE_BOT_LLM_API_KEY in your shell or .env
.venv/bin/python -m uvicorn website_bot.main:app --host 127.0.0.1 --port 8100
```
Open `http://127.0.0.1:8100/admin`.

## Deploy to Render (Recommended — HTTPS URL in ~3 min)
1. Push this repository to GitHub.
2. In Render: **New → Web Service → Connect repo**.
3. Configure:
   - **Root Directory:** `website_bot`
   - **Runtime:** `Docker`
   - **Health Check Path:** `/health`
4. Add Environment Variables:
   - `WEBSITE_BOT_LLM_API_KEY` = your Groq or OpenAI key
   - `WEBSITE_BOT_LLM_BASE_URL` = `https://api.groq.com/openai/v1`
   - `WEBSITE_BOT_LLM_MODEL` = `llama-3.1-8b-instant`
   - `WEBSITE_BOT_IP_SALT` = random secret string
   - `WEBSITE_BOT_AUTH_REQUIRED` = `true`
   - `WEBSITE_BOT_COOKIE_SECURE` = `true`
   - `WEBSITE_BOT_DATA_DIR` = `/srv/data`
5. *(Recommended for production)* Attach a **Persistent Disk** mounted at `/srv/data` so your bots, FAQs, and admin login survive redeploys.
6. After deploy, open `https://<your-service>.onrender.com/admin`:
   - Create your owner account
   - Create your bot (e.g. `KD Devio`)
   - Set **Allowed Origins** to `https://kddevio.vercel.app`
   - Add approved **Client / Job / Inquiry** entries
   - Copy the **new** `pk_live_...` key and embed snippet using `https://<your-service>.onrender.com/static/widget.js`

## Embed on a Website
Plain HTML:
```html
<script src="https://<your-service>.onrender.com/static/widget.js" data-key="pk_live_..." async></script>
```

Next.js (`app/layout.tsx`):
```tsx
import Script from "next/script";

<Script
  src="https://<your-service>.onrender.com/static/widget.js"
  data-key="pk_live_..."
  strategy="afterInteractive"
/>
```

## Deploy to Railway / Docker
- **Railway:** New Project → Deploy from GitHub → Settings → Root Directory = `website_bot` (Railway auto-detects `Dockerfile` and sets `PORT`). Add the same env vars above + a Volume at `/srv/data`.
- **Docker:**
  ```bash
  docker build -t website-inquiry-bot ./website_bot
  docker run -p 8100:8100 -v $(pwd)/wb_data:/srv/data \
    -e WEBSITE_BOT_LLM_API_KEY="your-key" \
    -e WEBSITE_BOT_IP_SALT="random-secret" \
    -e WEBSITE_BOT_COOKIE_SECURE="false" \
    website-inquiry-bot
  ```
