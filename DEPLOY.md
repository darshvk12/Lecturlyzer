# Put Lecturyzer online for free

This suits a portfolio: one or two visitors at a time. None of the four services should ask for a card on their free plans.

| Part | Service | Why |
| --- | --- | --- |
| Website | Vercel | Always awake, so the site and its galaxies open straight away |
| Server | Render | Runs the Python code. It sleeps after 15 quiet minutes and takes about a minute to wake |
| Database | Neon (Postgres) | Keeps accounts, notes and recordings, because Render wipes its disk whenever it sleeps |
| Speech | Groq (Whisper) | The local speech model needs about 1.5 GB of memory; Render's free plan has 512 MB |

Never put a key in the repository or in a chat. Paste keys only into Render.

## Steps

1. **Neon** (neon.com): create a project, press Connect and copy the connection string. It starts with `postgresql://`. Singapore is closest to the Render region in `render.yaml`.
2. **Groq** (console.groq.com): open API Keys, create one and copy it.
3. **Render** (render.com): New, Blueprint, choose this repository. Paste the Neon string into `DATABASE_URL` and the Groq key into `ASR_API_KEY`, then apply. The first build takes a few minutes. When it's live, open `/health` at the address Render shows; it should say `ok`.
4. **Vercel** (vercel.com): Add New, Project, import this repository, name it `lecturyzer` and deploy. `vercel.json` holds every setting.

## If a name was taken

- Render gave a different address: change `https://lecturyzer-api.onrender.com` in `vercel.json`.
- Vercel gave a different address: change `SITE_URL` in `render.yaml` and in Render's Environment page. Several addresses can be listed with commas. If it's wrong, the site opens but logging in says "Requests from other sites are not allowed".

## Limits of the public copy

25 MB and 30 minutes a recording, 5 lectures a person, 40 in total, 25 new accounts a day. They are in `utils/hosted.py`. Recordings are kept as small MP3s so the free database lasts.

## Tests

`pytest` uses SQLite. To run everything against Postgres, set `TEST_DATABASE_URL` to an empty **local** database; its tables are dropped.
