# SentiPulse — Milestone & Handoff

Last updated: 2026-12-07 (Steps 0, 1 and 2 done)

**Current state / next action:** Steps 0-2 are finished, verified and merged into `main`. Next is **Step 3** (slim numpy inference, Gemini client check, domain-shift check against Steam's thumbs). Prerequisites are already met: `STEAM_APPS="1091500:Cyberpunk_2077"` is in the local `.env`, the Supabase project `SentiPulse` exists with the final schema, and `models/sentiment_ann.keras` was trained locally with the same TF 2.22.0 that is installed, so loading it should work. Idea parked until after the Step 3 domain check: send low-confidence predictions (e.g. < 0.5) to Neutral, because the model is biased toward Negative.

---

## 0. How to use this file

**Continuing in a new chat**
1. Attach this file and write: `Continue SentiPulse from Step N. Read milestone.md first.`
2. Paste the *status report* (section 8) of the last finished step, plus any failing output.
3. Ask Claude at the end of each step: `Update milestone.md: mark Step N done, add decisions/deviations.`

**Working in Cline (VS Code + Gemini)**
- One Cline task per step. Start in **Plan mode**, review the plan, then switch to **Act**.
- Cline reads the repo itself. Reference files with `@/path`. No attachment limit.
- Every prompt ends with a *Definition of Done* (commands). Cline must run them and report results.
- Commit after each step: `git add -A && git commit -m "step N: ..."`.

---

## 1. Project summary

SentiPulse is a weekly feedback-intelligence pipeline and web app. Every Monday 06:00 WIB it pulls fresh user feedback from a public source, cleans it, classifies sentiment (Positive / Negative / Neutral) with a Keras ANN, clusters negative comments into complaint themes, and asks Gemini for a strict-schema executive summary. A React dashboard shows the latest week; a Live Playground runs the same analysis statelessly on pasted text.

Portfolio goal: show data engineering, a trained deep-learning model with honest evaluation, unsupervised learning, orchestration, GenAI structured output, and full-stack delivery. Complements the AutoBurse GenAI project.

CV wording (accurate): *"Supervised sentiment classification (TF-IDF + ANN) with unsupervised complaint-theme clustering, automated weekly pipeline, Gemini structured insights, FastAPI + React."*

---

## 2. Final architecture (agreed)

```
                     LOCAL (TensorFlow, training only)
 labeled public dataset ──► clean ──► TF-IDF ──► Keras ANN ──► metrics.json
                                                    │
                          export_numpy.py ──► ann_weights.npz + tfidf_vectorizer.pkl + label_encoder.pkl
                                                    │ (committed to git; small)
 ┌──────────────────────────────────────────────────┴─────────────────────────────┐
 │ GITHUB ACTIONS  cron: Sun 23:00 UTC = Mon 06:00 WIB   (Prefect @flow inside)   │
 │  Source (Steam reviews default) ─► dedupe ─► clean ─► numpy ANN inference       │
 │   ─► KMeans theme clustering on NEGATIVE texts ─► Gemini (or Langflow) summary  │
 │   ─► Supabase upsert: sentiment_logs + weekly_summaries (counts, topics, summary)│
 └──────────────────────────────────────────────────────────────────────────────────┘
                         SUPABASE (Postgres, RLS on, service-role key server-side only)
                                                    │
 ┌──────────────────────────────────────────────────┴─────────────────────────────┐
 │ VERCEL (one project, same origin, no CORS)                                      │
 │  api/index.py → FastAPI: GET /dashboard/latest, GET /dashboard/history,         │
 │                          POST /playground/analyze (stateless), GET /health      │
 │  frontend/ → React + Vite + Tailwind (Dashboard tab + Live Playground tab)      │
 └──────────────────────────────────────────────────────────────────────────────────┘
```

Gemini output contract (unchanged, `backend/core/schemas.py`): `what_is_good` (exactly 1 sentence) + `negative_critique {specific_issue, context, next_steps, priority}`. Themes are *input* to Gemini and stored separately in `weekly_summaries.topics`.

---

## 3. Decisions log

| ID | Decision | Why |
|----|----------|-----|
| D1 | Task = **supervised classification** with labeled public data + **unsupervised theme clustering** of negative texts. VADER only as a baseline, never as training labels. | Model has softmax over 3 named classes → classification. K-Means on sentiment groups by topic, not polarity. Clustering is valuable for complaint themes and makes `priority` data-driven. |
| D2 | **Reddit dropped.** Default weekly source = **Steam reviews** via the NEW `IUserReviewsService/GetAppReviews` Web API (no key needed, lower shared rate limit; built-in thumbs-up/down label). The old `store.steampowered.com/appreviews/<appid>?json=1` endpoint was retired on 2026-10-22 and now 302-redirects to the store front page. Pluggable `Source` interface. Alternatives: Google Play reviews, Hacker News (Algolia), YouTube Data API. | Reddit `.json` returns 403 since 2026-05-30; no new API access since 2026-10-31; data API closing 2027 (secondary sources — verify). |
| D3 | Training data = Hugging Face `tweet_eval/sentiment` (3-class) ± Yelp stars mapped to 3 classes. Domain shift is documented, measured against Steam's own thumbs label. | Real labels; avoids "model imitates VADER". |
| D4 | Runtime inference = **numpy forward pass** from `.npz`. **No TensorFlow in API/pipeline.** scikit-learn vectorizer kept (pin versions). | TF is ~2 GB on Vercel (limit 500 MB for Python). Dense ANN is just matmuls. |
| D5 | Scheduler = **GitHub Actions cron**. Prefect `@flow` runs inside the job (retries, logging). `prefect.yaml` optional. | Prefect process worker needs an always-on machine; none free. |
| D6 | Hosting = **Vercel** (frontend + FastAPI, same pattern as AutoBurse: `vercel.json` + `api/index.py`) + Supabase. | HF Spaces (Docker) now paid; Render free = 512 MB RAM; Railway/Fly/Koyeb need card or paid. |
| D7 | Business timezone **Asia/Jakarta**; `week_start` = Monday of the current Jakarta week; timestamps stored UTC. | `date.today()` on a UTC runner at Sun 23:00 gives Sunday. |
| D8 | Tooling = Cline + Gemini in VS Code; rules in `.clinerules`. | User's workflow. |
| D9 | Everything in English: code, comments, docstrings, logs, prompts, docs. | User requirement. |
| D10 | Gemini failure must **not** lose data: write `weekly_summaries` with `gemini_summary = NULL`. | Dashboard already tolerates null. |
| D11 | Commit small model artifacts (`ann_weights.npz`, `*.pkl`, `label_encoder.pkl`, `metrics.json`); never commit `.keras`. | Vercel and Actions need them at runtime. |

---

## 4. Code audit — what is wrong and which step fixes it

| # | File | Problem | Sev | Step |
|---|------|---------|-----|------|
| A1 | train_ann.py, analyzer.py | NLTK stopwords delete negations (not, no, nor, don). "not good" → "good". | High | 1 |
| A2 | train_ann.py, analyzer.py | `clean_text` duplicated; weekly_pipeline loads `scripts/train_ann.py` via `importlib` in **every task** (imports TF, runs nltk downloads each time). | High | 1, 4 |
| A3 | train_ann.py | Labels = VADER on *raw* text; model sees *cleaned* text (negations stripped). ANN imitates a weaker VADER; val accuracy only measures VADER agreement. | High | 1 |
| A4 | train_ann.py | TF-IDF fit on full data **before** split (leakage); only train/val split and val is used for early stopping **and** reporting (no test set); no class weights; no seeds; no metrics file. | High | 1 |
| A5 | train_ann.py | `.toarray()` on N×10k float32 (≈4 GB at 100k rows). | Med | 1 |
| A6 | train_ann.py, pipeline | Reddit scraping is dead (403). Training currently cannot run. | High | 1, 2 |
| A7 | verify_model.py | Feeds raw text to vectorizer (skips cleaning) → misleading. | Med | 1 |
| A8 | train_ann.py, analyzer.py | `nltk.download` at import → fails on read-only serverless FS. | High | 1, 3 |
| A9 | schema.sql | `sentiment_logs` lacks `week_start`, `reference_label`, `cluster_id`, label CHECK; `weekly_summaries` lacks `topics`. (Already has unique `source_id`, RLS, unique `(week_start, source_channel)`.) | Med | 2 |
| A10 | weekly_pipeline.py | `source` hardcoded `"reddit"`; docstrings/prompts say Reddit. | Low | 4 |
| A11 | weekly_pipeline.py | `week_start = date.today()` — wrong on non-Monday runs and UTC/WIB boundary. | High | 4 |
| A12 | weekly_pipeline.py | If Gemini fails after retries, flow raises and no summary row is written. | Med | 4 |
| A13 | weekly_pipeline.py | "hot" feed repeats old posts; summary mixes weeks. Need `since` window + `source_created_at`. | Med | 2, 4 |
| A14 | weekly_pipeline.py | 0 records → returns dict (exit code 0): silent failure in CI. | Low | 4 |
| A15 | flows/* | Langflow component `Data(value=...)` likely wrong; tweak ID hardcoded; no exported flow JSON. | Med | 5 |
| A16 | api routes | `async def` handlers run blocking TF/Gemini/Supabase calls; no Gemini error mapping; slowapi/in-memory cache useless on serverless. | High | 6 |
| A17 | frontend | `api.js`: FastAPI 422 `detail` is an array → "[object Object]"; no 429 message. `useDashboard` polls every 5 min (pointless, weekly data). `usePlayground` has no client caps. Need to confirm `vite.config.js` proxy and Tailwind ≥ 3.3 (`line-clamp`). | Med | 7 |
| A18 | prefect.yaml | Cron `0 0 * * 1` UTC ≠ Monday 06:00 WIB; process worker needs always-on host. | Med | 8 |
| A19 | requirements.txt | Monolithic and old (`google-genai==0.8.0`, `prefect==3.0.4`, `supabase==2.5.3`); `gemini-2.0-flash` may be retired. | Med | 0, 3 |
| A20 | run_pipeline_now.py | Reddit-specific flags (`--subreddits`). | Low | 4 |

---

## 5. Cline setup files

**`.clinerules`** (create at repo root)

```
# SentiPulse rules
- Architecture and decisions live in /milestone.md. Read sections 2-3 before changing architecture.
- Language: all code, comments, docstrings, logs, commit messages in English.
- Python 3.10+, type hints, `from __future__ import annotations`.
- Do NOT refactor outside the current task. Do NOT rename public functions/classes or change existing Pydantic fields in backend/core/schemas.py (additive changes only, and only when the task says so).
- Never read, print or commit .env or secrets.
- Text cleaning lives ONLY in backend/core/preprocessing.py. Never duplicate it.
- No runtime downloads (nltk.download etc.) in backend/ code: it must work on a read-only serverless filesystem.
- Runtime code (backend/, api/) must NOT import tensorflow. TensorFlow is allowed only in scripts/ for training/export.
- Business timezone is Asia/Jakarta; store timestamps in UTC.
- Never commit models/*.keras. Small artifacts (*.npz, *.pkl, metrics.json) are committed.
- After changes, run the task's Definition of Done commands yourself and report results briefly. End with a changed-files summary (max 8 lines).
```

**`.clineignore`**

```
.env
.env.*
!.env.example
.venv/
node_modules/
frontend/dist/
__pycache__/
models/*.keras
models/*.pkl
models/*.npz
```

---

## 6. Steps

Legend: **Goal** → **Prompt (paste into Cline, Plan mode)** → **Definition of Done (Cline runs)** → **Manual checks (you)** → **Commit message**.

---

### Step 0 — Setup (≈15 min)

**Goal:** Cline rules, ignore file, split requirements, clean baseline.

**You do manually:** create `.clinerules` and `.clineignore` from section 5, copy this file to repo root as `milestone.md`, `git add -A && git commit -m "baseline"`.

**Prompt:**

```
TASK (Step 0 — dependency split). Plan first, wait for approval.
Read @/requirements.txt.

1. Split dependencies into three files:
   - requirements.txt  = API/Vercel runtime ONLY: fastapi, uvicorn (local dev only, keep it but add a comment), pydantic, numpy, scikit-learn, joblib, supabase, google-genai, python-dotenv, httpx, tzdata. NO tensorflow, NO prefect, NO nltk, NO pandas.
   - requirements-pipeline.txt = "-r requirements.txt" + prefect, pandas, tqdm.
   - requirements-train.txt   = "-r requirements-pipeline.txt" + tensorflow (CPU), datasets, matplotlib, nltk (VADER baseline, training-only).
2. Do not pin versions from memory. For each package run `pip index versions <pkg>` (or `pip download --no-deps`) and pin to the latest stable version that is compatible with Python 3.10+ and with each other. Pin scikit-learn and numpy exactly (the vectorizer pickle must load identically in every environment). Add a comment above them saying so.
3. Add to .gitignore: .venv/, __pycache__/, node_modules/, frontend/dist/, .env, models/*.keras. Do NOT ignore the other files in models/.
4. Do not touch any source files.

Definition of done (run and report):
 - python -m venv .venv-test && .venv-test/bin/pip install -r requirements.txt
 - .venv-test/bin/python -c "import fastapi, sklearn, numpy, pydantic, supabase, google.genai; print('api ok')"
 - .venv-test/bin/pip install -r requirements-pipeline.txt && .venv-test/bin/python -c "import prefect, pandas; print('pipeline ok')"
 - rm -rf .venv-test
```

**Manual checks:** you create your real venv: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements-train.txt`.
**Commit:** `step 0: cline rules and split requirements`

---

### Step 1 — ML foundation (fix in this order)

**Goal:** shared negation-safe preprocessing; honest training on a **labeled** dataset; proper train/val/test split, no leakage; metrics file; verify script that uses the real inference path.

**Fix order and why**
1. `backend/core/preprocessing.py` — everything else imports it (A1, A2, A8).
2. `analyzer.py` import swap (tiny, removes duplicate cleaner).
3. `train_ann.py` rewrite — labeled data, no Reddit, no leakage, metrics (A3–A6).
4. `verify_model.py` — use `InferenceEngine` (A7).
5. Tests for preprocessing.

**Prompt:**

```
TASK (Step 1 — ML foundation). Plan first; wait for my approval before editing.
Context: @/scripts/train_ann.py @/backend/core/analyzer.py @/scripts/verify_model.py @/backend/core/config.py

Do these in order:

1. Create backend/core/preprocessing.py exposing clean_text(text: str) -> str and STOP_WORDS (a static embedded frozenset; NO nltk import, NO downloads).
   Rules: lowercase; expand contractions BEFORE stripping punctuation (don't -> do not, can't -> can not, won't -> will not, generic n't -> not); strip URLs, HTML tags, @mentions, r/ and u/ refs; keep letters only; remove stopwords EXCEPT negations and polarity-relevant words (not, no, nor, never, none, nothing, without, very, too, but, however, against, more, most, less, only); drop tokens shorter than 2 chars.
   Add an `if __name__ == "__main__"` self-test asserting: "This is not good" keeps "not"; "I don't love it" keeps "not" and "love"; empty string returns "".

2. In backend/core/analyzer.py: import clean_text from preprocessing; delete the local regexes, _clean(), and all nltk imports/downloads. Change nothing else.

3. Rewrite scripts/train_ann.py (keep build_ann() architecture exactly):
   - Remove Reddit scraping and every REDDIT_* import. Training must not touch the network except dataset download.
   - load_training_data(): default = Hugging Face `datasets` tweet_eval / "sentiment" using its own train/validation/test splits; map 0->Negative, 1->Neutral, 2->Positive. Flag --extra-reviews adds yelp_review_full (1-2 stars Negative, 3 Neutral, 4-5 Positive), class-balanced subsample of --extra-n rows (default 20000), added to TRAIN only. Flag --csv PATH (columns: text,label) as an offline fallback with a stratified 70/15/15 split (seed 42).
   - Add --max-train N (cap train rows, for smoke runs) and --epochs.
   - Pipeline: clean (preprocessing.clean_text) -> fit TfidfVectorizer on TRAIN ONLY (max_features default 5000, ngram_range (1,2), min_df=2, sublinear_tf=True, strip_accents="unicode") -> train with class_weight computed as "balanced" -> EarlyStopping(val_loss, restore best) + ReduceLROnPlateau -> evaluate on TEST exactly once.
   - Never build a giant dense matrix: feed Keras with a keras.utils.Sequence that densifies one batch at a time.
   - Set seeds for random, numpy and tensorflow.
   - VADER is a BASELINE only: compute VADER macro-F1 on the same test texts (raw text) and report it next to the ANN. Never use VADER labels for training.
   - Write models/metrics.json: accuracy, macro_f1, per-class precision/recall/f1, confusion_matrix, vader_baseline_macro_f1, dataset names, n_train/n_val/n_test, n_features, class order, timestamp, versions of python/tensorflow/sklearn/numpy.
   - Save sentiment_ann.keras, tfidf_vectorizer.pkl, label_encoder.pkl atomically (write temp file, then os.replace).
   - Keep nltk only for vader_lexicon inside this script (training-only).

4. Rewrite scripts/verify_model.py to use InferenceEngine from backend.core.analyzer (the real inference path). Include these negation probes and print label + confidence for each: "not good", "not bad at all", "this is not what I expected", "never works", "I love it", "it exists". Print a WARNING line if "not good" is predicted Positive.

5. Add tests/test_preprocessing.py (pytest): negation kept, URL stripped, mention stripped, empty/whitespace input, non-ASCII input does not crash, contractions expanded.

Constraints: follow .clinerules; do not modify other files; do not change InferenceEngine's public API or the PredictionResult schema.

Definition of done (run and report outputs):
 - python backend/core/preprocessing.py
 - pytest tests/test_preprocessing.py -q
 - python scripts/train_ann.py --epochs 5 --max-train 5000      (smoke run)
 - python scripts/verify_model.py
Then run the full training: python scripts/train_ann.py   and show models/metrics.json.
```

**Manual checks**
- `metrics.json`: macro-F1 well above chance (0.33). On tweet_eval a TF-IDF ANN lands roughly in the 0.5–0.65 range. **If you see >0.9, something leaked.** Report the VADER baseline honestly even if the ANN does not beat it.
- `verify_model.py`: "not good" must not be Positive with high confidence.
- Confusion matrix: Neutral class not collapsed to ~0 recall.
- `grep -rn "nltk" backend/` returns nothing.

**Commit:** `step 1: shared preprocessing, labeled training, honest evaluation`

---

### Step 2 — Data source + schema migration

**STATUS: DONE (2026-12-07).** It was run as two Cline tasks: 2a (sources package, config, `check_source.py`) and 2b (SQL). The prompt below is kept as the original plan; see the Progress Log for what actually happened.

**Goal:** replace Reddit with a pluggable source (default Steam reviews), add `since` window + timestamps, migrate DB.

**Before prompting (you):** pick 1–3 Steam app IDs with many recent English reviews (game or app you like). Test the endpoint from your machine (the OLD `/appreviews` URL no longer works — it returns HTTP 302 to the store front page):
```bash
curl -sS -G "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/" \
  --data-urlencode 'input_json={"appid":<APPID>,"filter":1,"languages":["english"],"num_per_page":5,"cursor":"*","purchase_type":1}' \
  | python3 -m json.tool | head -60
```
Expect a `reviews` list with `review`, `voted_up`, `timestamp_created`, `recommendationid`, plus a `cursor` (the payload may be wrapped in a top-level `response` object). There is no `success` field: check the HTTP status (429 = rate limited). Check Steam's terms. If Steam is unsuitable, tell Claude and swap to Google Play or Hacker News.

**Prompt:**

```
TASK (Step 2 — data source + schema). Plan first.
Context: @/backend/core/config.py @/sql/schema.sql @/.env.example

1. Create package backend/pipeline/sources/:
   - base.py: dataclass RawRecord(source_id: str, source: str, source_channel: str, raw_text: str, source_created_at: datetime (UTC, tz-aware), reference_label: str | None, meta: dict) and Protocol/ABC Source with fetch(since: datetime, limit: int) -> list[RawRecord].
   - steam.py: SteamReviewsSource using httpx GET against https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/ . IMPORTANT: the old store.steampowered.com/appreviews endpoint is retired (302 to homepage); do not use it. Pass ONE query parameter `input_json` containing JSON: {"appid": <int>, "filter": 1 (Recent), "languages": ["english"], "num_per_page": 100, "cursor": "*" (then the `cursor` returned by the previous response; URL-encode it), "purchase_type": 1 (All)}. Unwrap the top-level `response` object if present. There is no `success` field: rely on the HTTP status and handle 429 with backoff. Verify the field names against https://partner.steamgames.com/doc/webapi/IUserReviewsService (fetch it) instead of guessing. Stop when a review's timestamp_created < since or `limit` reached. source_id = f"steam_{recommendationid}". reference_label = "Positive" if voted_up else "Negative". Strip whitespace (reviews contain \r\n) and skip reviews shorter than 10 chars (Steam reviews are often very short, e.g. "its just fun man"); store the text length in meta. Polite delay between pages, retries with exponential backoff, clear logging, never crash the whole run on one app failing.
   - registry.py: get_source(name: str) -> Source (only "steam" for now).
2. config.py: add optional (no _require) SOURCE_NAME (default "steam"), STEAM_APPS (format "APPID:Display Name,APPID:Display Name"; empty by default), SOURCE_LOOKBACK_DAYS (default 7), SOURCE_LIMIT (default 500). Keep REDDIT_* variables but mark them deprecated in a comment; they must not be required anywhere.
3. scripts/check_source.py: CLI (--source, --since-days, --limit) that fetches and prints 10 sample records plus counts per reference_label and per app.
4. sql/002_multi_source.sql — idempotent migration:
   - sentiment_logs: ADD COLUMN IF NOT EXISTS week_start DATE, reference_label TEXT, cluster_id INT; add CHECK (sentiment_label IN ('Positive','Negative','Neutral')) and CHECK on reference_label (nullable) using a DO block guarded by existence; index on week_start.
   - weekly_summaries: ADD COLUMN IF NOT EXISTS topics JSONB, source TEXT NOT NULL DEFAULT 'steam'.
   Also update sql/schema.sql so a fresh install ends with the same final schema.
5. Update .env.example with the new variables and one-line comments.
Constraints: do not touch weekly_pipeline.py or analyzer.py in this step.

Definition of done: 
 - python scripts/check_source.py --since-days 7 --limit 50   (needs STEAM_APPS set in .env)
 - python -c "from backend.pipeline.sources.registry import get_source; print(get_source('steam'))"
```

**Manual checks**
- Run `sql/002_multi_source.sql` in Supabase SQL Editor; confirm no errors.
- Records have UTC timestamps, plausible text, both reference labels.
- Run `check_source.py` again later from GitHub Actions (Step 8) to confirm the source is not blocked there.

**Commit:** `step 2: pluggable steam source and schema migration`

---

### Step 3 — Slim inference engine (no TensorFlow at runtime)

**Goal:** numpy forward pass; analyzer no longer imports TensorFlow; Gemini client updated; domain-shift check against Steam's thumbs.

**Prompt:**

```
TASK (Step 3 — slim inference). Plan first.
Context: @/backend/core/analyzer.py @/scripts/train_ann.py @/backend/core/config.py @/backend/core/schemas.py

1. scripts/export_numpy.py: load models/sentiment_ann.keras and write models/ann_weights.npz containing, per layer in order: Dense kernel+bias, BatchNormalization gamma, beta, moving_mean, moving_variance, epsilon, plus a "layout" array describing the sequence (dense_relu, batchnorm, dropout[skipped at inference], final_dense_softmax). Print file size.
2. backend/core/numpy_ann.py: class NumpyANN with from_npz(path) and predict_proba(X: np.ndarray) -> np.ndarray implementing the exact forward pass (Dense+ReLU -> BatchNorm inference -> ... -> Dense+softmax; numerically stable softmax; float32).
3. analyzer.py: InferenceEngine loads ann_weights.npz + vectorizer + encoder via NumpyANN. REMOVE every tensorflow/keras import. Keep predict() signature and outputs identical. Add ANN_WEIGHTS_PATH to config.py (default models/ann_weights.npz) and make it independent of ANN_MODEL_PATH.
4. scripts/check_parity.py: on 500 test texts compare NumpyANN probabilities with the Keras model (imports TF; script-only). Fail (exit 1) if max abs diff > 1e-4.
5. GeminiAnalyzer: use the current google-genai SDK API (check installed version's docs/signatures, do not guess). Verify GEMINI_MODEL is still served (add scripts/check_gemini.py that lists models and does one tiny structured call); if the default model is retired, update the default and .env.example. Replace "Reddit posts/comments" wording in the system prompt and user message with a `source_label` parameter (default "user feedback"). summarize(predictions, source_label="user feedback"). Keep the SentimentSummary schema unchanged.
6. scripts/eval_on_reference.py: fetch recent records from the configured Source, run InferenceEngine, and report agreement with reference_label on Positive/Negative only (ignore Neutral predictions separately: report share of Neutral), plus accuracy, per-class recall. This is the domain-shift check. Print a short interpretation line.

Definition of done:
 - python scripts/export_numpy.py && python scripts/check_parity.py
 - python -c "import sys, backend.core.analyzer; assert 'tensorflow' not in sys.modules; print('no TF at runtime')"
 - python scripts/test_analyzer.py
 - python scripts/check_gemini.py
 - python scripts/eval_on_reference.py --limit 300
```

**Manual checks**
- Parity max diff < 1e-4. Artifact sizes printed (npz should be a few MB).
- `eval_on_reference` accuracy on Positive/Negative: record the number in the Progress Log. Large drop vs `metrics.json` = domain shift → note it in README (and optionally retrain with `--extra-reviews`).
- Commit the small artifacts: `git add models/ann_weights.npz models/*.pkl models/metrics.json`.

**Commit:** `step 3: numpy inference engine, gemini client update, domain check`

---

### Step 4 — Weekly pipeline rewrite + theme clustering

**Goal:** source-agnostic flow, no `importlib` hack, correct week logic, themes, resilient summary.

**Prompt:**

```
TASK (Step 4 — pipeline + clustering). Plan first.
Context: @/backend/pipeline/weekly_pipeline.py @/backend/core/analyzer.py @/backend/core/schemas.py @/scripts/run_pipeline_now.py @/backend/pipeline/sources/base.py @/sql/schema.sql

1. backend/core/timeutils.py: get_week_start(now: datetime | None = None) -> date returning the Monday of the current week in Asia/Jakarta (use zoneinfo). Add tests/test_timeutils.py including the Sunday 23:30 UTC case (must return the NEXT day's Monday in WIB) and a Wednesday case.
2. backend/pipeline/clustering.py: cluster_themes(texts: list[str], k_range=(3, 8), seed=42) -> ThemeResult. TF-IDF on the (already cleaned) texts, KMeans for each k in range, choose k by silhouette score; if fewer than 30 texts return a single theme. Ignore texts with fewer than 4 cleaned tokens when clustering (too short to carry a theme). Each theme: cluster_id, label (top 4 terms joined with " / "), top_terms (list of 8), size, share (0-1), examples (2 raw texts closest to the centroid, truncated to 200 chars). Return per-text cluster ids as well. Add ThemeStat Pydantic model to backend/core/schemas.py (additive) and add `topics: list[ThemeStat] | None = None` to DashboardResponse (additive).
3. Rewrite backend/pipeline/weekly_pipeline.py (keep the flow name and the Prefect @task/@flow structure):
   - Remove the importlib/train_ann hack completely. Use backend.core.preprocessing, backend.pipeline.sources.registry and backend.core.analyzer.
   - Tasks: fetch_source_task(source_name, since, limit) -> preprocess_task -> inference_task -> cluster_task (NEGATIVE texts only) -> upsert_logs_task (include source, source_channel, source_created_at, week_start, reference_label, cluster_id; on_conflict source_id; batches of 500) -> summarize_task (pass themes into the Gemini user message as extra context lines: theme label, share, one example) -> upsert_summary_task (counts, topics JSONB, source, gemini_summary).
   - week_start via get_week_start(); fetch window = now - SOURCE_LOOKBACK_DAYS.
   - If Gemini still fails after task retries: catch it, upsert weekly_summaries with gemini_summary = NULL (counts + topics still written), log a warning, return status "partial".
   - If zero records fetched: raise RuntimeError (non-zero exit) instead of returning a dict.
   - Remove unused imports (task_input_hash, log). Fix all docstrings that mention Reddit or 00:00 UTC.
   - Flow params: source_name: str | None, source_channel_label: str = "combined", limit: int | None, dry_run: bool = False (dry_run skips ALL Supabase writes but still prints a result dict). Add `python -m backend.pipeline.weekly_pipeline --source steam --limit 100 --dry-run` CLI via argparse in __main__.
4. GeminiAnalyzer.summarize(predictions, source_label="user feedback", themes: list[ThemeStat] | None = None): extend the prompt builder only; schema unchanged.
5. scripts/run_pipeline_now.py: replace --subreddits/--limit with --source, --limit, --channel, --dry-run.
6. tests/test_clustering.py with synthetic texts (3 obvious topics -> expect >=2 clusters, shares sum to ~1).

Definition of done:
 - pytest -q
 - python -m backend.pipeline.weekly_pipeline --source steam --limit 100 --dry-run
 - python scripts/run_pipeline_now.py --limit 200      (real run; then run it AGAIN)
 - After both real runs, query Supabase counts via a small script scripts/count_rows.py (create it) and confirm row counts did not double.
```

**Manual checks**
- Themes read sensibly (labels look like real complaint topics, not random words). If not: increase `min_df`, add domain stopwords, adjust `k_range`.
- `weekly_summaries.week_start` is a Monday; `topics` JSONB present; `gemini_summary` present (or NULL after forcing a bad API key once — test D10 deliberately).
- `sentiment_logs.week_start` populated.

**Commit:** `step 4: source-agnostic pipeline, week logic, theme clustering`

---

### Step 5 — Langflow integration (keeps the Langflow CV claim honest)

**Prompt:**

```
TASK (Step 5 — Langflow). Plan first.
Context: @/flows/sentipulse_langflow_component.py @/flows/langflow_client.py @/backend/core/analyzer.py @/backend/core/config.py @/.env.example

1. Fix the custom component against the CURRENT Langflow custom component API (verify; do not guess). Likely fix: outputs must return Data(data={...}) or a Message instead of Data(value=...). Fix all three outputs. Delegate the Gemini call to GeminiAnalyzer from backend.core.analyzer when importable (document that Langflow must run in an environment with this repo on PYTHONPATH), keep the inline fallback.
2. langflow_client.py: parse the corrected output structure; read the component id from LANGFLOW_COMPONENT_ID (no hardcoded "SentiPulseGeminiNode-1"); retries (3, exponential backoff) on 5xx/timeouts; accept themes in the payload.
3. config.py: optional USE_LANGFLOW (bool, default false), LANGFLOW_BASE_URL, LANGFLOW_FLOW_ID, LANGFLOW_API_KEY, LANGFLOW_COMPONENT_ID. Update .env.example.
4. analyzer.py: add get_summary(predictions, source_label, themes) -> SentimentSummary: if USE_LANGFLOW use LangflowClient, on ANY failure log a warning and fall back to GeminiAnalyzer. Use it ONLY in weekly_pipeline.py (playground keeps direct Gemini for latency).
5. flows/README.md: numbered steps to run Langflow locally, paste the component, wire Chat Input -> SentiPulseGeminiNode -> Chat Output, find component/flow ids, export to flows/sentipulse_flow.json, test with curl.
Do not add langflow to requirements*.txt (separate environment).

Definition of done: pytest -q ; python -c "from flows.langflow_client import LangflowClient" ; run the dry-run pipeline with USE_LANGFLOW=false.
```

**Manual checks (you):** run Langflow, wire the node, export `flows/sentipulse_flow.json` and commit it, curl the run endpoint, run the pipeline with `USE_LANGFLOW=true`, then stop Langflow and confirm fallback to direct Gemini. Take a canvas screenshot for the README.

**Commit:** `step 5: langflow node, client and fallback`

---

### Step 6 — API hardening for Vercel

**Prompt:**

```
TASK (Step 6 — API for Vercel). Plan first.
Context: @/backend/api/main.py @/backend/api/routes/playground.py @/backend/api/routes/dashboard.py @/backend/core/schemas.py @/backend/core/config.py

1. Handlers: change to plain `def` (FastAPI runs them in a threadpool) because they call blocking code. Create the Supabase client lazily (not at import time) so the app starts in tests.
2. Lifespan: load InferenceEngine/GeminiAnalyzer lazily on first use with a module-level cache (serverless-friendly); /health reports model_loaded and gemini_configured (no secrets).
3. Playground errors: Gemini quota/rate-limit -> 429, other Gemini failures/timeouts -> 502, engine missing -> 503, all with clear English messages and no stack traces. Limits from config (PLAYGROUND_MAX_TEXTS=200, PLAYGROUND_MAX_CHARS=2000 per text; truncate with a note in the response or 422 — choose 422).
4. Rate limiting that works on serverless: a Supabase table `rate_limits(key text, window_start timestamptz, count int, primary key(key, window_start))` + sql/003_rate_limits.sql; key = sha256(client IP + salt). Default 6 requests / 10 min / IP and a global daily cap (PLAYGROUND_DAILY_CAP, default 300) to protect Gemini quota. Fail OPEN with a log warning if the DB is unreachable. Do NOT use in-memory slowapi or in-memory caches.
5. GET /dashboard/history?limit=8 returning [{week_start, positive_count, negative_count, neutral_count, total_analyzed}] ascending; new additive Pydantic model. /dashboard/latest includes `topics`.
6. Vercel wiring: api/index.py exposing `app`; vercel.json with rewrites for /dashboard/(.*), /playground/(.*), /health to /api/index, and function config to include models/ann_weights.npz, models/tfidf_vectorizer.pkl, models/label_encoder.pkl; .vercelignore excluding scripts/, tests/, flows/, data/, docs, *.keras. Root requirements.txt is the runtime file (Step 0).
7. tests/test_api.py (pytest + TestClient, everything mocked): 200 happy path, blank texts 422, too many texts 422, too long text 422, Gemini failure 502, quota 429, rate limit 429, dashboard 404 when empty, history ordering.
8. scripts/smoke_test.py <BASE_URL>: checks /health, /dashboard/latest, /playground/analyze with 3 comments; prints PASS/FAIL each.

Definition of done: pytest -q ; uvicorn api.index:app --port 8000 then python scripts/smoke_test.py http://localhost:8000
```

**Manual checks:** run `sql/003_rate_limits.sql` in Supabase. Send 7 quick playground requests → 7th returns 429. Check Vercel build log bundle size (set `VERCEL_ANALYZE_BUILD_OUTPUT=1`); must stay well under 500 MB.

**Commit:** `step 6: serverless-safe api, errors, rate limits, history`

---

### Step 7 — Frontend completion

Existing and fine: `index.css` classes, `StatCard`, `SentimentChart`, `ExecutiveSummaryCard`, `PredictionTable`, `ErrorBanner`, `LoadingSpinner`, `DashboardPage`, `PlaygroundPage`, hooks.

**Prompt:**

```
TASK (Step 7 — frontend). Plan first. Only change what is listed.
Context: @/frontend/src/lib/api.js @/frontend/src/hooks/useDashboard.js @/frontend/src/hooks/usePlayground.js @/frontend/src/pages/DashboardPage.jsx @/frontend/src/pages/PlaygroundPage.jsx @/frontend/vite.config.js @/frontend/package.json

1. api.js: normalize errors into Error objects with a readable message: if FastAPI `detail` is an array (422), join the `msg` fields; map 429 to "Too many requests - please wait a few minutes and try again."; map network failure to "Cannot reach the server." Add fetchHistory(limit=8). Keep BASE = import.meta.env.VITE_API_BASE_URL || '' (same-origin in production).
2. vite.config.js: dev proxy for /dashboard, /playground and /health to http://localhost:8000 (verify/add).
3. useDashboard.js: remove the 5-minute polling interval (weekly data); keep refetch.
4. usePlayground.js / PlaygroundPage.jsx: client caps (max 200 non-empty lines, max 2000 chars per line) with a clear inline message; "Load sample comments" button with 8 realistic mixed-sentiment samples; live counter "N / 200"; Ctrl/Cmd+Enter submits.
5. New components: TopicsCard.jsx (themes from `data.topics`: label, share bar, one example, size) and HistoryChart.jsx (Recharts line chart of weekly positive/negative/neutral counts). Add both to DashboardPage (hide gracefully when data is missing).
6. DashboardPage empty state text: pipeline runs every Monday 06:00 WIB; manual run command `python -m backend.pipeline.weekly_pipeline`.
7. Check the Tailwind version supports line-clamp (>= 3.3); if not, add the plugin. Do not restyle existing components.

Definition of done: cd frontend && npm run build ; npm run lint (if configured). Report bundle size.
```

**Manual checks:** both tabs on desktop and 375px width; empty state (temporarily empty the table); error state (stop the backend); 1 comment, 30 comments, blank input, 201 lines; nothing is written to Supabase from the playground.

**Commit:** `step 7: frontend polish, topics and history views`

---

### Step 8 — Scheduling and deployment

**Prompt:**

```
TASK (Step 8 — scheduling and deploy). Plan first.
Context: @/prefect.yaml @/requirements-pipeline.txt @/backend/pipeline/weekly_pipeline.py @/.env.example

1. .github/workflows/weekly_pipeline.yml: schedule cron "0 23 * * 0" (UTC = Monday 06:00 WIB); workflow_dispatch with inputs source, limit, dry_run; Python 3.11 with pip cache; install requirements-pipeline.txt; run `python -m backend.pipeline.weekly_pipeline` with args from inputs; secrets mapped to env (SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, GEMINI_API_KEY, GEMINI_MODEL, STEAM_APPS, optional LANGFLOW_*); concurrency group; timeout-minutes 30; job must FAIL (red) on error or zero records. Add a final keep-alive step doing a trivial Supabase select. Add a comment that GitHub may delay scheduled runs by several minutes.
2. prefect.yaml: change the cron to "0 6 * * 1" with timezone "Asia/Jakarta"; update description and parameters (source_name, source_channel_label, limit, dry_run); add a header comment that GitHub Actions is the primary scheduler and the Prefect deployment needs an always-on worker (optional, for demos).
3. DEPLOY.md: Vercel setup for this monorepo (framework preset, root, build command for frontend, output dir, env vars list for the API function), how to set GitHub secrets, how to trigger a manual run, how to roll back, how to read Actions logs. List every environment variable per place (local .env, GitHub, Vercel).
4. Verify .env.example contains every variable used in backend/config.

Definition of done: yamllint/actionlint on the workflow if available; python -m backend.pipeline.weekly_pipeline --dry-run --limit 50
```

**Manual checks**
- Actions → run workflow manually with `dry_run=true`, then real. **This also proves the Steam source is not blocked from GitHub IPs.**
- Open the Vercel URL: dashboard shows real data; playground works; `scripts/smoke_test.py https://<your-domain>` passes.
- First request after idle can be slow (cold start): confirm the loading message is clear.

**Commit:** `step 8: github actions schedule, prefect yaml fix, deploy docs`

---

### Step 9 — Portfolio polish

**Prompt:**

```
TASK (Step 9 — portfolio polish). Plan first.
Context: @/models/metrics.json @/DEPLOY.md

1. README.md for a recruiter: one-paragraph pitch, live demo link placeholder, screenshot placeholders, Mermaid architecture diagram (from milestone.md section 2), tech stack table, "Why this project" (complements a GenAI receipt scanner by showing data engineering, a trained model with honest evaluation, unsupervised learning, orchestration, full-stack delivery), Model section filled from metrics.json (ANN vs VADER baseline, confusion matrix), Limitations (domain shift tweets->product feedback, weak neutral class, English only, serverless cold starts), Future work (multilingual, drift monitoring, transformer baseline, embeddings-based clustering).
2. Quickstart with copy-paste commands: clone, venv, install, .env, run SQL migrations, train, export, pipeline dry-run, uvicorn, npm run dev.
3. .github/workflows/ci.yml: ruff, pytest, frontend build on push and pull_request.
4. Makefile: install, train, export, pipeline, api, web, test, lint.
5. A 60-second demo script (what to click/say) in docs/demo_script.md.
6. Verify no secrets in the repo and .gitignore is correct.

Definition of done: make test ; make lint ; follow the README quickstart in a fresh clone directory and report any broken step.
```

**Manual checks:** fresh clone works from the README; screenshots/GIF added; secrets scan clean (`git log -p | grep -iE "api_key|secret"`; rotate keys if anything leaked).

**Commit:** `step 9: readme, ci, makefile, demo script`

---

## 7. Progress log (tick as you go)

- [x] Step 0 — DONE. setup (.clinerules, .clineignore, split requirements)
- [x] Step 1 — DONE (2026-12-06). preprocessing.py, analyzer import swap, labeled training, metrics, verify_model, tests all green (pytest needed a `pytest.ini` at repo root with `pythonpath = .` and `testpaths = tests`).
  - Metrics (full run, tweet_eval, 45,615 train / 12,282 test): macro-F1 = 0.527 | VADER baseline = 0.526 | accuracy = 0.529 | macro-recall = 0.553. Negative recall 0.78 (precision 0.46), Neutral recall 0.37 (3,005 of 5,935 Neutral predicted Negative), Positive recall 0.51. ANN ties VADER; the Neutral->Negative bias comes from balanced class weights plus train/test distribution shift (train 15% Negative, test 32%). Do NOT tune on the test set; decide on retraining after the Step 3 domain check.
  - verify_model: negation works ("not good" Negative 0.87, "never works" Negative 0.80, "I love it" Positive 0.9985). Known weak spots for the README: "not bad at all" -> Negative (bag-of-words limit), "it exists" -> Negative (Neutral bias).
  - Local env: Python 3.14.6, TF 2.22.0, sklearn 1.9.1, numpy 2.4.6 (see risk 7 in section 9).
- [x] Step 2 — DONE (2026-12-07), merged into `main` via branch `step-2`. Commits: `step 2a: pluggable steam source`, `step 2b: multi-source schema migration`.
  - 2a result: `python scripts/check_source.py --since-days 7 --limit 50` -> HTTP 200, 50 records for `Cyberpunk_2077` (1091500), all UTC tz-aware, Positive 42 / Negative 8 (about 84% / 16%, so judge the Step 3 domain check by per-class recall, not overall accuracy). `get_source('steam')` works. Files: `backend/pipeline/sources/{__init__,base,steam,registry}.py`, `scripts/check_source.py`, config.py (SOURCE_NAME, STEAM_APPS + `parse_steam_apps()`, SOURCE_LOOKBACK_DAYS, SOURCE_LIMIT), `.env.example`.
  - 2b result: new Supabase project `SentiPulse` (free org, Data API on, "Grant API access to new tables automatically" OFF, RLS auto-enable on). Fresh DB was built from `sql/schema.sql` alone (it already holds the final schema, including `GRANT SELECT, INSERT, UPDATE, DELETE` on both tables and `GRANT USAGE, SELECT ON ALL SEQUENCES` to `service_role` only). Verified in SQL Editor: 5 new columns present, `idx_sentiment_logs_week_start` present, RLS true on both tables, `002_multi_source.sql` re-run = Success (idempotent), `service_role` has full DML grants, `anon`/`authenticated` have no SELECT/INSERT/UPDATE/DELETE.
  - End-to-end test: supabase-py with `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` from `.env` -> `select count` on `sentiment_logs` printed `0`.
  - Pre-check DONE (2026-12-06): new GetAppReviews endpoint verified locally with APPID 1091500 (fresh English reviews, fields confirmed: review, voted_up, timestamp_created, recommendationid, playtime_at_review, weighted_vote_score as float). STEAM_APPS="1091500:Cyberpunk_2077" (display name chosen by the user; underscore avoids spaces).
- [ ] Step 3 — numpy inference, parity OK, Gemini model valid, domain check = ____ (Steam sample is ~84% Positive: report per-class recall and Neutral share, not just accuracy)
- [ ] Step 4 — pipeline rewrite + themes (idempotent run verified, week_start Monday WIB)
- [ ] Step 5 — Langflow component/client/fallback, flow JSON exported
- [ ] Step 6 — API hardened, rate limits, Vercel wiring
- [ ] Step 7 — frontend polish, topics + history views
- [ ] Step 8 — Actions cron + Vercel deploy + smoke test (Steam reachable from Actions)
- [ ] Step 9 — README, CI, demo

Deviations / notes:
- Step 2: new Supabase projects no longer auto-grant new tables to the API roles, so explicit `service_role` GRANTs were added to `sql/schema.sql`. `sql/002_multi_source.sql` has no grants; it is only for upgrading an old DB (not needed on this fresh project). If an old DB is ever upgraded with 002 alone, run the three GRANT lines from `schema.sql` too.
- Step 2: `anon` and `authenticated` still hold the leftover default `REFERENCES, TRIGGER, TRUNCATE` (not usable through the Data API). Optional cleanup: `revoke all on table public.sentiment_logs, public.weekly_summaries from anon, authenticated;` (not confirmed as run).
- Step 2: the `pg_constraint` listing for `sentiment_logs` was never seen in the editor (only the index list showed); optionally re-run it alone to confirm both `chk_sentiment_logs_*` constraints.
- Env var names in `.env`: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` (not `SUPABASE_SERVICE_KEY`). Running scripts from a heredoc needs `load_dotenv(".env")` with an explicit path.

---

## 8. Status report template (paste into the new chat)

```
Step N: done / partial / blocked
Commands run + results (DoD): ...
Metrics or numbers to record: ...
Deviations from plan: ...
Errors (full traceback if any): ...
Files changed: ...
```

---

## 9. Open risks to verify (do not assume)

1. **Steam GetAppReviews endpoint** (new, since 2026-10-22) reachable and allowed (terms; anonymous calls share a lower rate limit, HTTP 429 when exceeded; responses may be cached up to 10 minutes) — check locally (Step 2) and from GitHub Actions (Step 8).
2. **Reddit facts** came from secondary sources; confirm on Reddit's official pages if you ever want to revisit it.
3. **Supabase free projects can pause after about a week of inactivity** — the weekly job is borderline; the keep-alive step in Step 8 mitigates. Verify current policy.
4. **GitHub disables scheduled workflows after a long period without repo activity** — commit occasionally or re-enable; verify current policy.
5. **Gemini model names/quotas** change; Step 3 checks the configured model, Step 8 uses secrets for `GEMINI_MODEL`.
6. **Vercel Python size/duration limits** (500 MB, 300 s on Hobby as of the last check) — re-check at deploy time.
7. **scikit-learn pickle compatibility** — identical sklearn/numpy versions in local, Actions and Vercel. Local training env is Python 3.14.6 / numpy 2.4.6 / sklearn 1.9.1 / TF 2.22.0: check that Vercel and GitHub Actions support that Python version; if not, retrain in a venv with a commonly supported version.
8. **Domain shift** (tweets/Yelp → Steam text) — measured in Step 3, documented in README.

---

## 10. Token and quota tips (Cline + Gemini free tier)

- Cline resends the **whole conversation** on every request. The free-tier limit is per minute (input tokens per model), so a long task hits it fast even when your prompt is short.
- **Never `@`-mention `milestone.md` in a prompt**: it inlines the full file (~10k tokens) every time. Prompts are self-contained; `.clinerules` carries the standing rules.
- **Start a new task per step, and split big steps** (e.g. 1a preprocessing, 1b train script, 1c verify/tests). Start a new task when the context bar passes roughly 50-60k tokens.
- **Do not let Cline rewrite whole files.** Say "targeted edits only, no full-file rewrite" for any file over ~150 lines. Prefer several small modules over one 400-line script.
- When the limit message appears: wait the seconds it states and press Retry, or switch to another Gemini model for mechanical work (limits are tracked per model), or enable billing on the API key for higher limits.
- Keep Plan mode for design-heavy steps (2, 4, 6). For small, fully specified edits, go straight to Act.
