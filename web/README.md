# NVIDIA FLARE GitHub Pages Website

## Installation

Use Node.js 22.23.4 or newer.

### 1. Install Dependencies

```bash
npm install
```

### 2. Start development Server

```bash
npm run dev
```

### 3. Preview & Build

```bash
npm run preview
npm run build
```

## Search indexing

Production builds generate `sitemap-index.xml` and `sitemap-0.xml` with
`@astrojs/sitemap`. The shared HTML layout advertises the index. Both the sitemap
and page canonicals use the configured deployment base: `/NVFlare/` for `main`
and `/NVFlare/version/<branch>/` for release branches.

After deployment, confirm the sitemap and its listed pages return HTTP 200, then
submit [the main website sitemap](https://nvidia.github.io/NVFlare/sitemap-index.xml)
in the website's Google Search Console property under **Sitemaps**. Submission is
a dashboard action; merging this change does not submit it automatically.

Read the Docs already publishes [its own sitemap](https://nvflare.readthedocs.io/sitemap.xml).
Submit it separately in the documentation property's Search Console. Sphinx uses
`READTHEDOCS_CANONICAL_URL` for each build's canonical host, language, and version;
local builds without that variable omit the canonical link. Use URL Inspection
after deployment to compare the declared and Google-selected canonical URLs of
the homepage, federated-learning introduction, and quickstart.

Record deployment dates when comparing search performance. Export equal date
windows with the same search type, country, and device filters. For the query
`federated learning`, select **Query: Exact query**, then export the **Pages** tab
to identify which landing pages receive those impressions. Track non-branded
clicks and quickstart search clicks separately from branded queries; Search
Console does not measure navigation within the site or outbound GitHub clicks.

## Project Structure

```
/
├── public/
│   └── ...
├── src/
│   ├── components/
│   │   └── ...
│   ├── layouts/
│   │   └── ...
│   └── pages/
│       └── ...
└── package.json
```

## Maintaining the research page

`src/data/research.ts` holds the project catalog and selected paper highlights;
`src/pages/research.astro` renders both from that data. Compare the catalog with
`research/README.md` and each project README when research folders change. The
initial refresh covers upstream `main` at `7636087a0` (2026-09-23), including the
Auto-FL paper linked from its project README and the shared-data/template folders.

Keep paper results separate from each example's implementation scope. Examples
always link to GitHub `main` because newer research folders may not exist on a
release branch. Documentation links follow the site's configured branch.

For figure sources, versions, and attribution, see
[`src/images/research/highlights/README.md`](src/images/research/highlights/README.md).
Keep figures local, preserve their aspect ratios, and supply descriptive alt text,
a caption, a paper source link, and access to the original image.

After edits, build the site and preview `/NVFlare/research/` on desktop and mobile.
Check text search, area filters, the empty state, full-size figure links, and the
complete catalog with JavaScript disabled. Also check a versioned build with
`VITE_PUBLIC_GH_BRANCH` set so local asset paths keep the deployment base prefix.
