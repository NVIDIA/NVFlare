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

The searchable catalog reads every `Project` / `Description` table in the [research README](../research/README.md).
List each project once, in the section where readers would expect to find it. The Pages workflow rebuilds the site when that
README changes. Use a relative link for a project hosted in NVFlare or an HTTPS
link directly to an externally maintained integration.

Use `src/data/research.ts` to curate research topics, paper details, and featured
write-ups. Keep paper results separate from each example's implementation scope.
Local project links point to GitHub `main`. Documentation links follow the site's
configured branch.

For figure sources, versions, and attribution, see
[`src/images/research/highlights/README.md`](src/images/research/highlights/README.md).
Keep figures local, preserve their aspect ratios, and supply descriptive alt text,
a caption, a paper source link, and access to the original image.

From `web/`, run `npm test` to validate the entries and link syntax in
`research/README.md`. The **Check Research Catalog** PR workflow runs these tests
when a change touches the research README, its parser or tests, the npm configuration
or dependencies, or the workflow itself. The tests also run offline before
`npm run build` generates the site.

After edits, build the site and preview `/NVFlare/research/` on desktop and mobile.
Check text search, area filters, the empty state, full-size figure links, and the
complete catalog with JavaScript disabled. Also check a versioned build with
`VITE_PUBLIC_GH_BRANCH` set so local asset paths keep the deployment base prefix.
