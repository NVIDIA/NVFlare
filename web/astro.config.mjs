import { defineConfig } from "astro/config";
import sitemap from "@astrojs/sitemap";
import tailwind from "@astrojs/tailwind";

const branch = process.env.VITE_PUBLIC_GH_BRANCH || "main";

export default defineConfig({
  site: "https://nvidia.github.io",
  base: branch === 'main' ? '/NVFlare' : `/NVFlare/version/${branch}`,
  integrations: [tailwind(), sitemap()],
});
