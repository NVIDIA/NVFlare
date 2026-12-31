// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import type { PhrasingContent } from "mdast";
import { definitions } from "mdast-util-definitions";
import { toString } from "mdast-util-to-string";
import remarkGfm from "remark-gfm";
import remarkParse from "remark-parse";
import { unified } from "unified";

// GitHub renders relative Markdown links against the README, including links
// to supporting material in descriptions. External URLs keep their destination.
const repositoryFiles = "https://github.com/NVIDIA/NVFlare/blob/main";

export function resolveResearchUrl(target: string): URL {
  // A single leading slash in a GitHub README starts at the repository root.
  if (target.startsWith("/") && !target.startsWith("//")) {
    return new URL(repositoryFiles + target);
  }
  return new URL(target, `${repositoryFiles}/research/README.md`);
}

interface TextPart {
  text: string;
  href?: string;
}

export function parseResearchCatalog(markdown: string) {
  const document = unified().use(remarkParse).use(remarkGfm).parse(markdown);
  const rows = document.children.flatMap((node) =>
    node.type === "table" &&
    node.children[0].children.map((cell) => toString(cell)).join("|") ===
      "Project|Description"
      ? node.children.slice(1)
      : [],
  );
  if (rows.length === 0) {
    throw new Error(
      "Expected a nonempty Project / Description table in research/README.md",
    );
  }

  const definition = definitions(document);
  function inlineParts(nodes: PhrasingContent[]): TextPart[] {
    return nodes.flatMap((node): TextPart[] => {
      if (node.type === "link" || node.type === "linkReference") {
        const target =
          node.type === "link" ? node.url : definition(node.identifier)?.url;
        const url = target && resolveResearchUrl(target);
        if (!url || !["http:", "https:"].includes(url.protocol)) {
          throw new Error(
            `Invalid research link at research/README.md:${node.position?.start.line}`,
          );
        }
        return [{ text: toString(node), href: url.href }];
      }
      if ("children" in node) return inlineParts(node.children);
      return [{ text: toString(node, { includeHtml: false }) }];
    });
  }

  const listedUrls = new Set<string>();
  return rows.map((row) => {
    const [project, description] = row.children;
    const [link, ...extra] = inlineParts(project.children).filter((part) =>
      part.text.trim(),
    );
    if (
      row.children.length !== 2 ||
      !link?.href ||
      extra.length ||
      !toString(description).trim()
    ) {
      throw new Error(
        `Expected one project link and a description at research/README.md:${row.position?.start.line}`,
      );
    }
    if (listedUrls.has(link.href)) {
      throw new Error(
        `Duplicate project ${link.href} at research/README.md:${row.position?.start.line}`,
      );
    }
    listedUrls.add(link.href);
    return {
      name: link.text,
      url: link.href,
      description: inlineParts(description.children),
    };
  });
}
