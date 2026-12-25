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

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  parseResearchCatalog,
  resolveResearchUrl,
} from "../../../web/src/data/research-catalog.ts";

const table = `| Project | Description |
| --- | --- |
`;
const repository = "https://github.com/NVIDIA/NVFlare/blob/main";
const fedmosa = "https://github.com/obedjamir/FedMoSA/tree/main/nvflare";

test("research/README.md contains a valid project catalog", async () => {
  const readme = new URL("../../../research/README.md", import.meta.url);
  const markdown = await readFile(readme, "utf8");
  assert.ok(parseResearchCatalog(markdown).length > 0);
});

test("links follow GitHub README semantics in both catalog columns", () => {
  const [local, rooted, external] = parseResearchCatalog(
    table +
      `| [Local](./sample/README.md) | [Rooted](/docs/index.rst#research) |
| [Rooted](/research/rooted/README.md) | [Relative](./report.md) and [section](#contributing) |
| [External](//github.com/obedjamir/FedMoSA/tree/main/nvflare) | [Validation](${fedmosa}#validation) |`,
  );
  assert.equal(local.url, `${repository}/research/sample/README.md`);
  assert.equal(
    local.description[0].href,
    `${repository}/docs/index.rst#research`,
  );
  assert.equal(rooted.url, `${repository}/research/rooted/README.md`);
  assert.equal(rooted.description[0].href, `${repository}/research/report.md`);
  assert.equal(
    rooted.description[2].href,
    `${repository}/research/README.md#contributing`,
  );
  assert.equal(external.url, fedmosa);
  assert.equal(external.description[0].href, fedmosa + "#validation");
  assert.equal(resolveResearchUrl(fedmosa).href, external.url);
});

test("project sections contribute listings in README order", () => {
  const markdown = `## Reference implementations

${table}| [Local](./local/README.md) | Reference implementation |

| Resource | Description |
| --- | --- |
| [Dataset](./data/) | Shared data |

## Agent-assisted workflows

${table}| [Auto-FL](./auto-fl-research/README.md) | Agent-assisted workflow |`;
  assert.deepEqual(
    parseResearchCatalog(markdown).map((project) => project.name),
    ["Local", "Auto-FL"],
  );
});

test("a project listed in two sections fails the build", () => {
  const first = table + "| [Project](./project/README.md) | Description |";
  const second =
    table + "| [Same project](/research/project/README.md) | Another section |";
  assert.throws(
    () => parseResearchCatalog(first + "\n\n" + second),
    /Duplicate project/,
  );
});

test("unsupported links fail the build in either catalog column", () => {
  for (const row of [
    "| [Project](javascript:alert) | Example |",
    "| [Project](./README.md) | [Unsafe](data:text/plain,unsafe) |",
  ]) {
    assert.throws(
      () => parseResearchCatalog(table + row),
      /Invalid research link/,
    );
  }
});
