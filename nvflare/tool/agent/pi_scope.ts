// Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

// Install in the sandbox, outside the writable workspace. The sandbox remains
// the security boundary. Limit Pi's file tools to this one trusted project.
import { lstatSync } from "node:fs";
import { resolve } from "node:path";

export default function (pi) {
  const root = process.cwd();
  pi.on("tool_call", async ({ toolName, input }) => {
    const denied = { block: true, reason: "Use only regular files inside the current project." };
    const path = input.path ?? (toolName === "ls" ? "." : "");
    if (!["read", "ls", "write", "edit"].includes(toolName) ||
        typeof path !== "string" || !/^[a-zA-Z0-9_./ -]+$/.test(path)) {
      return denied;
    }
    // Resolve one component at a time so sibling skill references work without
    // normalizing away a symlink or a step outside the project.
    const absolute = path.startsWith("/");
    if (absolute && path !== root && !path.startsWith(root + "/")) return denied;
    const local = absolute ? path.slice(root.length) : path;
    let current = root;
    for (const part of local.split("/")) {
      if (!part || part === ".") continue;
      if (part === ".." && current === root) return denied;
      current = resolve(current, part);
      const entry = lstatSync(current, { throwIfNoEntry: false });
      if (entry && !(entry.isFile() || entry.isDirectory())) return denied;
    }
  });
}
