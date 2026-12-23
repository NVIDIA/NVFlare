# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse

from streaming_controller import StreamingController
from streaming_executor import StreamingExecutor

from nvflare import FedJob
from nvflare.app_common.streamers.container_retriever import ContainerRetriever
from nvflare.app_common.streamers.file_retriever import FileRetriever
from nvflare.recipe import SimEnv
from nvflare.recipe.spec import Recipe


class StreamingRecipe(Recipe):
    """Compare the same transfer with no retriever, a container retriever or a file retriever."""

    def __init__(self, mode):
        job = FedJob(name=f"{mode or 'regular'}_streaming", min_clients=1)
        if mode:
            retriever = FileRetriever(source_dir="./", dest_dir="./") if mode == "file" else ContainerRetriever()
            job.to_server(retriever, id="retriever")
            job.to_clients(retriever, id="retriever")
        job.to_server(StreamingController(retriever_mode=mode, retriever_id="retriever"))
        job.to_clients(StreamingExecutor(retriever_mode=mode, retriever_id="retriever"), tasks=["retrieve_model"])
        super().__init__(job)


def main():
    parser = argparse.ArgumentParser(description="Compare three ways to transfer GPT-Neo weights")
    parser.add_argument("--retriever_mode", choices=("container", "file"))
    args = parser.parse_args()

    recipe = StreamingRecipe(args.retriever_mode)
    run = recipe.execute(SimEnv(num_clients=1, workspace_root="/tmp/nvflare/workspace/works"))
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
