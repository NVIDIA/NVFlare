# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import os
from datetime import timedelta

import pytest

from tests.timing_utils import stop_processes

torch = pytest.importorskip("torch")
dist = torch.distributed


def _worker(rank, store, backend):
    import nvflare.client as flare

    torch.set_num_threads(1)
    dist.init_process_group(backend, init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        net = torch.nn.Linear(2, 1, bias=False)
        net.register_buffer("count", torch.tensor(-1))
        ddp = torch.nn.parallel.DistributedDataParallel(net)
        addresses = [v.data_ptr() for v in net.state_dict().values()]
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.5)

        for step in (1, 2):
            params = {"weight": torch.full((1, 2), float(step)), "count": torch.tensor(step)} if rank == 0 else None
            flare.broadcast_model(ddp, params=params)
            assert net.count.item() == step
            assert torch.all(net.weight == step)
            assert [v.data_ptr() for v in net.state_dict().values()] == addresses

            optimizer.zero_grad()
            ddp(torch.full((1, 2), float(rank * 2))).sum().backward()
            optimizer.step()
            assert torch.all(net.weight == step - 0.5)
            if rank == 0:
                assert torch.all(params["weight"] == step)

        # The source and peer must fail together and still be able to enter the next collective.
        with pytest.raises(RuntimeError, match="Missing key" if rank == 0 else "Another DDP rank"):
            flare.broadcast_model(ddp, params={} if rank == 0 else None)
        net.count.fill_(rank)
        flare.broadcast_model(net, src=1)
        assert net.count.item() == 1
        if rank == 1:
            net.register_buffer("extra", torch.tensor(0))
        with pytest.raises(RuntimeError, match="matching model" if rank == 1 else "Another DDP rank"):
            flare.broadcast_model(ddp)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("PYTEST_XDIST_WORKER") is not None, reason="run distributed tests serially")
@pytest.mark.skipif(not (dist.is_available() and dist.is_gloo_available()), reason="Gloo is required")
@pytest.mark.parametrize("backend", ["gloo", "cpu:gloo"])
def test_two_rank_model_sync_and_coordinated_errors(tmp_path, backend):
    context = torch.multiprocessing.get_context("spawn")
    store = (tmp_path / "store").as_uri()
    workers = [context.Process(target=_worker, args=(rank, store, backend)) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
    finally:
        stop_processes(*workers, timeout=60)
    assert [worker.exitcode for worker in workers] == [0, 0]
