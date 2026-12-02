# Copyright (c) Facebook, Inc. and its affiliates.
import logging
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from openood.utils import comm

__all__ = ['DEFAULT_TIMEOUT', 'launch']

DEFAULT_TIMEOUT = timedelta(minutes=30)


def _find_free_port():
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # Binding to port 0 will cause the OS to find an available port for us
    sock.bind(('', 0))
    port = sock.getsockname()[1]
    sock.close()
    # NOTE: there is still a chance the port could be taken by other processes.
    return port


def launch(main_func, num_gpus_per_machine, num_machines=1, machine_rank=0, dist_url=None, args=()):
    # 强制单GPU运行
    if num_gpus_per_machine > torch.cuda.device_count():
        num_gpus_per_machine = torch.cuda.device_count()
        print(f"警告: GPU数量调整为 {num_gpus_per_machine}")

    # 如果只有1个GPU，直接运行而不使用分布式训练
    if num_gpus_per_machine == 1:
        print("使用单GPU模式，禁用分布式训练")
        # 设置当前GPU
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        # 直接调用主函数
        main_func(*args)
        return

    # 原有的多GPU分布式训练代码
    world_size = num_machines * num_gpus_per_machine

    if world_size > 1:
        # 原有的分布式初始化代码...
        mp.spawn(
            _distributed_worker,
            nprocs=num_gpus_per_machine,
            args=(main_func, args),
            join=True,
        )
    else:
        # 单进程情况
        main_func(*args)



def _distributed_worker(
    local_rank,
    main_func,
    world_size,
    num_gpus_per_machine,
    machine_rank,
    dist_url,
    args,
    timeout=DEFAULT_TIMEOUT,
):
    assert torch.cuda.is_available(
    ), 'cuda is not available. Please check your installation.'
    global_rank = machine_rank * num_gpus_per_machine + local_rank
    try:
        dist.init_process_group(
            backend='NCCL',
            init_method=dist_url,
            world_size=world_size,
            rank=global_rank,
            timeout=timeout,
        )
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error('Process group URL: {}'.format(dist_url))
        raise e

    # Setup the local process group
    # (which contains ranks within the same machine)
    assert comm._LOCAL_PROCESS_GROUP is None
    num_machines = world_size // num_gpus_per_machine
    for i in range(num_machines):
        ranks_on_i = list(
            range(i * num_gpus_per_machine, (i + 1) * num_gpus_per_machine))
        pg = dist.new_group(ranks_on_i)
        if i == machine_rank:
            comm._LOCAL_PROCESS_GROUP = pg

    if num_gpus_per_machine > torch.cuda.device_count():
        num_gpus_per_machine = torch.cuda.device_count()
        print(f"警告: GPU数量调整为 {num_gpus_per_machine}")

    torch.cuda.set_device(local_rank)

    # synchronize is needed here to prevent a possible timeout
    # after calling init_process_group
    # See: https://github.com/facebookresearch/maskrcnn-benchmark/issues/172
    comm.synchronize()

    main_func(*args)
