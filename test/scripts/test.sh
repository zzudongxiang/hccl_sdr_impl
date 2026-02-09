#!/bin/bash
set -e
ROOT_DIR=$(dirname "$(realpath "${BASH_SOURCE:-$0}")")
ROOT_DIR=$(realpath ${ROOT_DIR}/..)
cd ${ROOT_DIR}

# SIO链路的性能测试
export HCCL_TEST_USE_DEVS=0,1
bash ${ROOT_DIR}/run.sh mpi p2p

# HCCS链路的性能测试
export HCCL_TEST_USE_DEVS=0,2
bash ${ROOT_DIR}/run.sh mpi p2p

# 集合通信的性能测试
ALGO_LIST=(
    "allgather"
    "allreduce"
    "alltoall"
    "brocast"
    "reduce"
    "reducescatter"
    "scatter"
)
export HCCL_TEST_USE_DEVS=0,1,2,3,4,5,6,7
for ALGO in ${ALGO_LIST[@]}; do
    bash ${ROOT_DIR}/run.sh mpi ${ALGO}
done
