#!/bin/bash
set -e
ROOT_DIR=$(dirname "$(realpath "${BASH_SOURCE:-$0}")")
ROOT_DIR=$(realpath ${ROOT_DIR}/..)
cd ${ROOT_DIR}

# msprof性能分析工具的启动函数
function msprof_run() {
    APPLICATION="$1"
    msprof --application="${APPLICATION}"   \
        --output="log"                      \
        --model-execution=on                \
        --host-sys=cpu,mem                  \
        --runtime-api=on                    \
        --task-time=on                      \
        --ascendcl=on                       \
        --hccl=on                           \
        --l2=on                             \
        --aicpu=on                          \
        --ai-core=on                        \
        --aic-freq=100                      \
        --aic-mode=task-based               \
        --aic-metrics=PipeUtilization       \
        --sys-cpu-freq=50                   \
        --sys-profiling=on                  \
        --sys-hardware-mem=on               \
        --sys-sampling-freq=10              \
        --sys-cpu-profiling=on              \
        --sys-hardware-mem-freq=100         \
        --sys-interconnection-profiling=on  \
        --sys-interconnection-freq=50       \
        --sys-interconnection-profiling=on
}

# 重写部分的环境变量
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export HCCL_TEST_USE_DEVS=${HCCL_TEST_USE_DEVS:-0,1,2,3,4,5,6,7}

# 获取运行的类型和模块
RUN_TYPE=${1:-"gdb"}
RUN_MODULE=${2:-"p2p"}
source ${ROOT_DIR}/scripts/modules.sh
export LD_LIBRARY_PATH=${HOME}/Ascend/ascend-toolkit/latest/fwkacllib/lib64:${LD_LIBRARY_PATH}

# 设置运行参数
mkdir -p ${ROOT_DIR}/log
BIN_PATH=${ROOT_DIR}/build/bin/${RUN_TYPE}_${RUN_MODULE}
LOG_PATH=${ROOT_DIR}/log/run_${RUN_TYPE}_${RUN_MODULE}_${HCCL_TEST_USE_DEVS}.log

# 运行测试
echo run ${RUN_TYPE} ${RUN_MODULE} testing...
echo "--------------------------------"
source ${ROOT_DIR}/scripts/env.sh
echo "--------------------------------"
if [ ${RUN_TYPE} == "gdb" ]; then
    msprof_run ${BIN_PATH} 2>&1 | tee ${LOG_PATH}
elif [ ${RUN_TYPE} == "mpi" ]; then
    N_NPU=$(echo ${HCCL_TEST_USE_DEVS} | tr ',' '\n' | wc -l)
    MSPROF_PATH=${ROOT_DIR}/log/msprof_${RUN_TYPE}_${RUN_MODULE}.sh
    APPLICATION="mpirun -n ${N_NPU} ${BIN_PATH} \
        -b 2G \
        -e 2G \
        -f 2 \
        -n 1 \
        -w 0 \
        -p ${N_NPU} 2>&1 | tee ${LOG_PATH}"
    echo ${APPLICATION} > ${MSPROF_PATH}
    msprof_run "bash ${MSPROF_PATH}"
else
    echo "invalid run type: ${RUN_TYPE}"
fi
echo "--------------------------------" >> ${LOG_PATH}
bash ${ROOT_DIR}/scripts/env.sh >> ${LOG_PATH}
if [ ${ASCEND_SLOG_PRINT_TO_STDOUT:-0} -eq 1 ]; then
    python ${ROOT_DIR}/scripts/filter_log.py ${LOG_PATH}
fi
echo "--------------------------------"
echo run ${RUN_TYPE} ${RUN_MODULE} testing done
