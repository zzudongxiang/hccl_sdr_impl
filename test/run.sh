#!/bin/bash
set -e
ROOT_DIR=$(dirname "$(realpath "${BASH_SOURCE:-$0}")")

# 编译项目
cd ${ROOT_DIR}
source ${ROOT_DIR}/scripts/env.sh
rm -rf build && mkdir -p build && cd build
cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DUSE_CANN_HCCL=${USE_CANN_HCCL} ..
make -j$(nproc) && cd ..

# 复写部分必须的环境变量
export HCCL_TEST_USE_DEVS=${HCCL_TEST_USE_DEVS:-0,1,2,3,4,5,6,7}
export LD_LIBRARY_PATH=${HOME}/Ascend/ascend-toolkit/latest/fwkacllib/lib64:${LD_LIBRARY_PATH}

# 获取运行的类型和模块
RUN_TYPE=${1:-"gdb"}
RUN_MODULE=${2:-"p2p"}
source ${ROOT_DIR}/scripts/modules.sh

# 设置运行参数
mkdir -p ${ROOT_DIR}/log
BIN_PATH=${ROOT_DIR}/build/bin/${RUN_TYPE}_${RUN_MODULE}
LOG_PATH=${ROOT_DIR}/log/run_${RUN_TYPE}_${RUN_MODULE}_${HCCL_TEST_USE_DEVS}.log

# 运行测试
echo run ${RUN_TYPE} ${RUN_MODULE} testing...
echo "--------------------------------"
if [ ${RUN_TYPE} == "gdb" ]; then
    # 重写部分的环境变量
    export ASCEND_GLOBAL_LOG_LEVEL=0
    export ASCEND_SLOG_PRINT_TO_STDOUT=1
    ${BIN_PATH} 2>&1 | tee ${LOG_PATH}
elif [ ${RUN_TYPE} == "mpi" ]; then
    N_NPU=$(echo ${HCCL_TEST_USE_DEVS} | tr ',' '\n' | wc -l)
    mpirun -n ${N_NPU} ${BIN_PATH} \
        -b 2G \
        -e 2G \
        -f 2 \
        -p ${N_NPU} 2>&1 | tee ${LOG_PATH}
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
