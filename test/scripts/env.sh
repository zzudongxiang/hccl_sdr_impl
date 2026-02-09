# 自定义环境变量, 仅在编译时生效
# ON: 表示使用CANN-HCCL (随着CANN包安装的原始HCCL)
# OFF: 表示使用本仓库编译的HCCL
export USE_CANN_HCCL=${USE_CANN_HCCL:-OFF}
echo "USE_CANN_HCCL:" ${USE_CANN_HCCL}

# 自定义环境变量
# 1: 代表使用v2版本的DoubleRing算法(自定义版本的DoubleRing算法实现, 仅在特定条件下生效)
# 0: 代表Huawei提供的DoubleRing算法实现
export HCCL_DOUBLE_RING_V2_ENABLE=${HCCL_DOUBLE_RING_V2_ENABLE:-1}
echo "HCCL_DOUBLE_RING_V2_ENABLE:" ${HCCL_DOUBLE_RING_V2_ENABLE}

# 0: 对应DEBUG级别
# 1: 对应INFO级别
# 2: 对应WARNING级别
# 3: 对应ERROR级别
# 4: 对应NULL级别, 不输出日志
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-4}
echo "ASCEND_GLOBAL_LOG_LEVEL:" ${ASCEND_GLOBAL_LOG_LEVEL}

# 0: 关闭日志打屏, 即日志采用默认输出方式, 将日志保存在log文件中
# 1: 开启日志打屏
# 其他值为非法值
export ASCEND_SLOG_PRINT_TO_STDOUT=${ASCEND_SLOG_PRINT_TO_STDOUT:-0}
echo "ASCEND_SLOG_PRINT_TO_STDOUT:" ${ASCEND_SLOG_PRINT_TO_STDOUT}

# AI_CPU: 表示使用AI_CPU进行算子下发
# AIV: 表示使用AIV进行算子下发
# HOST: 表示使用HOST CPU进行算子下发
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-HOST}
echo "HCCL_OP_EXPANSION_MODE:" ${HCCL_OP_EXPANSION_MODE}

# 1: 代表超节点内通信链路支持HCCS和RDMA并发, 即通信数据同时采用HCCS和RDMA链路进行通信, 从而提升通信性能
# 0: 代表超节点内通信链路不支持HCCS和RDMA链路并发, 此模式下, 超节点内通信链路采用HCCL_INTER_HCCS_DISABLE指定的链路类型进行通信, 默认采用HCCS通信链路通信
export HCCL_CONCURRENT_ENABLE=${HCCL_CONCURRENT_ENABLE:-0}
echo "HCCL_CONCURRENT_ENABLE:" ${HCCL_CONCURRENT_ENABLE}

# Fast Fusion Task Scheduler模式
# 该特性避免在host侧下发大量通信子任务, 而是将子任务打包为一张图, 只需一次下发便可以执行完整的通信任务, 降低通信算子在host侧的开销
# TRUE: 代表使用FFTS+模式, 支持异步计数和性能监控, 在通信操作前后添加计数器来跟踪执行状态
# FALSE: 代表不使用FFTS+模式
export HCCL_OP_BASE_FFTS_MODE_ENABLE=${HCCL_OP_BASE_FFTS_MODE_ENABLE:-TRUE}
echo "HCCL_OP_BASE_FFTS_MODE_ENABLE:" ${HCCL_OP_BASE_FFTS_MODE_ENABLE}

# 此环境变量用于控制两个NPU之间共享数据的缓存区大小
# 单位为MB, 需要配置为整数, 取值大于等于1, 系统默认值为200
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-4096}
echo "HCCL_BUFFSIZE:" ${HCCL_BUFFSIZE}

# 设置环境变量, 仅对mpi_*测试用例生效
export HCCL_TEST_USE_DEVS=${HCCL_TEST_USE_DEVS:-0,1,2,3,4,5,6,7}
echo "HCCL_TEST_USE_DEVS:" ${HCCL_TEST_USE_DEVS}
