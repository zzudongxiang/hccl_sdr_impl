# ReduceScatter

新实现的DoubleRingV2版本算法，使用前需要设置`export HCCL_DOUBLE_RING_V2_ENABLE=1`启用对应的功能

```cpp
// src/.../algorithm/impl/operator/reduce_scatter_operator.cc
// 只有在原始的选择逻辑选择到DoubleRing时才会根据环境变量切换到V2版本
const char* hcclDoubleRingV2Enable = getenv("HCCL_DOUBLE_RING_V2_ENABLE");
bool isDoubleRingV2Enable = hcclDoubleRingV2Enable != nullptr && atoi(hcclDoubleRingV2Enable) == 1;
if (isDoubleRingV2Enable) {
    algName = "AlignedReduceScatterDoubleRingv2For91093Executor";
} else {
    algName = "AlignedReduceScatterDoubleRingFor91093Executor";
}
```

## CHANGELOG

|文件路径|修改类型|说明|
|---|:---:|---|
|src/.../algorithm/impl/coll_executor/coll_reduce_scatter/coll_aligned_reduce_scatter_double_ring_v2_for_910_93_executor.cc/h|add|DoubleRingV2的算法实现|
|src/.../algorithm/base/executor/temp_reduce_scatter/aligned_reduce_scatter_double_ring_v2.cc/h |add    |DoubleRingV2的算法实现|
|src/.../algorithm/base/communicator/calc_double_ring_v2_transport_req.cc/h                     |add    |根据拓扑计算建链的需求|
|src/.../algorithm/base/inc/aligned_reduce_scatter_double_ring_v2_pub.h                         |add    |DoubleRingV2的底层实现方法的头文件|
|src/.../algorithm/base/inc/calc_double_ring_v2_transport_req_pub.h                             |add    |根据拓扑计算建链的需求的头文件|
|src/.../algorithm/impl/operator/reduce_scatter_operator.cc                                     |modify |添加对DoubleRingV2的算法选择逻辑|
|src/.../algorithm/impl/topo_matcher.cc                                                         |modify |添加根据拓扑结构计算建链需求的逻辑|
|src/.../algorithm/base/alg_template/alg_template_base_pub.h                                    |modify |引入DoubleRingV2的头文件|
|src/.../algorithm/base/communicator/comm_utils.h                                               |modify |引入特定拓扑建链需求的枚举值|
|src/.../algorithm/base/inc/calc_impl.h                                                         |modify |引入根据拓扑计算建链的需求的头文件|
|src/.../algorithm/impl/coll_executor/coll_reduce_scatter/CMakeLists.txt                        |modify |将新增文件添加到编译列表中|
|src/.../algorithm/base/executor/temp_reduce_scatter/CMakeLists.txt                             |modify |将新增文件添加到编译列表中|
|src/.../algorithm/base/communicator/CMakeLists.txt                                             |modify |将新增文件添加到编译列表中|

## ALGORITHM

以Hockney模型为例，DoubleRingV2版本的算法实现过程可以分为3个阶段，其中: 
- $L$ 是传输延时
- $m$ 是传输的数据大小
- $p$ 是参与通信的节点数量
- $G$ 是传输1byte数据所需要的时间
- $\gamma$ 是计算1byte数据的Reduce所需要的时间

### Init Stage

$$
T_{0} = L+\frac{m}{p} \times \left(\frac{G_{hccs}G_{sio}}{G_{hccs}+G_{sio}} + \gamma\right)
$$

### DoubleRing Stage

$$
T_{double\_ring} = \left(\frac{p}{2} - 1\right) \times \left(L + \frac{m}{p}G_{hccs} + \frac{m}{p} \gamma \right)
$$

### Final Reduction Stage

$$
T_{reduce} = L + \frac{m}{p} \gamma
$$

![algo_reducescatter](../images/algo_reducescatter.png)

### Total Time Cost

$$
T_{reduce\_scatter} = \frac{p}{2} \times L + \left[\frac{m}{p} \times \frac{G_{hccs}G_{sio}}{G_{hccs}+G_{sio}}\right] + \left[\left(\frac{p}{2} - 1\right) \times \frac{m}{p} \times G_{hccs}\right] + \left(\frac{m}{2} \times \gamma \right)
$$

## MICRO BENCHMARK

TODO
