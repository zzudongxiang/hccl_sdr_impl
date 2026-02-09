# Test

该文件夹仅用于测试HCCL通信库的相关功能，与主要功能无关，所有文档及数据，如若特殊说明，均表示A3平台。

## DEV SETUP

IDE选择`VSCode`, 需要安装`clangd`, 安装方法和配置步骤参考[SETUP](./docs/SETUP.md)

## HOW TO USE

### RUN TEST

```bash
# run with mpi
cd test && bash run.sh mpi <module_name>
# run with debug info
cd test && bash run.sh gdb <module_name>
```

### SCRIPTS

- [scripts/env.sh](scripts/env.sh) 控制程序运行行为的环境变量设置以及对应的解释
- [scripts/test.sh](scripts/test.sh) 批量运行`run.sh`脚本进行性能测试的脚本
- [scripts/msprof.sh](scripts/msprof.sh) 抓取Prof性能文件的脚本

## HCCL-TEST

- 凡是在代码中标记`zzudongxiang/debug/begin`和`zzudongxiang/debug/end`之间的内容是为了方便调试添加的内容，不需要合入未来的主线中，仅用于增加调试信息

- 凡是在代码中标记`zzudongxiang/add/begin`和`zzudongxiang/add/end`之间的内容，或者在文件头包含`zzudongxiang/add`内容的表示为核心新增功能，可能需要合入主线

|文件路径|修改类型|修改备注|
|---|:---:|---|
|.vscode/                                                   |debug  |用于添加VSCode的调试配置|
|.gitignore                                                 |debug  |git忽略列表|
|.clang-format                                              |debug  |cpp代码样式|
|test/                                                      |debug  |添加测试hccl功能的代码|
|build.sh                                                   |debug  |添加自动解压的功能|
|nlohmann_include/                                          |debug  |json for c++的源文件|
|src/.../algorithm/CMakeLists.txt                           |debug  |打开编译调试选项|
|src/.../framework/CMakeLists.txt                           |debug  |打开编译调试选项|
|src/.../framework/communicator/impl/hccl_communicator.cc   |debug  |修改重新申请资源的逻辑|

## BASELINE

> A3 / 8 NPUs / 2GB / FP32 / REDUCE_SUM / CANN8.2.RC1.alpha003

|Algo           |AICPU          |HOST           |
|:-------------:|:-------------:|:-------------:|
|P2P/SIO        |155.04 GB/s    |155.08 GB/s    |
|P2P/HCCS       |118.99 GB/s    |118.92 GB/s    |
|ALL REDUCE     |109.62 GB/s    |109.18 GB/s    |
|ALL GATHER     |249.93 GB/s    |246.05 GB/s    |
|REDUCE SCATTER |195.53 GB/s    |194.93 GB/s    |
|BROADCAST      |127.22 GB/s    |127.50 GB/s    |
|REDUCE         |92.62 GB/s     |92.04 GB/s     |
|SCATTER        |168.96 GB/s    |167.42 GB/s    |
|ALL TO ALL     |123.84 GB/s    |123.58 GB/s    |


## ALGORITHM IMPL

- [ReduceScatter](./docs/REDUCESCATTER.md)
