# 编译与运行环境准备

## clangd安装

使用VSCode开发时，可以使用clangd插件进行代码补全和跳转，但是开发环境中可能不存在clangd的二进制文件，所以需要单独安装。

### 使用conda安装clangd

```bash
conda install conda-forge::clang-tools -y
```

### 补全头文件

clangd可能会出现部分头文件找不到的错误，类似：[Can’t find compiler built-in headers (<stddef.h> etc)](https://clangd.llvm.org/troubleshooting#cant-find-compiler-built-in-headers-stddefh-etc)问题，这是由于clangd会使用clangd自身的lib库中的头文件

1. 使用`clangd --version`查看当前安装的clangd版本，在[官方网站](https://releases.llvm.org/download.html)中找到对应版本的源码

2. 查看从源码构建的流程，从源码构建一份clangd，编译命令如下：

```bash
mkdir build && cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS='clang;clang-tools-extra' ../llvm
cmake --build . --target clangd
```

3. 复制头文件，例如将编译后的头文件`llvm/build/lib/clang`复制到使用conda安装的环境中`env/<env_name>/lib`

```bash
# 例如
cp -r ~/llm/llvm/build/lib/clang ~/anaconda3/env/<env_name>/lib
```
