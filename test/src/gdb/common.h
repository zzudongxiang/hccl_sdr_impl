#pragma once

#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

// include aclrt
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_types.h>

#define KB (1024UL)
#define MB (1024U * KB)
#define GB (1024U * MB)

#define ACLRT(ret)                                                                               \
    if (ret != 0) {                                                                              \
        std::cerr << "Failed to " << #ret << " in " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(1);                                                                                 \
    }

#define HCCL_LOG_INFO(MESSAGE)                                                                                      \
    do {                                                                                                            \
        auto now = std::chrono::system_clock::now();                                                                \
        auto time = std::chrono::system_clock::to_time_t(now);                                                      \
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;             \
        std::stringstream ss;                                                                                       \
        ss << std::put_time(std::localtime(&time), "%Y-%m-%d-%H:%M:%S") << "." << std::setfill('0') << std::setw(3) \
           << ms.count();                                                                                           \
        pid_t pid = getpid();                                                                                       \
        std::cout << "[INFO] APP(" << pid << ",gdb_reducescatter):" << ss.str() << ".000 "                          \
                  << "[" << __FILE__ << ":" << __LINE__ << "][0]" << MESSAGE << std::endl;                          \
    } while (0)
