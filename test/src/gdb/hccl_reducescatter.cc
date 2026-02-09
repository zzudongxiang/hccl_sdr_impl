#include "common.h"

#define DATA_SIZE (2UL * GB)
int32_t devices[] = {0, 1, 2, 3, 4, 5, 6, 7};
int32_t rank_size = sizeof(devices) / sizeof(devices[0]);

void TaskThread(uint32_t rank_id, int32_t device_id, HcclComm comm) {
    void* sendBuf;
    void* recvBuf;
    aclrtStream stream;

    ACLRT(aclrtSetDevice(device_id));
    ACLRT(aclrtCreateStream(&stream));

    // 为每个rank分配发送和接收缓冲区
    // sendBuf 大小为 DATA_SIZE * RANK_SIZE，recvBuf 大小为 DATA_SIZE
    ACLRT(aclrtMalloc(&sendBuf, DATA_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMalloc(&recvBuf, DATA_SIZE / rank_size, ACL_MEM_MALLOC_HUGE_FIRST));

    HCCL_LOG_INFO("rank:" << rank_id << " sendBuf:" << sendBuf << " size:" << DATA_SIZE << " recvBuf:" << recvBuf << " size:" << DATA_SIZE / rank_size);
    ACLRT(HcclReduceScatter(sendBuf, recvBuf, DATA_SIZE / rank_size, HCCL_DATA_TYPE_INT8, HCCL_REDUCE_SUM, comm, stream));
    ACLRT(aclrtSynchronizeStream(stream));
    HCCL_LOG_INFO("rank:" << rank_id << " done");

    ACLRT(aclrtFree(sendBuf));
    ACLRT(aclrtFree(recvBuf));
    ACLRT(aclrtDestroyStream(stream));
}

int main() {
    ACLRT(aclInit(nullptr));
    std::vector<std::thread> task_threads;
    for (int32_t i = 0; i < rank_size; i++) {
        ACLRT(aclrtSetDevice(devices[i]));
    }

    HcclComm comm[rank_size];
    ACLRT(HcclCommInitAll(rank_size, devices, comm));

    for (int32_t i = 0; i < rank_size; i++) {
        task_threads.emplace_back(TaskThread, i, devices[i], comm[i]);
    }
    for (int32_t i = 0; i < rank_size; i++) {
        task_threads[i].join();
    }

    for (int32_t i = 0; i < rank_size; ++i) {
        ACLRT(HcclCommDestroy(comm[i]));
        ACLRT(aclrtResetDevice(devices[i]));
    }
    ACLRT(aclFinalize());

    return 0;
}
