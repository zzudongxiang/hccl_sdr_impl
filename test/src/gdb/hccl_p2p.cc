#include "common.h"

#define DATA_SIZE (1UL * GB)
int32_t devices[] = {0, 1};
int32_t rank_size = sizeof(devices) / sizeof(devices[0]);

void TaskThread(uint32_t rank_id, int32_t device_id, HcclComm comm) {
    void* hbmBuf;
    aclrtStream stream;

    ACLRT(aclrtSetDevice(device_id));
    ACLRT(aclrtCreateStream(&stream));

    ACLRT(aclrtMalloc(&hbmBuf, DATA_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));

    HCCL_LOG_INFO("rank:" << rank_id << " hbmBuf:" << hbmBuf);
    if (rank_id == 0) {
        ACLRT(HcclSend(hbmBuf, DATA_SIZE, HCCL_DATA_TYPE_UINT8, 1, comm, stream));
    } else {
        ACLRT(HcclRecv(hbmBuf, DATA_SIZE, HCCL_DATA_TYPE_UINT8, 0, comm, stream));
    }
    ACLRT(aclrtSynchronizeStream(stream));
    HCCL_LOG_INFO("rank:" << rank_id << " done");

    ACLRT(aclrtFree(hbmBuf));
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
