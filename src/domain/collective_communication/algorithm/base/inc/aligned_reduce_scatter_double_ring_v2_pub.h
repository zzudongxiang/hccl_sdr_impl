#pragma once

#include "alg_template_base_pub.h"
#include "hccl_types.h"
#include "reducer_pub.h"
#include "sender_pub.h"

namespace hccl {
class AlignedReduceScatterDoubleRingv2 : public AlgTemplateBase {
   public:
    explicit AlignedReduceScatterDoubleRingv2(HcclDispatcher const dispatcher);
    ~AlignedReduceScatterDoubleRingv2() override;

    virtual HcclResult RunAsync(u32 const rank, u32 const rankSize, std::vector<LINK> const &links) override;

   protected:
    HcclResult Prepare(                                                        //
        DeviceMem &inputMem,                                                   //
        DeviceMem &outputMem,                                                  //
        DeviceMem &scratchMem,                                                 //
        const u64 count,                                                       //
        const HcclDataType dataType,                                           //
        Stream const &stream,                                                  //
        std::vector<std::vector<Slice>> const &multRingsSlices,                //
        const HcclReduceOp reductionOp,                                        //
        const u32 root,                                                        //
        const u64 baseOffset,                                                  //
        bool const disableDMAReduce,                                           //
        const u64 reduceAttrBitMap,                                            //
        HcomCollOpInfo const *opInfo,                                          //
        const u32 userRank,                                                    //
        std::vector<Stream> &subStreams,                                       //
        std::vector<std::shared_ptr<LocalNotify>> const &mainSignals,          //
        std::vector<std::shared_ptr<LocalNotify>> const &subSignals,           //
        std::vector<std::vector<u32>> const &ringsOrders,                      //
        std::vector<std::vector<Slice>> const &userMemInputSlicesOfDoubleRing  //
        ) override;

    HcclResult CheckParameters(const u32 rank, const u32 rankSize, std::vector<LINK> const &links);
    HcclResult InitializedLinks(const u32 rank, const u32 rankSize, std::vector<LINK> const &links);

    HcclResult RunInitStage(const u32 rank, const u32 rankSize);
    HcclResult RunLoopStage(const u32 rank, const u32 rankSize, u32 step, u32 totalStep);
    HcclResult RunFinalStage(const u32 rank, const u32 rankSize);

    HcclResult GetMemBlock(DeviceMem &memBlock, void *memPtr, u32 blockId = 0, u64 blockSize = 0);
    HcclResult GetMemBlock(DeviceMem &memBlock, LINK link, u32 blockId = 0, u64 blockSize = 0);

    HcclResult RunReduceAsync(Stream &stream, LINK link, u32 blockId = 0, u64 blockSize = 0);
    HcclResult RunMemcpyAsync(DeviceMem const &src, DeviceMem &dst, Stream &stream);

    HcclResult ExecEmptyTasks();
    HcclResult MainStreamPost();
    HcclResult SubStreamWait();
    HcclResult MainStreamWait();
    HcclResult SubStreamPost();
    HcclResult TransferReady();
    HcclResult TransferDone();

    u32 userRank_;
    u64 reduceAttr_;
    u64 blockMemSize_;
    u32 dataTypeSize_;
    u32 subStreamNum_;
    HcomCollOpInfo const *opInfo_{nullptr};

    LINK sioPeer_;
    LINK hccsNext_;
    LINK hccsPrev_;

    Stream subStream_;
    Stream mainStream_;
    std::vector<Stream> subStreams_;
    std::vector<std::shared_ptr<LocalNotify>> subSignals_;
    std::vector<std::shared_ptr<LocalNotify>> mainSignals_;
};
}  // namespace hccl
