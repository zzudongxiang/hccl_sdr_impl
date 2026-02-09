#include "aligned_reduce_scatter_double_ring_v2.h"
#include "alg_template_register.h"

namespace hccl {
AlignedReduceScatterDoubleRingv2::AlignedReduceScatterDoubleRingv2(HcclDispatcher const dispatcher)
    : AlgTemplateBase(dispatcher) {}

AlignedReduceScatterDoubleRingv2::~AlignedReduceScatterDoubleRingv2() {}

HcclResult AlignedReduceScatterDoubleRingv2::Prepare(                      //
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
) {
    CHK_PRT_RET(                                                                                         //
        subStreams.size() == 0,                                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subStreams.size()[%u] == 0", subStreams.size()),  //
        HCCL_E_PARA                                                                                      //
    );

    CHK_RET(SalGetDataTypeSize(opInfo->dataType, dataTypeSize_));
    opInfo_ = opInfo;
    userRank_ = userRank;
    mainStream_ = stream;
    subStreams_ = subStreams;
    subSignals_ = subSignals;
    mainSignals_ = mainSignals;
    subStream_ = subStreams_[0];
    reduceAttr_ = reduceAttrBitMap;
    subStreamNum_ = subStreams.size();
    blockMemSize_ = dataTypeSize_ * count;

    HCCL_DEBUG(                                                                                                       //
        "[AlignedReduceScatterDoubleRingv2][Prepare]"                                                                 //
        "rank[%u] subStreamNum[%u] dataType[%u] count[%llu] dataTypeSize[%llu] blockMemSize[%llu] outputSize[%llu]",  //
        userRank_, subStreamNum_, opInfo_->dataType, count, dataTypeSize_, blockMemSize_, outputMem.size()            //
    );

    return AlgTemplateBase::Prepare(  //
        inputMem,                     //
        outputMem,                    //
        scratchMem,                   //
        count,                        //
        dataType,                     //
        stream,                       //
        multRingsSlices,              //
        reductionOp,                  //
        root,                         //
        baseOffset,                   //
        disableDMAReduce              //
    );
}

HcclResult AlignedReduceScatterDoubleRingv2::RunAsync(  //
    u32 const rank,                                     //
    u32 const rankSize,                                 //
    std::vector<LINK> const &links                      //
) {
    HCCL_INFO(                                          //
        "[AlignedReduceScatterDoubleRingv2][RunAsync]"  //
        "rank[%u] rankSize[%u] links.size()[%u]",       //
        rank, rankSize, links.size()                    //
    );
    CHK_RET(CheckParameters(rank, rankSize, links));
    CHK_RET(InitializedLinks(rank, rankSize, links));

#if 1 // 使用提前编排好的kernelStageArgs_

    struct RunAsyncArg {
        DeviceMem src;
        DeviceMem dst;
        Stream stream;
        LINK link;
    };

    std::vector<std::vector<RunAsyncArg>> kernelStageArgs_;

    {
        // initStage
        u32 sioBlockId = (rank + 2) % rankSize;
        u32 hccsBlockId = (rank + 4) % rankSize;
        std::vector<RunAsyncArg> args;
        {
            // mainStream
            DeviceMem src, dst;
            CHK_RET(GetMemBlock(src, sioPeer_, sioBlockId));
            CHK_RET(GetMemBlock(dst, opInfo_->inputAddr, sioBlockId));
            RunAsyncArg arg = {src, dst, mainStream_, sioPeer_};
            args.push_back(arg);
        }
        {
            // subStream
            DeviceMem src, dst;
            CHK_RET(GetMemBlock(src, sioPeer_, hccsBlockId));  // TODO: 改为hccsPeer_
            CHK_RET(GetMemBlock(dst, opInfo_->inputAddr, hccsBlockId));
            RunAsyncArg arg = {src, dst, subStream_, sioPeer_};
            args.push_back(arg);
        }
        kernelStageArgs_.push_back(args);
    }
    u32 totalSteps = (rankSize / 2) - 1;
    {
        // LoopStage
        for (u32 step = 0; step < totalSteps; step++) {
            u32 sioBlockId = (rank + 2 * (step + 3)) % rankSize;
            u32 hccsBlockId = (rank + 2 * (step + 2)) % rankSize;
            std::vector<RunAsyncArg> args;
            {
                {
                    // mainStream
                    DeviceMem src, dst;
                    CHK_RET(GetMemBlock(src, sioPeer_, sioBlockId));
                    CHK_RET(GetMemBlock(dst, opInfo_->inputAddr, sioBlockId));
                    RunAsyncArg arg = {src, dst, mainStream_, sioPeer_};
                    args.push_back(arg);
                }
                {
                    // subStream
                    DeviceMem src, dst;
                    CHK_RET(GetMemBlock(src, hccsNext_, hccsBlockId));
                    CHK_RET(GetMemBlock(dst, opInfo_->inputAddr, hccsBlockId));
                    RunAsyncArg arg = {src, dst, subStream_, hccsNext_};
                    args.push_back(arg);
                }
            }
            kernelStageArgs_.push_back(args);
        }
    }
    {
        // finalStage
        DeviceMem src, dst;
        std::vector<RunAsyncArg> args;
        CHK_RET(GetMemBlock(src, opInfo_->inputAddr, rank));
        CHK_RET(GetMemBlock(dst, opInfo_->outputAddr));
        RunAsyncArg arg = {src, dst, mainStream_, nullptr};
        args.push_back(arg);
        kernelStageArgs_.push_back(args);
    }

    // 执行Kernel
    for (auto &args : kernelStageArgs_) {
        CHK_RET(TransferReady());
        for (auto &arg : args) {
            if (arg.link == nullptr) {
                CHK_RET(HcclD2DMemcpyAsync(  //
                    dispatcher_,             // HcclDispatcher dispatcherPtr
                    arg.dst,                 // DeviceMem &dst
                    arg.src,                 // const DeviceMem &src
                    arg.stream               // Stream &stream
                    ));
            } else {
                CHK_RET(HcclReduceAsync(        //
                    dispatcher_,                // HcclDispatcher dispatcherPtr
                    arg.src.ptr(),              // void *src
                    opInfo_->count,             // uint64_t count
                    opInfo_->dataType,          // HcclDataType datatype
                    opInfo_->reduceOp,          // HcclReduceOp reduceOp
                    arg.stream,                 // Stream &stream
                    arg.dst.ptr(),              // void *dst
                    arg.link->GetRemoteRank(),  // u32 remoteUserRank
                    arg.link->GetLinkType(),    // LinkType linkType
                    INLINE_REDUCE_BIT           // u64 reduceAttr
                    ));
            }
        }
        CHK_RET(TransferDone());
    }

#else

    CHK_RET(RunInitStage(rank, rankSize));
    u32 totalSteps = (rankSize / 2) - 1;
    for (u32 step = 0; step < totalSteps; step++) {
        CHK_RET(RunLoopStage(rank, rankSize, step, totalSteps));
    }
    CHK_RET(RunFinalStage(rank, rankSize));

#endif

    CHK_RET(LaunchTaskExtend(dispatcher_, stream_, subStreams_));
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::CheckParameters(  //
    const u32 rank,                                            //
    const u32 rankSize,                                        //
    std::vector<LINK> const &links                             //
) {
    // 检查以下传入的rankId是否一致
    CHK_PRT_RET(                                                                                         //
        rank != userRank_,                                                                               //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] rank[%u] is not userRank[%u]", rank, userRank_),  //
        HCCL_E_PARA                                                                                      //
    );

    // DoubleRingV2版本至少需要4个节点参与通信
    CHK_PRT_RET(                                                                   //
        rankSize < 4,                                                              //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] rankSize is less than 4"),  //
        HCCL_E_PARA                                                                //
    );

    // 检查子流的数量是否小于1, DoubleRingv2算法只需要两个Stream, mainStream和subStream
    CHK_PRT_RET(                                                                       //
        subStreamNum_ < 1,                                                             //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subStreamNum is less than 1"),  //
        HCCL_E_PARA                                                                    //
    );
    CHK_PRT_RET(                                                                                       //
        mainSignals_.size() != subStreamNum_,                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] mainSignals.size() is not %u", subStreamNum_),  //
        HCCL_E_PARA                                                                                    //
    );
    CHK_PRT_RET(                                                                                      //
        subSignals_.size() != subStreamNum_,                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subSignals.size() is not %u", subStreamNum_),  //
        HCCL_E_PARA                                                                                   //
    );
    for (auto &s : subStreams_) {
        CHK_PTR_NULL(s.ptr());
    }

    HCCL_DEBUG(                                                                               //
        "[AlignedReduceScatterDoubleRingv2][CheckParameters]"                                 //
        "rank[%u] rankSize[%u] links[%u] subStreamNum[%u] mainSignals[%zu] subSignals[%zu]",  //
        rank, rankSize, links.size(), subStreamNum_, mainSignals_.size(), subSignals_.size()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::InitializedLinks(  //
    const u32 rank,                                             //
    const u32 rankSize,                                         //
    std::vector<LINK> const &links                              //
) {
    u32 hccsNextRank = (rank + 2) % rankSize;
    u32 hccsPrevRank = (rank + rankSize - 2) % rankSize;
    u32 sioPeerRank = rank % 2 == 0 ? (rank + 1) % rankSize : (rank + rankSize - 1) % rankSize;

    auto initializedLink = [](u32 rankIndex, std::vector<LINK> const &links, LINK &targetlink) {
        CHK_PRT_RET(                                                                                     //
            rankIndex > links.size() - 1,                                                                //
            HCCL_ERROR(                                                                                  //
                "[AlignedReduceScatterDoubleRingv2][InitializedLink]index[%u] out of links.size()[%u]",  //
                rankIndex, links.size()                                                                  //
                ),                                                                                       //
            HCCL_E_PARA                                                                                  //
        );
        targetlink = links[rankIndex];
        CHK_SMART_PTR_NULL(targetlink);
        HCCL_DEBUG(                                                                   //
            "[AlignedReduceScatterDoubleRingv2]"                                      //
            "link[%p] remoteRank[%u] linkType[%u]",                                   //
            targetlink.get(), targetlink->GetRemoteRank(), targetlink->GetLinkType()  //
        );
        return HCCL_SUCCESS;
    };

    CHK_RET(initializedLink(hccsNextRank, links, hccsNext_));
    CHK_RET(initializedLink(hccsPrevRank, links, hccsPrev_));
    CHK_RET(initializedLink(sioPeerRank, links, sioPeer_));
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunInitStage(const u32 rank, const u32 rankSize) {
    CHK_RET(TransferReady());

    // opInfo_->inputAddr   // 用户输入的地址
    // opInfo_->outputAddr  // 用户输出的地址
    // inputMem_            // 本地的CCL INPUT
    // outputMem_           // 本地的CCL OUTPUT

    // 0. 准备这一步所需要的全部索引
    u32 sioBlockId = (rank + 2) % rankSize;
    u32 hccsBlockId = (rank + 4) % rankSize;

    // 1. 在SIO链路上进行Reduce
    CHK_RET(RunReduceAsync(mainStream_, sioPeer_, sioBlockId));

    // 2. 在HCCS链路上进行Reduce
    CHK_RET(RunReduceAsync(subStream_, sioPeer_, hccsBlockId));  // TODO: 更换为hccsPeer_

    HCCL_DEBUG(                                                  //
        "[AlignedReduceScatterDoubleRingv2][RunInitStage]"       //
        "rank[%u] rankSize[%u] sioBlockId[%u] hccsBlockId[%u]",  //
        rank, rankSize, sioBlockId, hccsBlockId                  //
    );

    CHK_RET(TransferDone());
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunLoopStage(const u32 rank, const u32 rankSize, u32 step, u32 totalStep) {
    CHK_RET(TransferReady());

    // 0. 准备这一步所需要的全部索引
    u32 sioBlockId = (rank + 2 * (step + 3)) % rankSize;
    u32 hccsBlockId = (rank + 2 * (step + 2)) % rankSize;

    // 1. 在SIO链路上进行Reduce
    CHK_RET(RunReduceAsync(mainStream_, sioPeer_, sioBlockId));

    // 2. 在HCCS链路上进行Reduce
    CHK_RET(RunReduceAsync(subStream_, hccsNext_, hccsBlockId));

    HCCL_DEBUG(                                                                         //
        "[AlignedReduceScatterDoubleRingv2][RunLoopStage]"                              //
        "rank[%u] rankSize[%u] hccsBlockId[%u] sioBlockId[%u] step[%u] totalStep[%u]",  //
        rank, rankSize, hccsBlockId, sioBlockId, step, totalStep                        //
    );

    CHK_RET(TransferDone());
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunFinalStage(const u32 rank, const u32 rankSize) {
    CHK_RET(TransferReady());

    DeviceMem src, dst;
    CHK_RET(GetMemBlock(src, opInfo_->inputAddr, rank));
    CHK_RET(GetMemBlock(dst, opInfo_->outputAddr));
    CHK_RET(RunMemcpyAsync(src, dst, mainStream_));

    HCCL_DEBUG("[AlignedReduceScatterDoubleRingv2][RunFinalStage]rank[%u] rankSize[%u]", rank, rankSize);

    CHK_RET(TransferDone());
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::GetMemBlock(  //
    DeviceMem &memBlock,                                   //
    void *memPtr,                                          //
    u32 blockId,                                           //
    u64 blockSize                                          //
) {
    void *ptr;
    blockSize = blockSize > 0 ? blockSize : blockMemSize_;
    ptr = reinterpret_cast<s8 *>(memPtr) + baseOffset_ + blockId * blockSize;
    CHK_PTR_NULL(ptr);
    memBlock = DeviceMem::create(ptr, blockSize);
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::GetMemBlock(DeviceMem &memBlock, LINK link, u32 blockId, u64 blockSize) {
    void *ptr;
    blockSize = blockSize > 0 ? blockSize : blockMemSize_;
    link->GetRemoteMem(UserMemType::INPUT_MEM, &ptr);
    CHK_PTR_NULL(ptr);
    ptr = reinterpret_cast<s8 *>(ptr) + baseOffset_ + blockId * blockSize;
    memBlock = DeviceMem::create(ptr, blockSize);
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunReduceAsync(  //
    Stream &stream,                                           //
    LINK link,                                                //
    u32 blockId,                                              //
    u64 blockSize                                             //
) {
    DeviceMem src, dst;
    CHK_RET(GetMemBlock(src, link, blockId, blockSize));
    CHK_RET(GetMemBlock(dst, opInfo_->inputAddr, blockId, blockSize));
    CHK_PRT_RET(                                                    //
        src.size() != dst.size(),                                   //
        HCCL_ERROR(                                                 //
            "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"    //
            "srcMem.size()[%llu] != dstMem.size()[%llu]",           //
            src.size(), dst.size(), opInfo_->count * dataTypeSize_  //
            ),                                                      //
        HCCL_E_PARA                                                 //
    );
    CHK_RET(HcclReduceAsync(    //
        dispatcher_,            // HcclDispatcher dispatcherPtr
        src.ptr(),              // void *src
        opInfo_->count,         // uint64_t count
        opInfo_->dataType,      // HcclDataType datatype
        opInfo_->reduceOp,      // HcclReduceOp reduceOp
        stream,                 // Stream &stream
        dst.ptr(),              // void *dst
        link->GetRemoteRank(),  // u32 remoteUserRank
        link->GetLinkType(),    // LinkType linkType
        INLINE_REDUCE_BIT       // u64 reduceAttr
        ));
    HCCL_DEBUG(                                                                                            //
        "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"                                               //
        "src[%p] dst[%p] reduceOp[%u] stream[%p] remoteRank[%u] linkType[%u]",                             //
        src.ptr(), dst.ptr(), opInfo_->reduceOp, stream.ptr(), link->GetRemoteRank(), link->GetLinkType()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunMemcpyAsync(  //
    DeviceMem const &src,                                     //
    DeviceMem &dst,                                           //
    Stream &stream                                            //
) {
    CHK_PRT_RET(                                                  //
        src.size() != dst.size(),                                 //
        HCCL_ERROR(                                               //
            "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"  //
            "srcMem.size()[%u] != dstMem.size()[%u]",             //
            src.size(), dst.size()                                //
            ),                                                    //
        HCCL_E_PARA                                               //
    );
    CHK_RET(HcclD2DMemcpyAsync(  //
        dispatcher_,             // HcclDispatcher dispatcherPtr
        dst,                     // DeviceMem &dst
        src,                     // const DeviceMem &src
        stream                   // Stream &stream
        ));
    HCCL_DEBUG(                                                                  //
        "[AlignedReduceScatterDoubleRingv2][RunMemcpyAsync]"                     //
        "src.ptr()[%p] src.size()[%u] dst.ptr()[%p] dst.size()[%u] stream[%p]",  //
        src.ptr(), src.size(), dst.ptr(), dst.size(), stream.ptr()               //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::ExecEmptyTasks() {
    CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, stream_, dispatcher_));
    for (u32 signalIndex = 0; signalIndex < subStreamNum_; signalIndex++) {
        CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, subStreams_[signalIndex], dispatcher_));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainStreamPost() {
    for (u32 signalIndex = 0; signalIndex < subStreamNum_; signalIndex++) {
        CHK_RET(LocalNotify::Post(stream_, dispatcher_, subSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubStreamWait() {
    for (u32 streamIndex = 0; streamIndex < subStreamNum_; streamIndex++) {
        CHK_RET(LocalNotify::Wait(     //
            subStreams_[streamIndex],  //
            dispatcher_,               //
            subSignals_[streamIndex],  //
            profilerInput_.stage       //
            ));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainStreamWait() {
    for (u32 signalIndex = 0; signalIndex < subStreamNum_; signalIndex++) {
        CHK_RET(LocalNotify::Wait(stream_, dispatcher_, mainSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubStreamPost() {
    for (u32 streamIndex = 0; streamIndex < subStreamNum_; streamIndex++) {
        CHK_RET(LocalNotify::Post(      //
            subStreams_[streamIndex],   //
            dispatcher_,                //
            mainSignals_[streamIndex],  //
            profilerInput_.stage        //
            ));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::TransferReady() {
    CHK_RET(sioPeer_->TxAck(stream_));
    CHK_RET(hccsNext_->TxAck(stream_));
    CHK_RET(hccsPrev_->TxAck(stream_));
    CHK_RET(sioPeer_->RxAck(stream_));
    CHK_RET(hccsNext_->RxAck(stream_));
    CHK_RET(hccsPrev_->RxAck(stream_));
    MainStreamPost();
    SubStreamWait();
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::TransferDone() {
    CHK_RET(sioPeer_->TxDataSignal(stream_));
    CHK_RET(hccsNext_->TxDataSignal(stream_));
    CHK_PRT(hccsPrev_->TxDataSignal(stream_));
    CHK_RET(sioPeer_->RxDataSignal(stream_));
    CHK_RET(hccsNext_->RxDataSignal(stream_));
    CHK_RET(hccsPrev_->RxDataSignal(stream_));
    SubStreamPost();
    MainStreamWait();
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE(TemplateType::TEMPLATE_REDUCESCATTER_DB_RING_V2, AlignedReduceScatterDoubleRingv2);

}  // namespace hccl
