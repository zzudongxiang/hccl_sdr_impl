#include "coll_aligned_reduce_scatter_double_ring_v2_for_910_93_executor.h"
#include "alg_template_register.h"

namespace hccl {
CollAlignedReduceScatterDoubleRingv2For91093Executor::CollAlignedReduceScatterDoubleRingv2For91093Executor(  //
    HcclDispatcher const dispatcher,                                                                         //
    std::unique_ptr<TopoMatcher>& topoMatcher                                                                //
    )
    : CollReduceScatterRingFor91093Executor(dispatcher, topoMatcher) {
    DMAReduceFlag_ = (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    HCCL_DEBUG(                                                         //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][init]"  //
        "DMAReduceFlag[%u]",                                            //
        DMAReduceFlag_                                                  //
    );
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::KernelRun(OpParam const& param, ExecMem& execMem) {
    HcclResult ret = HCCL_SUCCESS;
    Stream stream = param.stream;
    CHK_RET(CheckCommSize(COMM_LEVEL0, COMM_INDEX_0));
    SubCommInfo level0RingCommInfo = GetSubCommInfo(COMM_LEVEL0, COMM_INDEX_0);
    u64 baseOffset = static_cast<u8*>(execMem.inputPtr) - static_cast<u8*>(param.inputPtr);
    HCCL_DEBUG(                                                                                                      //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][KernelRun]"                                          //
        "param.inputPtr[%p] param.inputSize[%llu] param.outputPtr[%p] param.outputSize[%llu] param.reduceType[%d] "  //
        "execMem.input.ptr[%p] execMem.input.size[%llu] execMem.output.ptr[%p] execMem.output.size[%llu] "           //
        "execMem.count[%llu] execMem.inputPtr[%p] execMem.outputPtr[%p] baseOffset[%llu]",                           //
        param.inputPtr, param.inputSize, param.outputPtr, param.outputSize, param.reduceType,                        //
        execMem.inputMem.ptr(), execMem.inputMem.size(), execMem.outputMem.ptr(), execMem.outputMem.size(),          //
        execMem.count, execMem.inputPtr, execMem.outputPtr, baseOffset                                               //
    );

    // 构建算法执行模板
    std::unique_ptr<AlgTemplateBase> tempAlg = AlgTemplateRegistry::Instance().GetAlgTemplate(  //
        TemplateType::TEMPLATE_REDUCESCATTER_DB_RING_V2,                                        //
        dispatcher_                                                                             //
    );
    CHK_SMART_PTR_NULL(tempAlg);

    // 准备算法执行模板的参数
    auto retryStatus = algOpContext_.opRetryHandler.inPlaceSupportRetryStatus;
    bool retryEnable = algOpContext_.opRetryHandler.retryEnable;
    bool retryAllowNoDMAReduce1 = retryStatus == InplaceSupportRetryStatus::RETRY_1_ALLOW_NO_DMA_REDUCE_CASE1;
    bool retryAllowNoDMAReduce2 = retryStatus == InplaceSupportRetryStatus::RETRY_1_ALLOW_NO_DMA_REDUCE_CASE2;
    bool disableDMAReduce = retryEnable && (retryAllowNoDMAReduce1 || retryAllowNoDMAReduce2);
    u64 reduceAttr = GetReduceAttr(execMem.inputMem, execMem.outputMem, param.DataDes.dataType, param.reduceType);
    HcomCollOpInfo opInfo = {
        "",                        //
        execMem.inputPtr,          //
        execMem.outputPtr,         //
        param.DataDes.count,       //
        param.DataDes.dataType,    //
        param.root,                //
        param.reduceType,          //
        param.DataDes.strideCount  //
    };
    HcomCollOpInfo* opInfoPtr = &opInfo;
    std::vector<std::vector<Slice>> multRingsSliceZero;
    std::vector<std::vector<u32>> rankOrders;
    std::vector<std::vector<Slice>> userMemInputSlicesOfDoubleRing;

    ret = tempAlg->Prepare(             //
        execMem.inputMem,               //
        execMem.outputMem,              //
        execMem.scratchMem,             //
        execMem.count,                  //
        param.DataDes.dataType,         //
        stream,                         //
        multRingsSliceZero,             //
        param.reduceType,               //
        0,                              // root
        baseOffset,                     // baseOffset
        disableDMAReduce,               //
        reduceAttr,                     //
        opInfoPtr,                      //
        topoAttr_.userRank,             //
        algResResp_->slaveStreams,      //
        algResResp_->notifiesMain,      //
        algResResp_->notifiesAux,       //
        rankOrders,                     //
        userMemInputSlicesOfDoubleRing  //
    );
    CHK_PRT_RET(                                                                               //
        ret != HCCL_SUCCESS,                                                                   //
        HCCL_ERROR(                                                                            //
            "[CollAlignedReduceScatterDoubleRingv2For91093Executor][DoubleRingReduceScatter]"  //
            "Double Ring V2: Reduce Scatter, return[%d]",                                      //
            ret                                                                                //
            ),                                                                                 //
        ret                                                                                    //
    );

    // 注册profiler
    u32 rankSize = level0RingCommInfo.localRankSize;
    ret = tempAlg->RegisterProfiler(                         //
        (COMM_INDEX_0 << PROF_RINGINDEX_OFFSET_OF_PLANEID)   //
            + (rankSize << PROF_RANKSIZE_OFFSET_OF_PLANEID)  //
            + level0RingCommInfo.localRank,                  //
        PROF_STAGE_1,                                        //
        HCCL_EXEC_STEP_NOT_SET,                              //
        stream                                               //
    );
    CHK_PRT_RET(                                                                               //
        ret != HCCL_SUCCESS,                                                                   //
        HCCL_ERROR(                                                                            //
            "[CollAlignedReduceScatterDoubleRingv2For91093Executor][DoubleRingReduceScatter]"  //
            "Double Ring v2: Reduce Scatter, return[%d]",                                      //
            ret                                                                                //
            ),                                                                                 //
        ret                                                                                    //
    );

    // 空拷贝用于后续操作附着
    CHK_RET(AlgTemplateBase::ExecEmptyTask(  //
        execMem.inputMem,                    //
        execMem.outputMem,                   //
        stream,                              //
        dispatcher_                          //
        ));
    ret = RunTemplate(tempAlg, level0RingCommInfo);
    CHK_PRT_RET(                                                                               //
        ret != HCCL_SUCCESS,                                                                   //
        HCCL_ERROR(                                                                            //
            "[CollAlignedReduceScatterDoubleRingv2For91093Executor][DoubleRingReduceScatter]"  //
            "Double Ring v2: Reduce Scatter, return[%d]",                                      //
            ret                                                                                //
            ),                                                                                 //
        ret);
    CHK_RET(AlgTemplateBase::ExecEmptyTask(  //
        execMem.inputMem,                    //
        execMem.outputMem,                   //
        stream,                              //
        dispatcher_                          //
        ));
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcStreamNum(u32& streamNum) {
    // 只需要一个subStream即可
    streamNum = 1;
    HCCL_INFO(                                                                   //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][CalcStreamNum]"  //
        "tag[%s] streamNum[%u]",                                                 //
        tag_.c_str(), streamNum                                                  //
    );
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcCommInfo(  //
    std::vector<LevelNSubCommTransport>& opTransport                            //
) {
    TransportMemType inputType = TransportMemType::PARAM_INPUT;    // Link对端的InputBuffer是sendBuffer
    TransportMemType outputType = TransportMemType::PARAM_OUTPUT;  // 在DoubleRingV2中并未用到该Buffer
    CommParaInfo commParaLevel0(COMM_LEVEL0, CommType::COMM_TAG_DOUBLE_RING_V2);  // Level0/单节点内
    CommParaInfo commParaLevel1(COMM_LEVEL1, CommType::COMM_TAG_RING_INNER);      // Level1/超节点内
    CommParaInfo commParaLevel2(COMM_LEVEL2, CommType::COMM_TAG_RING_INNER);      // Level2/超节点间
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel0, opTransport[COMM_LEVEL0], inputType, outputType));
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel1, opTransport[COMM_LEVEL1], inputType, outputType));
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel2, opTransport[COMM_LEVEL2], inputType, outputType));
    return HCCL_SUCCESS;
}

REGISTER_EXEC(                                            //
    "AlignedReduceScatterDoubleRingv2For91093Executor",   //
    AlignedReduceScatterDoubleRingv2For91093,             //
    CollAlignedReduceScatterDoubleRingv2For91093Executor  //
);

}  // namespace hccl
