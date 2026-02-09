#pragma once

#include "coll_reduce_scatter_ring_for_910_93_executor.h"

namespace hccl {
class CollAlignedReduceScatterDoubleRingv2For91093Executor : public CollReduceScatterRingFor91093Executor {
   public:
    explicit CollAlignedReduceScatterDoubleRingv2For91093Executor(  //
        HcclDispatcher const dispatcher,                            //
        std::unique_ptr<TopoMatcher> &topoMatcher                   //
    );
    ~CollAlignedReduceScatterDoubleRingv2For91093Executor() = default;

   private:
    HcclResult KernelRun(OpParam const &param, ExecMem &execMem) override;

   protected:
    HcclResult CalcStreamNum(u32 &streamNum) override;
    HcclResult CalcCommInfo(std::vector<LevelNSubCommTransport> &opTransport) override;
};

}  // namespace hccl
