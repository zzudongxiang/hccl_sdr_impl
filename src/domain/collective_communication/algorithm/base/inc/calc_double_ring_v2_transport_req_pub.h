#pragma once

#include "calc_transport_req_base.h"

namespace hccl {
class CalcDoubleRingV2TransportReq : public CalcTransportReqBase {
   public:
    explicit CalcDoubleRingV2TransportReq(                  //
        std::vector<std::vector<u32>> &subCommPlaneVector,  //
        std::vector<bool> &isBridgeVector,                  //
        u32 userRank                                        //
    );

    ~CalcDoubleRingV2TransportReq();

    HcclResult CalcTransportRequest(                         //
        std::string const &tag,                              //
        TransportMemType inputMemType,                       //
        TransportMemType outputMemType,                      //
        CommParaInfo const &commParaInfo,                    //
        std::vector<SingleSubCommTransport> &commTransport,  //
        u32 subUserRankRoot = INVALID_VALUE_RANKID           //
        ) override;
};
}  // namespace hccl
