#include "calc_double_ring_v2_transport_req.h"

namespace hccl {
CalcDoubleRingV2TransportReq::CalcDoubleRingV2TransportReq(  //
    std::vector<std::vector<u32>> &subCommPlaneVector,       //
    std::vector<bool> &isBridgeVector,                       //
    u32 userRank                                             //
    )
    : CalcTransportReqBase(subCommPlaneVector, isBridgeVector, userRank) {}

CalcDoubleRingV2TransportReq::~CalcDoubleRingV2TransportReq() {}

HcclResult CalcDoubleRingV2TransportReq::CalcTransportRequest(  //
    std::string const &tag,                                     //
    TransportMemType inputMemType,                              //
    TransportMemType outputMemType,                             //
    CommParaInfo const &commParaInfo,                           //
    std::vector<SingleSubCommTransport> &commTransport,         //
    u32 subUserRankRoot                                         //
) {
    // 只有一个网络平面, 所以commPlaneId固定为0
    auto commPlaneId = 0;
    commTransport.resize(1);

    // 获取rankSize, DoubleRingV2至少需要 4 个节点
    u32 rankSize = subCommPlaneVector_[commPlaneId].size();
    CHK_PRT_RET(                                                                                    //
        rankSize < 4,                                                                               //
        HCCL_ERROR(                                                                                 //
            "[CalcDoubleRingV2TransportReq]rankSize_[%u] is not support to create double ring v2",  //
            rankSize                                                                                //
            ),                                                                                      //
        HCCL_E_PARA                                                                                 //
    );

    // 准备当前网络平面的链路资源
    SingleSubCommTransport &subCommTransport = commTransport[commPlaneId];
    subCommTransport.transportRequests.resize(rankSize);

    // 准备DoubleRingV2的HCCS下一跳链路
    u32 hccsNextRank = (userRank_ + 2) % rankSize;
    u32 hccsPrevRank = (userRank_ + rankSize - 2) % rankSize;
    u32 sioPeerRank = userRank_ % 2 == 0 ? (userRank_ + 1) % rankSize : (userRank_ + rankSize - 1) % rankSize;
    std::map<u32, TransportLinkType> rankMap = {
        {hccsNextRank, TransportLinkType::HCCS},  //
        {hccsPrevRank, TransportLinkType::HCCS},  //
        {sioPeerRank, TransportLinkType::SIO}     //
    };
    for (u32 rankIndex = 0; rankIndex < rankSize; rankIndex++) {
        TransportRequest &transport = subCommTransport.transportRequests[rankIndex];
        if (rankMap.find(rankIndex) != rankMap.end()) {
            transport.isValid = true;
            transport.localUserRank = userRank_;
            transport.remoteUserRank = rankIndex;
            transport.inputMemType = inputMemType;
            transport.outputMemType = outputMemType;
            transport.linkType = rankMap[rankIndex];
        } else if (rankIndex == userRank_) {
            // TODO: 未来把Chiplet上的HCCS链路放在这部分
            transport.isValid = false;
        } else {
            transport.isValid = false;
        }
        HCCL_DEBUG(                                                                                //
            "[CalcDoubleRingV2TransportReq]userRank[%u] remoteRank[%u] isValid[%u] linkType[%d]",  //
            userRank_, rankIndex, transport.isValid, transport.linkType                            //
        );
    }
    return HCCL_SUCCESS;
}

}  // namespace hccl