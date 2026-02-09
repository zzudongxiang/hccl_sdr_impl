set(src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/topo_info_extractor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_hd_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_mesh_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_partial_mesh_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_ring_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_transport_req_base.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_p2p_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_hccs_plus_sio_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_nb_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_nhr_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_nhr_v1_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_ahc_transport_req_base.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_ahc_transport_req.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_ahc_broke_transport_req.cc
# zzudongxiang/add/start: 添加链路计算的实现
    ${CMAKE_CURRENT_SOURCE_DIR}/calc_double_ring_v2_transport_req.cc
# zzudongxiang/add/end
)

target_sources(hccl_alg PRIVATE
    ${src_list}
)

add_subdirectory(legacy)