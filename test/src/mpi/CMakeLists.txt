SET(TEST_EXECUTABLES
    reducescatter
)

FOREACH(TEST_ITEM ${TEST_EXECUTABLES})
    ADD_EXECUTABLE(mpi_${TEST_ITEM})
    SET_TARGET_PROPERTIES(mpi_${TEST_ITEM} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/build/bin")

    FILE(GLOB COMMON_SOURCES "common/src/*.cc")
    TARGET_SOURCES(mpi_${TEST_ITEM} PRIVATE
        ${COMMON_SOURCES}
        opbase_test/hccl_${TEST_ITEM}_rootinfo_test.cc
    )

    TARGET_COMPILE_OPTIONS(mpi_${TEST_ITEM} PRIVATE
        -std=c++11
        -Werror
        # -fstack-protector-strong
        -fPIE
        -pie
        -O2
        -s
        -Wl,-z,relro
        -Wl,-z,now
        # -Wl,-z,noexecstack
        -Wl,--copy-dt-needed-entries
        -Wno-unused-variable
        -Wno-unused-function
    )

    TARGET_INCLUDE_DIRECTORIES(mpi_${TEST_ITEM} PRIVATE
        common/src
        opbase_test
        ${HCCL_INC_DIR}
        ${MPI_HOME_DIR}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include
    )

    TARGET_LINK_LIBRARIES(mpi_${TEST_ITEM} PRIVATE
        ${HCCL_LIB_SO}
        ${HCCL_LIB_ALG_SO}
        ${MPI_HOME_DIR}/lib/libmpi.so
        ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so
        ${ASCEND_CANN_PACKAGE_PATH}/lib64/libmsprofiler.so
    )
ENDFOREACH()
